"""
Document Retrieval & Intelligence Service — ChatGPT-grade document comprehension.

Provides:
1. PyMuPDF4LLM-driven semantic document chunking with page and heading awareness.
2. Hybrid Retrieval Engine (TF-IDF Cosine Similarity + BM25-style keyword matching + exact entity boost).
3. Cross-document multi-file querying with source citations.
4. Executive summary context assembly for deep LLM synthesis.
"""

import re
import string
import threading
from typing import Optional, Any
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.logger import get_logger

logger = get_logger(__name__)

_retrieval_instance: Optional["DocumentRetrievalService"] = None
_lock = threading.Lock()


def get_document_retrieval_service() -> "DocumentRetrievalService":
    """Return singleton instance of DocumentRetrievalService."""
    global _retrieval_instance
    if _retrieval_instance is None:
        with _lock:
            if _retrieval_instance is None:
                _retrieval_instance = DocumentRetrievalService()
    return _retrieval_instance


class DocumentRetrievalService:
    """
    Advanced semantic document retrieval and comprehension engine.
    Indexes all uploaded PDFs, TXT, and Markdown documents into page-aware,
    section-grounded chunks and retrieves top passages for ChatML injection.
    """

    def __init__(self) -> None:
        self._chunks: list[dict] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix: Optional[Any] = None
        self._last_doc_ids: set[str] = set()
        self._last_forgotten_sig: Optional[tuple[str, ...]] = None
        self._lock = threading.Lock()

    def invalidate_cache(self) -> None:
        """Clear cached chunk index when documents are uploaded or deleted."""
        with self._lock:
            self._chunks = []
            self._vectorizer = None
            self._tfidf_matrix = None
            self._last_doc_ids = set()
            self._last_forgotten_sig = None
            logger.info("Document retrieval cache invalidated.")

    @staticmethod
    def _extract_forgotten_segments(forgotten_texts: list[str]) -> tuple[list[str], list[set[str]]]:
        """Extract normalized answer/entity phrases and keyword sets from forgotten texts."""
        stop = {
            "what", "is", "the", "a", "an", "in", "on", "at", "to", "for", "of",
            "with", "by", "from", "and", "or", "but", "not", "this", "that", "it",
            "are", "was", "were", "be", "have", "has", "had", "question", "answer",
        }
        phrases: list[str] = []
        kw_sets: list[set[str]] = []
        for raw in forgotten_texts:
            if not raw or not raw.strip():
                continue
            body = raw
            low = raw.lower()
            if "answer:" in low:
                body = raw[low.index("answer:") + len("answer:"):].strip()
            for part in re.split(r"[\r\n]+", body):
                clean = part.strip()
                clean_l = clean.lower()
                if len(clean_l) >= 12:
                    phrases.append(clean_l)
                words = {
                    w.strip(string.punctuation).lower()
                    for w in clean_l.split()
                } - stop
                words.discard("")
                if len(words) >= 3:
                    kw_sets.append(words)
        return phrases, kw_sets

    def _redact_forgotten_text(
        self, text: str, forgotten_texts: Optional[list[str]] = None
    ) -> str:
        """Strip lines containing forgotten facts/entities during partial PDF unlearning."""
        if not text:
            return ""
        if forgotten_texts is None:
            try:
                from backend.models.database import get_forgotten_texts
                forgotten_texts = get_forgotten_texts()
            except Exception:
                forgotten_texts = []
        if not forgotten_texts:
            return text

        phrases, kw_sets = self._extract_forgotten_segments(forgotten_texts)
        if not phrases and not kw_sets:
            return text

        kept_lines: list[str] = []
        for line in text.splitlines():
            line_l = line.strip().lower()
            if not line_l:
                kept_lines.append(line)
                continue
            is_forgotten_line = any(p in line_l or (len(line_l) >= 16 and line_l in p) for p in phrases)
            if not is_forgotten_line and kw_sets:
                l_words = {w.strip(string.punctuation) for w in line_l.split()}
                for f_kw in kw_sets:
                    overlap = len(l_words & f_kw)
                    if overlap >= 3 and (overlap / len(f_kw) >= 0.75):
                        is_forgotten_line = True
                        break
            if not is_forgotten_line:
                kept_lines.append(line)

        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
        return cleaned

    @staticmethod
    def _mentions_forgotten_doc(q_lower: str) -> bool:
        """Return True if the query explicitly targets a forgotten PDF document by name."""
        try:
            from backend.models.database import get_forgotten_pdf_documents
            forgotten_docs = get_forgotten_pdf_documents()
        except Exception:
            return False
        for d in forgotten_docs:
            fname = d.get("filename", "").lower()
            stem = Path(fname).stem.lower()
            if (fname and fname in q_lower) or (len(stem) >= 4 and stem in q_lower):
                return True
        return False

    def _ensure_indexed(self) -> None:
        """Build or refresh chunk index from active (non-forgotten) PDF documents."""
        from backend.models.database import (
            get_active_pdf_documents,
            get_forgotten_texts,
            get_pdf_document_by_id,
        )

        try:
            docs = get_active_pdf_documents()
            forgotten_texts = get_forgotten_texts()
        except Exception as e:
            logger.debug("Failed to fetch documents for indexing: %s", e)
            return

        current_ids = {d["id"] for d in docs}
        forgotten_sig = tuple(forgotten_texts)
        if (
            current_ids == self._last_doc_ids
            and forgotten_sig == self._last_forgotten_sig
            and (self._chunks or not current_ids)
        ):
            return

        with self._lock:
            new_chunks = []
            for d in docs:
                full_doc = get_pdf_document_by_id(d["id"])
                if not full_doc:
                    continue
                doc_chunks = self._chunk_document(full_doc)
                if forgotten_texts:
                    filtered_chunks = []
                    for ch in doc_chunks:
                        redacted = self._redact_forgotten_text(ch["text"], forgotten_texts)
                        if redacted:
                            ch_copy = dict(ch)
                            ch_copy["text"] = redacted
                            ch_copy["searchable_text"] = (
                                f"{ch_copy['filename']} Page {ch_copy['page']} {ch_copy['header']}\n{redacted}"
                            )
                            filtered_chunks.append(ch_copy)
                    doc_chunks = filtered_chunks
                new_chunks.extend(doc_chunks)

            self._chunks = new_chunks
            self._last_doc_ids = current_ids
            self._last_forgotten_sig = forgotten_sig

            if new_chunks:
                texts = [c["searchable_text"] for c in new_chunks]
                self._vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=15000,
                    stop_words="english",
                )
                try:
                    self._tfidf_matrix = self._vectorizer.fit_transform(texts)
                except Exception as e:
                    logger.warning("TF-IDF fit failed: %s", e)
                    self._vectorizer = None
                    self._tfidf_matrix = None
            else:
                self._vectorizer = None
                self._tfidf_matrix = None

            logger.info("Indexed %d document chunks from %d uploaded documents.", len(self._chunks), len(docs))

    def _chunk_document(self, doc: dict) -> list[dict]:
        """
        Segment a document into semantically cohesive, page-aware chunks.
        Preserves Markdown headings, tables, bullet points, and page numbers.
        """
        filename = doc.get("filename", "Document.pdf")
        doc_id = doc.get("id", "")
        raw_text = doc.get("raw_text", "")
        meta = doc.get("metadata", {}) or {}

        # 1. Check if pages metadata exists
        pages = meta.get("pages", [])
        chunks = []

        if pages and isinstance(pages, list):
            for p_info in pages:
                p_num = p_info.get("page_number", 1)
                p_text = p_info.get("text", "").strip()
                if not p_text or len(p_text) < 25:
                    continue
                sub_chunks = self._split_page_text(p_text, filename, doc_id, p_num)
                chunks.extend(sub_chunks)
        else:
            # Fallback: split raw_text by Markdown headers or double newlines
            sections = re.split(r"(?=\n#{1,4}\s+)", raw_text)
            current_page = 1
            for sec in sections:
                sec_text = sec.strip()
                if not sec_text or len(sec_text) < 25:
                    continue
                # Detect heading
                h_match = re.match(r"^#{1,4}\s+(.+)$", sec_text, re.MULTILINE)
                header = h_match.group(1).strip() if h_match else "General"
                
                # Split large sections into digestible chunks (~500 words)
                words = sec_text.split()
                chunk_size = 400
                overlap = 60
                
                if len(words) <= chunk_size + overlap:
                    chunks.append({
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": current_page,
                        "header": header,
                        "text": sec_text,
                        "searchable_text": f"{filename} {header}\n{sec_text}",
                    })
                else:
                    for i in range(0, len(words), chunk_size - overlap):
                        chunk_words = words[i:i + chunk_size]
                        if not chunk_words:
                            break
                        c_text = " ".join(chunk_words)
                        chunks.append({
                            "doc_id": doc_id,
                            "filename": filename,
                            "page": current_page,
                            "header": header,
                            "text": c_text,
                            "searchable_text": f"{filename} {header}\n{c_text}",
                        })
                        if len(chunk_words) < chunk_size:
                            break

        return chunks

    def _split_page_text(self, text: str, filename: str, doc_id: str, page_num: int) -> list[dict]:
        """Split a single page's Markdown text into structured paragraph chunks."""
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []
        current_header = f"Page {page_num}"
        buffer = []
        buffer_len = 0

        for p in paragraphs:
            stripped = p.strip()
            if not stripped:
                continue

            # Update current section header if encountered
            h_match = re.match(r"^#{1,4}\s+(.+)$", stripped)
            if h_match:
                current_header = h_match.group(1).strip()

            p_words = len(stripped.split())
            if buffer_len + p_words > 450 and buffer:
                combined = "\n\n".join(buffer)
                chunks.append({
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": page_num,
                    "header": current_header,
                    "text": combined,
                    "searchable_text": f"{filename} Page {page_num} {current_header}\n{combined}",
                })
                buffer = [stripped]
                buffer_len = p_words
            else:
                buffer.append(stripped)
                buffer_len += p_words

        if buffer:
            combined = "\n\n".join(buffer)
            chunks.append({
                "doc_id": doc_id,
                "filename": filename,
                "page": page_num,
                "header": current_header,
                "text": combined,
                "searchable_text": f"{filename} Page {page_num} {current_header}\n{combined}",
            })

        return chunks

    def retrieve_relevant_context(
        self,
        question: str,
        target_doc_id: Optional[str] = None,
        max_chunks: int = 5,
    ) -> tuple[Optional[str], Optional[dict]]:
        """
        Perform hybrid semantic retrieval across indexed documents.

        Returns:
            (formatted_context_string, top_matching_document_metadata)
        """
        self._ensure_indexed()

        if not self._chunks:
            return None, None

        from backend.models.database import (
            get_active_pdf_documents,
            get_forgotten_texts,
            get_pdf_document_by_id,
        )
        docs = get_active_pdf_documents()
        if not docs:
            return None, None

        q_clean = question.strip()
        q_lower = q_clean.lower()

        if not target_doc_id and self._mentions_forgotten_doc(q_lower):
            return None, None

        # Check if question targets a specific active document by name
        resolved_doc_id = target_doc_id
        if not resolved_doc_id:
            for d in docs:
                fname = d.get("filename", "").lower()
                fname_stem = Path(fname).stem.lower()
                if (fname in q_lower) or (len(fname_stem) >= 4 and fname_stem in q_lower):
                    resolved_doc_id = d["id"]
                    break

        active_ids = {d["id"] for d in docs}
        candidate_chunks = [c for c in self._chunks if c["doc_id"] in active_ids]
        if resolved_doc_id:
            targeted = [c for c in candidate_chunks if c["doc_id"] == resolved_doc_id]
            if targeted:
                candidate_chunks = targeted

        if not candidate_chunks:
            return None, None

        # Calculate hybrid scores
        # 1. TF-IDF Cosine Similarity
        tfidf_scores = np.zeros(len(candidate_chunks))
        if self._vectorizer and self._tfidf_matrix is not None:
            try:
                q_vec = self._vectorizer.transform([q_clean])
                if candidate_chunks == self._chunks:
                    sims = cosine_similarity(q_vec, self._tfidf_matrix)[0]
                    tfidf_scores = sims
                else:
                    # Transform candidate chunks dynamically
                    c_texts = [c["searchable_text"] for c in candidate_chunks]
                    c_matrix = self._vectorizer.transform(c_texts)
                    tfidf_scores = cosine_similarity(q_vec, c_matrix)[0]
            except Exception as e:
                logger.debug("TF-IDF scoring error: %s", e)

        # 2. Keyword & Phrase Overlap
        stop_words = {
            "what", "is", "my", "the", "a", "an", "do", "does", "are", "am",
            "i", "me", "you", "your", "tell", "about", "can", "could", "would",
            "please", "how", "when", "where", "which", "who", "whom", "whose",
            "that", "this", "it", "its", "in", "on", "at", "to", "for", "of",
            "with", "by", "from", "and", "or", "but", "not", "so", "if", "then",
            "be", "have", "has", "had", "was", "were", "been", "being",
            "pdf", "document", "file", "text", "page",
        }
        raw_words = [w.strip(string.punctuation).lower() for w in q_lower.split()]
        q_keywords = [w for w in raw_words if w and w not in stop_words and len(w) >= 2]

        scored_list = []
        for i, chunk in enumerate(candidate_chunks):
            base_score = float(tfidf_scores[i]) if i < len(tfidf_scores) else 0.0
            c_text_lower = chunk["searchable_text"].lower()

            # Exact keyword hits
            keyword_hits = sum(1 for kw in q_keywords if kw in c_text_lower)
            keyword_boost = (keyword_hits / max(1, len(q_keywords))) * 0.40

            # Phrase / continuous sequence boost
            phrase_boost = 0.0
            if len(q_clean) > 8 and q_lower in c_text_lower:
                phrase_boost = 0.50

            # Header match boost
            header_boost = 0.0
            if chunk.get("header") and any(kw in chunk["header"].lower() for kw in q_keywords):
                header_boost = 0.25

            total_score = base_score + keyword_boost + phrase_boost + header_boost
            scored_list.append((total_score, chunk))

        scored_list.sort(key=lambda x: x[0], reverse=True)

        # Select top chunks above baseline threshold
        top_chunks = []
        seen_texts = set()
        for score, chunk in scored_list:
            if score < 0.04 and len(top_chunks) >= 2:
                break
            short_sig = chunk["text"][:100]
            if short_sig not in seen_texts:
                seen_texts.add(short_sig)
                top_chunks.append(chunk)
            if len(top_chunks) >= max_chunks:
                break

        # Fallback: if no high-confidence chunk but query mentions document/PDF, take the top 2
        is_explicit_doc_query = any(k in q_lower for k in ["pdf", "document", "file", "paper", "assignment", "report", "text", "section", "table"])
        if not top_chunks and is_explicit_doc_query and scored_list:
            top_chunks = [item[1] for item in scored_list[:2]]

        if not top_chunks:
            return None, None

        # Build clean citation-annotated context string (redacting any forgotten lines)
        forgotten_texts = get_forgotten_texts()
        context_parts = []
        valid_top_chunks = []
        for c in top_chunks:
            chunk_text = self._redact_forgotten_text(c["text"], forgotten_texts) if forgotten_texts else c["text"]
            if not chunk_text:
                continue
            valid_top_chunks.append(c)
            idx = len(context_parts) + 1
            header_str = f" | Section: {c['header']}" if c.get("header") and c["header"] != "General" else ""
            cite = f"### [Source {idx}: {c['filename']} | Page {c['page']}{header_str}]"
            context_parts.append(f"{cite}\n{chunk_text}")

        if not context_parts:
            return None, None

        full_context = "\n\n".join(context_parts)
        top_doc = get_pdf_document_by_id(valid_top_chunks[0]["doc_id"]) or docs[0]

        return full_context, top_doc

    def detect_summary_intent(self, question: str) -> bool:
        """Determine if the question asks for a full summary, overview, or synopsis."""
        q = question.strip().lower()
        patterns = [
            r"\b(?:summarize|summary|summarise|overview|synopsis|brief|abstract)\b",
            r"\bwhat\s+(?:is|does)\s+(?:the\s+|this\s+|my\s+)?(?:uploaded\s+)?(?:pdf|document|file|paper|report|assignment)\s+(?:about|say|contain|cover)\b",
            r"\b(?:give|show|provide)\s+(?:me\s+)?(?:an?\s+)?(?:overview|summary|brief|synopsis|rundown)\b",
            r"\b(?:explain|outline|describe)\s+(?:the\s+|this\s+)?(?:uploaded\s+)?(?:pdf|document|file|paper)\b",
            r"^(?:summarize|summary|overview|what is this document about\??|what is this pdf about\??)$",
            r"\bkey\s+(?:takeaways|points|findings|concepts|highlights)\b",
        ]
        return any(re.search(pat, q, re.IGNORECASE) for pat in patterns)

    def build_document_summary_prompt_context(
        self, target_doc_id: Optional[str] = None
    ) -> tuple[str, dict]:
        """
        Assemble comprehensive structural and executive context so the LLM
        can generate an authentic, rich ChatGPT-quality executive summary.
        Excludes forgotten documents and redacts forgotten facts during partial unlearning.
        """
        from backend.models.database import (
            get_active_pdf_documents,
            get_forgotten_texts,
            get_pdf_document_by_id,
        )

        docs = get_active_pdf_documents()
        if not docs:
            return "", {}

        active_ids = {d["id"] for d in docs}
        doc = None
        if target_doc_id:
            if target_doc_id not in active_ids:
                return "", {}
            doc = get_pdf_document_by_id(target_doc_id)
        if not doc:
            doc = get_pdf_document_by_id(docs[0]["id"]) or docs[0]

        filename = doc.get("filename", "Uploaded Document")
        page_count = doc.get("page_count", 1)
        raw_text = doc.get("raw_text", "")
        meta = doc.get("metadata", {}) or {}
        summary = doc.get("summary", "")
        sections = meta.get("sections", [])
        categories = meta.get("categories", [])

        forgotten_texts = get_forgotten_texts()
        if forgotten_texts:
            raw_text = self._redact_forgotten_text(raw_text, forgotten_texts)
            summary = self._redact_forgotten_text(summary, forgotten_texts)

        # Gather opening and structural text (up to 4000 characters)
        excerpt = raw_text[:4000] if raw_text else summary

        lines = [
            f"DOCUMENT TITLE / FILENAME: {filename}",
            f"TOTAL PAGES: {page_count}",
            f"DETECTED TOPICS: {', '.join(categories) if categories else 'General Document'}",
        ]
        if sections:
            lines.append(f"OUTLINE / SECTIONS: {', '.join(sections[:12])}")
        if summary:
            lines.append(f"PRELIMINARY OVERVIEW: {summary}")
        lines.append(f"\nDOCUMENT TEXT EXCERPTS:\n{excerpt}")

        return "\n".join(lines), doc

