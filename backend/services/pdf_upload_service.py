"""
PDF Upload & Analysis Service — ChatGPT-grade document comprehension.

Provides:
1. PyMuPDF4LLM-driven high-fidelity Markdown and table extraction.
2. Section, header, and page-chunk preservation.
3. Multi-parser resilient fallback (PyMuPDF4LLM -> PyMuPDF fitz -> pdfplumber -> PyPDF2).
4. Deep semantic entity extraction (PII, credentials, contacts, IDs).
5. Comprehensive Q&A pair generation (concepts, definitions, tables, sections, summaries)
   for high-accuracy training and unlearning.
"""

import io
import re
import uuid
from pathlib import Path
from typing import Optional, Any

from config.settings import get_settings
from backend.models.database import (
    save_training_records,
    append_training_records,
    save_pdf_document,
    get_training_records,
    get_db_connection,
)
from training.dataset import DatasetManager
from utils.logger import get_logger

logger = get_logger(__name__)


class PDFUploadService:
    """Handles PDF file upload, text extraction, deep analysis, Q&A generation, and storage."""

    def __init__(self) -> None:
        settings = get_settings()
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def process_pdf(self, filename: str, content: bytes, mode: str = "replace") -> dict:
        """
        Extract text from PDF, perform analysis, generate Q&A pairs, and store in database.

        Parameters:
            filename: Name of the uploaded PDF.
            content: Raw byte content of the file.
            mode: 'replace' to overwrite existing training records, or 'append' to add to them.

        Returns:
            Dictionary matching PDFUploadResponse schema with stats, preview, and metadata.
        """
        # Save raw file
        save_path = self.upload_dir / filename
        with open(save_path, "wb") as f:
            f.write(content)
        logger.info("PDF saved to %s (%d bytes)", save_path, len(content))

        # Extract text and metadata
        text, page_count, doc_meta = self._extract_text_and_meta(content, filename=filename)
        text = self._normalize_document_text(text)

        if not text or len(text.strip()) < 15:
            raise ValueError(
                "Could not extract readable text from this document. "
                "The file may be a scanned image without selectable text, or it may be empty. "
                "For best results, please upload a document with selectable text or paste the content into the chat."
            )

        # Deep semantic and entity analysis
        analysis = self._perform_deep_analysis(text, page_count, filename, doc_meta)
        summary = analysis["summary"]
        categories = analysis["categories"]
        sensitive_entities = analysis["sensitive_entities"]

        # Generate rich Q&A training pairs
        records = self._text_to_qa_pairs(
            text, source_file=filename, entities=sensitive_entities, doc_meta=doc_meta, summary=summary
        )

        if not records:
            raise ValueError(
                "Could not generate any Q&A pairs from the PDF content. "
                "The text may be too short or unstructured."
            )

        # Dataset splitting & storage
        manager = DatasetManager()

        if mode == "append":
            # Fetch existing records to include in overall train/val/test split
            existing_db_records = get_training_records()
            combined_records = [
                {"question": r["question"], "answer": r["answer"], "category": r.get("category", "general")}
                for r in existing_db_records
            ] + records
            train, val, test = manager.split_and_save(combined_records)
            # Insert only the new PDF records into SQLite, retaining existing
            new_records_with_split = []
            for r in records:
                r["split"] = "train"
                new_records_with_split.append(r)
            inserted_ids = append_training_records(new_records_with_split)
        else:
            # Replace mode: clear previous PDF documents tracking and overwrite training records
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute("DELETE FROM pdf_documents")
                conn.commit()
                conn.close()
            except Exception as e:
                logger.debug("Could not clear previous pdf_documents: %s", e)

            train, val, test = manager.split_and_save(records)
            all_records = []
            for r in train:
                r["split"] = "train"
                all_records.append(r)
            for r in val:
                r["split"] = "val"
                all_records.append(r)
            for r in test:
                r["split"] = "test"
                all_records.append(r)
            inserted_ids = save_training_records(all_records, clear_existing=True)

        # Invalidate document retrieval cache so chat immediately recognizes new content
        try:
            from backend.services.document_retrieval_service import get_document_retrieval_service
            get_document_retrieval_service().invalidate_cache()
        except Exception as e:
            logger.debug("Failed to invalidate retrieval cache: %s", e)

        # Record tracking in pdf_documents table - Full text stored without 50k cutoff
        doc_id = str(uuid.uuid4())
        save_pdf_document(
            doc_id=doc_id,
            filename=filename,
            page_count=page_count,
            total_records=len(records),
            record_ids=inserted_ids,
            raw_text=text,
            summary=summary,
            metadata={
                "char_count": len(text),
                "word_count": len(text.split()),
                "reading_time_mins": analysis["reading_time_mins"],
                "categories": categories,
                "sections": analysis["sections"][:15],
                "pages": doc_meta.get("pages", []),
                "sensitive_entity_count": len(sensitive_entities),
                "sensitive_entities": sensitive_entities[:25],
                "doc_meta": {k: v for k, v in doc_meta.items() if k != "pages"},
            },
        )

        preview = records[:10]
        words = len(text.split())

        logger.info(
            "PDF processed: %s (%d pages, %d Q&As, %d categories, %d entities, doc_id=%s)",
            filename, page_count, len(records), len(categories), len(sensitive_entities), doc_id,
        )

        return {
            "filename": filename,
            "file_type": "pdf",
            "pdf_doc_id": doc_id,
            "page_count": page_count,
            "text_length": len(text),
            "word_count": words,
            "total_records": len(records),
            "columns": ["question", "answer", "category"],
            "preview": preview,
            "categories": categories,
            "split_sizes": {
                "train": len(train),
                "val": len(val),
                "test": len(test),
            },
            "summary": summary,
            "sensitive_entities": sensitive_entities[:15],
            "message": (
                f"Successfully processed PDF '{filename}' ({page_count} pages, {words:,} words). "
                f"Extracted {len(records)} Q&A pairs across {len(categories)} categories "
                f"with {len(sensitive_entities)} sensitive entities identified."
            ),
        }

    async def analyze_pdf(self, filename: str, content: bytes) -> dict:
        """
        Analyze a PDF document without modifying the training dataset.

        Extracts structure, detected categories, PII/sensitive entities, summary,
        and generates a sample of Q&A pairs for inspection.
        """
        text, page_count, doc_meta = self._extract_text_and_meta(content, filename=filename)
        text = self._normalize_document_text(text)

        if not text or len(text.strip()) < 20:
            raise ValueError("Could not extract readable text from the uploaded PDF.")

        analysis = self._perform_deep_analysis(text, page_count, filename, doc_meta)
        sample_qa = self._text_to_qa_pairs(
            text,
            source_file=filename,
            entities=analysis["sensitive_entities"],
            doc_meta=doc_meta,
            summary=analysis["summary"],
        )

        words = len(text.split())
        return {
            "filename": filename,
            "file_type": "pdf",
            "page_count": page_count,
            "word_count": words,
            "char_count": len(text),
            "reading_time_mins": analysis["reading_time_mins"],
            "summary": analysis["summary"],
            "categories": analysis["categories"],
            "sections": analysis["sections"],
            "sensitive_entities": analysis["sensitive_entities"],
            "qa_sample": sample_qa[:10],
            "total_qa_generated": len(sample_qa),
            "message": f"Analyzed '{filename}': {page_count} pages, {words:,} words, {len(sample_qa)} Q&As extracted.",
        }

    def _extract_text_and_meta(
        self, content: bytes, filename: str = ""
    ) -> tuple[str, int, dict]:
        """
        Extract text and metadata from PDF, TXT, or MD bytes using resilient multi-parser fallback.
        Priority: PyMuPDF4LLM (Markdown with tables) -> PyMuPDF fitz -> pdfplumber -> PyPDF2.
        """
        doc_meta = {}
        fname_lower = filename.lower()

        # Handle plain text / Markdown files directly
        if fname_lower.endswith((".txt", ".md")):
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    text = content.decode(enc)
                    return text, 1, {"title": filename}
                except UnicodeDecodeError:
                    continue
            return content.decode("utf-8", errors="replace"), 1, {"title": filename}

        # 1. Primary: Try PyMuPDF4LLM for structured Markdown, tables, and page chunks
        try:
            import fitz
            import pymupdf4llm
            doc = fitz.open(stream=content, filetype="pdf")
            page_count = len(doc)
            doc_meta = dict(doc.metadata or {})

            chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
            pages_list = []
            pages_text = []
            for i, chunk in enumerate(chunks):
                p_text = chunk.get("text", "").strip()
                if p_text:
                    pages_text.append(p_text)
                    pages_list.append({"page_number": i + 1, "text": p_text})

            full_text = "\n\n".join(pages_text)
            doc_meta["pages"] = pages_list
            if full_text.strip():
                logger.info("PDF extracted via PyMuPDF4LLM: %d chars, %d pages", len(full_text), page_count)
                return full_text, page_count, doc_meta
        except Exception as e:
            logger.warning("PyMuPDF4LLM extraction failed or unavailable, trying PyMuPDF fitz: %s", e)

        # 2. Secondary fallback: PyMuPDF standard (fitz)
        try:
            import fitz
            doc = fitz.open(stream=content, filetype="pdf")
            page_count = len(doc)
            doc_meta = dict(doc.metadata or {})
            pages_list = []
            pages_text = []
            for i, page in enumerate(doc):
                p_text = page.get_text("text").strip()
                if p_text:
                    pages_text.append(p_text)
                    pages_list.append({"page_number": i + 1, "text": p_text})
            full_text = "\n\n".join(pages_text)
            doc_meta["pages"] = pages_list
            if full_text.strip():
                logger.info("PDF extracted via PyMuPDF (fitz): %d chars, %d pages", len(full_text), page_count)
                return full_text, page_count, doc_meta
        except Exception as e:
            logger.warning("PyMuPDF fitz failed, trying pdfplumber / PyPDF2: %s", e)

        # 3. Tertiary fallback: pdfplumber
        try:
            import pdfplumber
            pages_text = []
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                page_count = len(pdf.pages)
                doc_meta = dict(pdf.metadata or {})
                for page in pdf.pages:
                    p_text = page.extract_text()
                    if p_text and p_text.strip():
                        pages_text.append(p_text.strip())
            full_text = "\n\n".join(pages_text)
            if full_text.strip():
                logger.info("PDF extracted via pdfplumber: %d chars, %d pages", len(full_text), page_count)
                return full_text, page_count, doc_meta
        except Exception as e:
            logger.warning("pdfplumber extraction failed, trying PyPDF2: %s", e)

        # 4. Quaternary fallback: PyPDF2
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(content))
            page_count = len(reader.pages)
            if reader.metadata:
                doc_meta = {
                    "title": reader.metadata.title,
                    "author": reader.metadata.author,
                    "subject": reader.metadata.subject,
                    "creator": reader.metadata.creator,
                }
            pages_text = []
            for page in reader.pages:
                p_text = page.extract_text()
                if p_text and p_text.strip():
                    pages_text.append(p_text.strip())
            full_text = "\n\n".join(pages_text)
            logger.info("PDF extracted via PyPDF2: %d chars, %d pages", len(full_text), page_count)
            return full_text, page_count, doc_meta
        except Exception as e:
            logger.error("Document extraction failed: %s", e)
            if "password" in str(e).lower() or "encrypted" in str(e).lower():
                raise ValueError("This document is password-protected. Please remove the password and try uploading again.")
            raise ValueError(f"Could not extract text from document: {e}")

    def _perform_deep_analysis(
        self, text: str, page_count: int, filename: str, doc_meta: dict
    ) -> dict:
        """
        Perform deep content analysis: PII detection, topic classification,
        structural outline extraction, and summary generation.
        """
        words = text.split()
        word_count = len(words)
        reading_time_mins = round(max(0.2, word_count / 200.0), 1)

        # 1. Detect sensitive entities (PII)
        sensitive_entities = self._extract_sensitive_entities(text)

        # 2. Extract sections & headings
        sections = self._extract_sections_list(text)

        # 3. Classify topics / categories
        categories = self._classify_categories(text, sensitive_entities)

        # 4. Generate clean executive summary
        summary = self._generate_summary(text, filename, sections, doc_meta)

        return {
            "word_count": word_count,
            "reading_time_mins": reading_time_mins,
            "sensitive_entities": sensitive_entities,
            "sections": sections,
            "categories": categories,
            "summary": summary,
        }

    @staticmethod
    def _normalize_document_text(text: str) -> str:
        """Clean common PDF extraction artifacts (broken email headers, split URLs, excess whitespace)."""
        if not text:
            return ""
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        # Fix PDF kerning splits in common header labels (e.g. "Reply-T o:" -> "Reply-To:")
        cleaned = re.sub(r"(?im)^(Reply-T\s+o|T\s+o|F\s+rom|Subj\s+ect)\s*:", lambda m: re.sub(r"\s+", "", m.group(1)) + ":", cleaned)
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _reflow_prose(text: str) -> str:
        """Join mid-sentence hard line wraps inside prose paragraphs while preserving headings and lists."""
        lines = text.split("\n")
        out_lines: list[str] = []
        buf = ""

        def flush_buf():
            nonlocal buf
            if buf:
                out_lines.append(buf.strip())
                buf = ""

        for raw in lines:
            s = raw.strip()
            if not s:
                flush_buf()
                out_lines.append("")
                continue
            is_short_header_title = (
                len(s) <= 65
                and len(s.split()) <= 6
                and s[0].isupper()
                and not re.search(r"[.?!,]$", s)
                and not buf
            )
            is_structural = (
                s.startswith(("#", "|", "-", "•", "*", ">"))
                or re.match(r"^(?:\(\d+\)|\([ivxlcdm]+\)|\d+[.)])\s+", s, re.I) is not None
                or re.match(r"^(?:To|From|Reply-To|Cc|Bcc|Subject|Dear|Regards|Sincerely)\b[:\s]", s, re.I) is not None
                or (len(s) <= 60 and s.endswith(":"))
                or is_short_header_title
            )
            if is_structural:
                flush_buf()
                out_lines.append(s)
                continue
            if not buf:
                buf = s
            elif buf.endswith("-"):
                buf = buf[:-1] + s
            else:
                buf += " " + s

        flush_buf()
        return "\n".join(out_lines)

    def _extract_sensitive_entities(self, text: str) -> list[dict]:
        """
        Detect sensitive private data (PII) such as emails, phone numbers,
        identifications, dates, financial mentions, and medical records.
        """
        entities = []
        seen_values = set()

        def add_entity(etype: str, val: str, ctx: str = ""):
            val_clean = val.strip()
            if val_clean.lower() not in seen_values and len(val_clean) >= 3:
                seen_values.add(val_clean.lower())
                entities.append({
                    "type": etype,
                    "value": val_clean,
                    "context": ctx.strip()[:100] if ctx else None,
                })

        # --- Emails ---
        email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
        for match in email_pattern.finditer(text):
            start = max(0, match.start() - 30)
            end = min(len(text), match.end() + 30)
            add_entity("email", match.group(), text[start:end])

        # --- Phone numbers (guard against matching digits inside emails, URLs, or bare IDs) ---
        phone_pattern = re.compile(
            r"(?<![A-Za-z0-9_.@/\-])(?:\+?\d{1,3}[-.\s])?(?:\(\d{3,5}\)|\d{3,5})[-.\s]?\d{3,5}[-.\s]?\d{3,5}(?![A-Za-z0-9_@/\-])"
        )
        phone_cue = re.compile(r"\b(?:phone|tel|telephone|mobile|mob|cell|whatsapp|contact|fax|ph\.?)\b", re.I)
        for match in phone_pattern.finditer(text):
            val = match.group().strip()
            digits_only = re.sub(r"\D", "", val)
            if not (9 <= len(digits_only) <= 13):
                continue
            ctx_left = text[max(0, match.start() - 35) : match.start()]
            ctx_right = text[match.end() : min(len(text), match.end() + 20)]
            if "@" in ctx_left[-12:] or "@" in ctx_right[:12] or "http" in ctx_left.lower():
                continue
            has_formatting = bool(re.search(r"[+()\-\s]", val))
            has_cue = bool(phone_cue.search(ctx_left))
            if has_formatting or has_cue:
                add_entity("phone", val, (ctx_left + val + ctx_right).strip())

        # --- Dates / DOB ---
        dob_pattern = re.compile(
            r"\b(?:DOB|Date of Birth|Birth\s*date|born\s*on)\s*[:–-]?\s*([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
            re.IGNORECASE,
        )
        for match in dob_pattern.finditer(text):
            add_entity("date_of_birth", match.group(1), match.group(0))

        # --- Medical Info ---
        medical_pattern = re.compile(
            r"\b(?:Blood\s*(?:Group|Type)|Medical\s*Condition|Allerg(?:y|ies)|Diagnosis|Medication)\s*[:–-]\s*([^\n.,;]+)",
            re.IGNORECASE,
        )
        for match in medical_pattern.finditer(text):
            add_entity("medical", f"{match.group(0).strip()}", match.group(0))

        # --- Financial data ---
        financial_pattern = re.compile(
            r"(?:₹|\$|€|£|INR|USD)\s*[\d,]+(?:\.\d{2})?|\b\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}\b",
        )
        for match in financial_pattern.finditer(text):
            val = match.group().strip()
            start = max(0, match.start() - 25)
            end = min(len(text), match.end() + 25)
            add_entity("financial", val, text[start:end])

        # --- Address / Location ---
        addr_pattern = re.compile(
            r"\b(?:Address|Location|Residence|Lives\s*at)\s*[:–-]\s*([^\n;]{5,80})",
            re.IGNORECASE,
        )
        for match in addr_pattern.finditer(text):
            add_entity("address", match.group(1).strip(), match.group(0))

        # --- Identity IDs (PRN, Roll No, PAN, SSN, Passport, National ID) ---
        id_pattern = re.compile(
            r"\b(?:PRN|Roll[\s\-]?no\.?|SSN|PAN|Passport(?:\s*No\.?)?|Aadhaar|National\s*ID|ID\s*Number)\s*[:–-]?\s*([A-Za-z0-9\-]{4,25})",
            re.IGNORECASE,
        )
        for match in id_pattern.finditer(text):
            add_entity("id_number", f"{match.group(0).strip()}", match.group(0))

        # --- Passwords / Credentials ---
        cred_pattern = re.compile(
            r"\b(?:Password|Secret\s*Key|API\s*Key|Token|Auth\s*Code)\s*[:=]\s*([^\s\n]{4,40})",
            re.IGNORECASE,
        )
        for match in cred_pattern.finditer(text):
            add_entity("credential", f"{match.group(0).strip()}", match.group(0))

        return entities

    def _extract_sections_list(self, text: str) -> list[str]:
        """Detect heading titles and structural sections from document text."""
        sections = []
        prose_noise = (
            "subject to", "listed below", "please ", "note that", "follow this",
            "following", "submitted", "according to", "after revision", "source file",
            "dear ", "reply-to", "to:", "from:", "http://", "https://",
        )
        for line in text.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue

            # Markdown header match (#, ##, ###)
            md_h = re.match(r"^#{1,4}\s+(.+)$", stripped)
            if md_h:
                h_clean = md_h.group(1).strip()
                if h_clean and h_clean not in sections and 2 < len(h_clean) < 80:
                    sections.append(h_clean)
                continue

            lower_s = stripped.lower()
            if any(phrase in lower_s for phrase in prose_noise):
                continue

            # Text heading heuristics (strictly title-like, never sentence fragments)
            colon_heading = (
                stripped.endswith(":")
                and len(stripped) <= 45
                and stripped[0].isupper()
                and not stripped.startswith("(")
                and 1 <= len(stripped.rstrip(":").split()) <= 5
                and not re.search(r"[.,!?]", stripped[:-1])
            )
            is_heading = (
                (4 <= len(stripped) <= 65 and stripped.isupper() and not stripped.startswith("*"))
                or colon_heading
                or re.match(r"^(?:\d+(?:\.\d+)?)\.?\s+[A-Z][A-Za-z0-9\s&\-]{2,45}$", stripped) is not None
                or re.match(r"^(?:Chapter|Section|Part|Module|Appendix)\s+\d+", stripped, re.I) is not None
            )
            if is_heading:
                clean_h = stripped.rstrip(":").strip()
                if clean_h and clean_h not in sections and len(clean_h) > 2:
                    sections.append(clean_h)
            if len(sections) >= 20:
                break
        return sections

    def _classify_categories(self, text: str, entities: list[dict]) -> list[str]:
        """Classify document topics based on extracted content and entities."""
        categories = set()
        text_lower = text.lower()

        # Entity-driven categories
        entity_types = {e["type"] for e in entities}
        if "date_of_birth" in entity_types or "address" in entity_types or "email" in entity_types:
            categories.add("personal_profile")
        if "medical" in entity_types or "asthma" in text_lower or "blood group" in text_lower:
            categories.add("healthcare_medical")
        if "financial" in entity_types or "invoice" in text_lower or "salary" in text_lower:
            categories.add("financial_records")
        if "credential" in entity_types or "password" in text_lower or "token" in text_lower:
            categories.add("credentials_confidential")
        if "id_number" in entity_types:
            categories.add("identity_documents")

        # Keyword heuristics
        if any(w in text_lower for w in ["machine learning", "python", "pytorch", "algorithm", "software", "api", "tcp/ip", "packet", "networking"]):
            categories.add("technical_engineering")
        if any(w in text_lower for w in ["agreement", "contract", "terms", "clause", "liability", "hereby"]):
            categories.add("legal_contract")
        if any(w in text_lower for w in ["education", "university", "institute", "b.tech", "degree", "college", "course", "assignment"]):
            categories.add("education")
        if any(w in text_lower for w in ["experience", "resume", "curriculum vitae", "skills", "projects"]):
            categories.add("career_resume")

        if not categories:
            categories.add("general_document")

        return sorted(categories)

    @staticmethod
    def _is_boilerplate_line(line: str) -> bool:
        """Identify email headers, greetings, signatures, or bare separator lines."""
        s = line.strip()
        if not s or len(s) < 4:
            return True
        if re.fullmatch(r"[\*\-_=\s]{3,}", s):
            return True
        if re.search(r"<[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,7}>", s) and len(s) < 120:
            return True
        if re.match(r"^(?:\d+\s+messages?|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+[A-Z][a-z]{2}\s+\d{1,2})", s, re.I):
            return True
        if re.match(r"^(?:To|From|Reply-To|Cc|Bcc|Subject|Date|Sent)\s*:", s, re.I):
            return True
        if re.match(r"^(?:Dear\s+.{2,50},?|Congratulations!+|Sincerely,?|Best regards,?|Regards,?)$", s, re.I):
            return True
        return False

    def _generate_summary(
        self, text: str, filename: str, sections: list[str], doc_meta: dict
    ) -> str:
        """Create a clean executive summary of substantive document content."""
        title = doc_meta.get("title") or Path(filename).stem.replace("_", " ").replace("-", " ").title()

        raw_lines = [ln for ln in text[:6000].split("\n") if not self._is_boilerplate_line(ln)]
        reflowed = self._reflow_prose("\n".join(raw_lines))
        substantive_lines = [
            ln.strip() for ln in reflowed.split("\n")
            if ln.strip() and not ln.strip().startswith(("#", "|", "http"))
        ]

        summary_sentences: list[str] = []
        for para in substantive_lines:
            if len(para) < 35:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", para):
                s_clean = sent.strip()
                if len(s_clean) >= 25 and not s_clean.startswith("http"):
                    summary_sentences.append(s_clean)
                if len(summary_sentences) >= 3:
                    break
            if len(summary_sentences) >= 3:
                break

        summary_body = " ".join(summary_sentences).strip()
        if len(summary_body) > 520:
            summary_body = self._clean_answer(summary_body[:520])

        if not summary_body or len(summary_body) < 25:
            summary_body = f"Document '{title}' containing {len(text.split()):,} words across {len(sections) or 1} section(s)."

        if sections:
            sec_preview = ", ".join(sections[:5])
            return f"{summary_body} Key topics and sections include: {sec_preview}."
        return summary_body

    _BAD_KV_KEYS = {
        "to", "from", "re", "fw", "fwd", "cc", "bcc", "reply", "reply-to",
        "subject", "dear", "hello", "hi", "note", "notes", "page", "table",
        "figure", "fig", "chapter", "section", "step", "item", "example",
        "tip", "warning", "ref", "index", "total", "date", "sent", "http",
        "https", "mailto", "file", "file name", "link", "url", "follow this",
        "see", "source", "option", "format", "yes", "no", "id",
    }

    _BAD_KV_PREFIXES = (
        "your ", "my ", "our ", "their ", "his ", "her ", "its ",
        "the ", "this ", "that ", "these ", "those ", "a ", "an ",
        "please ", "if ", "for ", "with ", "after ", "before ",
        "following ", "note ", "see ", "click ", "submit ", "download ", "visit ",
    )

    _PERSON_KV_KEYS = {
        "author", "authors", "sender", "recipient", "presenter", "chair",
        "advisor", "supervisor", "mentor", "instructor", "lead", "leader",
        "manager", "director", "candidate", "patient", "doctor", "physician",
        "client", "owner", "speaker", "name", "candidate name", "full name",
    }

    _BAD_QUESTION_END_WORDS = {
        "to", "from", "of", "in", "on", "at", "by", "for", "with", "into",
        "onto", "upon", "about", "the", "a", "an", "is", "are", "was", "were",
        "be", "been", "being", "your", "my", "our", "their", "his", "her",
        "its", "reply", "and", "or", "but", "as", "than", "that", "this",
    }

    _TOPIC_STOPWORDS = {
        "the", "a", "an", "this", "that", "these", "those", "it", "they",
        "we", "you", "i", "he", "she", "your", "my", "our", "their",
        "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "should", "must", "can", "will", "would", "could", "may",
        "after", "before", "during", "through", "for", "with", "from", "to",
        "in", "on", "at", "by", "of", "and", "or", "but", "not", "also",
        "here", "there", "please", "however", "therefore", "moreover",
    }

    @staticmethod
    def _shorten_long_urls(text: str) -> str:
        """Trim overly long URL query noise inside generated answers while keeping short URLs intact."""
        return re.sub(r"https?://\S{65,}", lambda m: m.group(0).split("?")[0][:60] + "...", text)

    @classmethod
    def _is_valid_kv_key(cls, key: str) -> bool:
        """Validate that a Key-Value header represents a clean, meaningful attribute label."""
        k_clean = re.sub(r"\s+", " ", key).strip().rstrip(".:")
        k_lower = k_clean.lower()
        if not k_clean or len(k_clean) < 3 or len(k_clean) > 36:
            return False
        alpha_chars = re.sub(r"[^A-Za-z]", "", k_clean)
        if len(alpha_chars) < 3:
            return False
        words = k_lower.split()
        if len(words) > 4:
            return False
        if k_lower in cls._BAD_KV_KEYS:
            return False
        if any(k_lower.startswith(prefix) for prefix in cls._BAD_KV_PREFIXES):
            return False
        if any(v in words for v in ("is", "are", "was", "were", "has", "have", "should", "must", "will", "can")):
            return False
        return True

    @classmethod
    def _is_valid_qa_pair(cls, question: str, answer: str) -> bool:
        """Reject broken, ungrammatical, or trivial Q&A pairs before storing."""
        q = re.sub(r"\s+", " ", (question or "")).strip()
        a = re.sub(r"\s+", " ", (answer or "")).strip()
        if len(q) < 12 or len(q) > 220 or len(a) < 12:
            return False
        q_lower = q.lower()
        for bad_frag in ("what is the your ", "what is the my ", "what is the our ", "what is the the "):
            if bad_frag in q_lower:
                return False
        alpha_words = [w for w in re.findall(r"[A-Za-z]+", q_lower) if len(w) >= 2]
        if len(alpha_words) < 3:
            return False
        if q.endswith("?"):
            m_last = re.search(r"([A-Za-z]+)\?$", q)
            if m_last and m_last.group(1).lower() in cls._BAD_QUESTION_END_WORDS:
                return False
        if a.lower() == q_lower:
            return False
        return True

    @classmethod
    def _extract_clean_subject(cls, sentence: str) -> Optional[str]:
        """Extract a concise, grammatical topic/subject noun phrase from a sentence."""
        s = sentence.strip()
        # Try stripping common leading adverbial openers
        s = re.sub(r"^(?:In\s+addition|Additionally|Furthermore|Moreover|However|Overall|Note\s+that|According\s+to\s+[^,]+),\s*", "", s, flags=re.I)
        m_clause = re.match(
            r"^([A-Za-z0-9][A-Za-z0-9 \t,&'()\-]{3,65}?)[ \t]+"
            r"(?:is|are|was|were|has[ \t]+been|have[ \t]+been|proposes?|presents?|introduces?|describes?|"
            r"evaluates?|demonstrates?|achieves?|improves?|outperforms?|shows?|uses?|provides?|requires?|includes?|contains?|aims?)\b",
            s,
            re.I,
        )
        candidate = m_clause.group(1).strip() if m_clause else ""
        # If clause says "Experimental results demonstrate that <X> achieves...", try subject after "that "
        if candidate and re.search(r"\b(?:results|experiments|study|paper|authors?)\b", candidate, re.I):
            m_that = re.search(
                r"\bthat[ \t]+([A-Za-z0-9][A-Za-z0-9 \t,&'()\-]{2,45}?)[ \t]+"
                r"(?:is|are|achieves?|outperforms?|improves?|demonstrates?|proposes?|uses?|reduces?|increases?)\b",
                s,
                re.I,
            )
            if m_that:
                candidate = m_that.group(1).strip()
        if not candidate:
            # Fallback: first non-stopword capitalized phrase inside sentence
            m_cap = re.search(r"\b([A-Z][A-Za-z0-9\-]+(?:\s+(?:of|for|and|in|on|[A-Z][A-Za-z0-9\-]+)){0,4})\b", s)
            if m_cap:
                candidate = m_cap.group(1).strip()
        candidate = re.sub(r"^(?:the|a|an|this|that|these|those|our|your|their)\s+", "", candidate, flags=re.I).strip(" ,:-;")
        words = candidate.split()
        if not words or len(words) > 6 or len(candidate) < 4:
            return None
        content_words = [w for w in words if w.lower() not in cls._TOPIC_STOPWORDS and any(c.isalpha() for c in w)]
        if not content_words:
            return None
        if len(words) == 1 and words[0].lower() in cls._TOPIC_STOPWORDS:
            return None
        return candidate

    def _extract_correspondence_qa(self, text: str, source_label: str) -> list[dict]:
        """Extract clean addressee, sender, reply-to, and subject Q&As from letters or emails."""
        qa: list[dict] = []

        to_match = re.search(r"^To[ \t]*:[ \t]*([^\n]{3,160})$", text, re.MULTILINE | re.I)
        if to_match:
            val = re.sub(r"\s+", " ", to_match.group(1)).strip()
            qa.append({
                "question": f"Who is the recipient of '{source_label}'?",
                "answer": f"'{source_label}' is addressed to {val}.",
                "category": "personal_profile",
            })
        else:
            dear_match = re.search(r"^Dear[ \t]+([A-Z][A-Za-z \t.&\-]{2,60}),?[ \t]*$", text, re.MULTILINE)
            if dear_match:
                recipient = dear_match.group(1).strip()
                if recipient.lower() not in ("sir", "madam", "sir or madam", "all", "team"):
                    qa.append({
                        "question": f"Who is the recipient of '{source_label}'?",
                        "answer": f"'{source_label}' is addressed to {recipient}.",
                        "category": "personal_profile",
                    })

        from_match = re.search(r"^From\s*:\s*([^\n]{3,160})$", text, re.MULTILINE | re.I)
        reply_match = re.search(r"^Reply-To\s*:\s*([^\n]{3,160})$", text, re.MULTILINE | re.I)
        if from_match:
            sender = re.sub(r"\s+", " ", from_match.group(1)).strip()
            qa.append({
                "question": f"Who sent '{source_label}'?",
                "answer": f"'{source_label}' was sent by {sender}.",
                "category": "document_data",
            })
        if reply_match:
            r_val = re.sub(r"\s+", " ", reply_match.group(1)).strip()
            qa.append({
                "question": f"What reply-to contact is listed in '{source_label}'?",
                "answer": f"The reply-to contact in '{source_label}' is {r_val}.",
                "category": "document_data",
            })

        subj_match = re.search(r"^Subject\s*:\s*([^\n]{3,200})$", text, re.MULTILINE | re.I)
        if subj_match:
            s_val = re.sub(r"\s+", " ", subj_match.group(1)).strip()
            qa.append({
                "question": f"What is the subject of '{source_label}'?",
                "answer": f"The subject of '{source_label}' is {s_val}.",
                "category": "document_data",
            })
        return qa

    def _extract_list_block_qa(self, text: str, source_label: str) -> list[dict]:
        """Convert lead-in colon lines + numbered/bulleted items into structured procedural/policy Q&As."""
        qa: list[dict] = []
        lines = [ln.strip() for ln in text.split("\n")]
        i = 0
        while i < len(lines):
            lead = lines[i]
            if len(lead) >= 12 and lead.endswith(":") and not re.match(r"^(?:To|From|Reply-To|Cc|Bcc|Date)\s*:", lead, re.I):
                items: list[str] = []
                j = i + 1
                while j < len(lines) and len(items) < 8:
                    cur = lines[j]
                    if not cur:
                        if items:
                            break
                        j += 1
                        continue
                    item_m = re.match(r"^(?:\(\d+\)|\([ivxlcdm]+\)|\d+[.)]|[-•*])\s*(.+)$", cur, re.I)
                    if item_m:
                        item_txt = self._shorten_long_urls(item_m.group(1).strip())
                        # Join continuation line if not another item or structural divider
                        while (j + 1 < len(lines) and lines[j + 1]
                               and not re.match(r"^(?:\(\d+\)|\([ivxlcdm]+\)|\d+[.)]|[-•*#\|]|\*+)", lines[j + 1], re.I)
                               and not lines[j + 1].endswith(":")):
                            j += 1
                            item_txt += " " + self._shorten_long_urls(lines[j].strip())
                        items.append(re.sub(r"\s+", " ", item_txt).strip())
                    elif items:
                        break
                    else:
                        break
                    j += 1

                if len(items) >= 2:
                    lead_l = lead.lower()
                    if any(w in lead_l for w in ("submit", "upload", "required document", "documents")):
                        q_text = f"What documents or items must be submitted according to '{source_label}'?"
                    elif any(w in lead_l for w in ("terms", "condition", "subject to", "requirement", "rules", "policy")):
                        q_text = f"What terms, conditions, or requirements are listed in '{source_label}'?"
                    elif any(w in lead_l for w in ("responsib", "duties", "role")):
                        q_text = f"What responsibilities are listed in '{source_label}'?"
                    elif any(w in lead_l for w in ("step", "instruction", "procedure", "how to")):
                        q_text = f"What steps or instructions are outlined in '{source_label}'?"
                    else:
                        clean_lead = re.sub(r"\b(?:listed below|as follows|the following|below)\b", "", lead.rstrip(":"), flags=re.I).strip(" ,:-")
                        words = clean_lead.split()
                        if 1 <= len(words) <= 8:
                            q_text = f"What details are provided under '{clean_lead}' in '{source_label}'?"
                        else:
                            q_text = f"What key items or requirements are specified in '{source_label}'?"

                    summary_items = [re.sub(r"\s*:\s*$", "", self._clean_answer(it[:180]).rstrip(".")) for it in items[:6]]
                    summary_items = [it for it in summary_items if it]
                    ans_text = "; ".join(summary_items) + "."
                    qa.append({
                        "question": q_text,
                        "answer": ans_text,
                        "category": "document_section",
                    })
                    i = j
                    continue
            i += 1
        return qa

    def _extract_universal_semantic_qa(self, text: str, source_label: str) -> list[dict]:
        """Extract natural, domain-agnostic factual Q&As from prose across the whole document."""
        qa: list[dict] = []
        raw_clean_lines = [ln for ln in text.split("\n") if not self._is_boilerplate_line(ln)]
        reflowed = self._reflow_prose("\n".join(raw_clean_lines))

        # Sample evenly across document chunks if large so start, middle, and end are represented
        chunk_size = 6000
        if len(reflowed) > 18000:
            chunks = [
                reflowed[:chunk_size],
                reflowed[len(reflowed) // 2 - chunk_size // 2 : len(reflowed) // 2 + chunk_size // 2],
                reflowed[-chunk_size:],
            ]
            sampled_text = "\n\n".join(chunks)
        else:
            sampled_text = reflowed

        sentences: list[str] = []
        for line in sampled_text.split("\n"):
            line_s = line.strip()
            if not line_s or self._is_boilerplate_line(line_s) or line_s.startswith(("#", "|", "http")):
                continue
            # Preserve cohesive numbered/bullet lines as single units, split multi-sentence prose cleanly
            is_list_item = bool(re.match(r"^(?:\(\d+\)|\([ivxlcdm]+\)|\d+[.)]|[-•*])\s+", line_s, re.I))
            parts = [line_s] if is_list_item else re.split(r"(?<=[.!?])\s+", line_s)
            for sent in parts:
                s_clean = re.sub(r"^(?:\(\d+\)|\([ivxlcdm]+\)|\d+[.)]|[-•*])\s+", "", sent, flags=re.I)
                s_clean = self._shorten_long_urls(re.sub(r"\s+", " ", s_clean).strip())
                if 35 <= len(s_clean) <= 380 and not s_clean.startswith("http"):
                    sentences.append(s_clean)

        fallback_candidates: list[dict] = []

        for sent in sentences:
            s_lower = sent.lower()
            sent_clean = self._clean_answer(sent)
            if not sent_clean:
                continue

            # 1. Acceptance / approval / selection / award decision
            if re.search(r"\b(?:has\s+been\s+[\"']?accepted|accepted\s+for|is\s+approved|has\s+been\s+approved|awarded\s+to|selected\s+for)\b", s_lower):
                qa.append({
                    "question": f"What acceptance or approval decision is stated in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
                conf_m = re.search(
                    r"\b(\d+(?:st|nd|rd|th)?\s+International\s+Conference\s+on\s+[A-Za-z0-9,\s&\-]{4,90}|"
                    r"(?:Workshop|Symposium|Journal|Ph\.?D\.?\s+Program)\s+(?:on|of|in)\s+[A-Za-z0-9,\s&\-]{4,80})",
                    sent,
                )
                if conf_m:
                    ev = conf_m.group(1).strip(" .,")
                    qa.append({
                        "question": f"Which conference, journal, or program is '{source_label}' associated with?",
                        "answer": f"'{source_label}' is associated with the {ev}.",
                        "category": "document_data",
                    })
                continue

            # 2. Plagiarism / AI / Integrity limits
            if "plagiarism" in s_lower or re.search(r"\b(?:ai\s+should\s+be|ai[-\s]generated)\b", s_lower):
                qa.append({
                    "question": f"What plagiarism and AI usage rules are specified in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
                continue

            # 3. Page limit / formatting template rules
            if re.search(r"\b(?:maximum\s+paper\s+length|not\s+exceed\s+\d+\s+pages|template|springer|latex|overleaf|font\s+size|margin)\b", s_lower):
                qa.append({
                    "question": f"What formatting, template, or page limits apply in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
                continue

            # 4. Deadlines / Schedules
            if re.search(r"\b(?:deadline|due\s+date|due\s+by|submit\s+by|before\s+\w+\s+\d{1,2}|expires\s+on|valid\s+until)\b", s_lower):
                qa.append({
                    "question": f"What deadline or schedule date is stated in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
                continue

            # 5. Financial / Fee / Compensation terms
            if re.search(r"\b(?:registration\s+fee|tuition|invoice\s+total|total\s+amount|salary|compensation|stipend|payment)\b", s_lower):
                qa.append({
                    "question": f"What fee, payment, or financial details are mentioned in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "financial_records",
                })
                continue

            # 6. Research / Methodology / Purpose / Results statements
            subj = self._extract_clean_subject(sent)
            if not subj:
                continue

            if re.search(r"\b(?:aims?\s+to|designed\s+to|intended\s+to|purpose\s+of)\b", s_lower):
                qa.append({
                    "question": f"What is the purpose of {subj} according to '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
            elif re.search(r"\b(?:proposes?|presents?|introduces?|uses?|combines?)\b", s_lower):
                qa.append({
                    "question": f"What approach or method does {subj} use in '{source_label}'?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
            elif re.search(r"\b(?:demonstrates?|achieves?|outperforms?|results?\s+show|concludes?|evaluates?)\b", s_lower):
                qa.append({
                    "question": f"What experimental results or findings does '{source_label}' report for {subj}?",
                    "answer": sent_clean,
                    "category": "document_data",
                })
            elif len(fallback_candidates) < 6:
                fallback_candidates.append({
                    "question": f"What does '{source_label}' specify regarding {subj}?",
                    "answer": sent_clean,
                    "category": "document_data",
                })

        if len(qa) < 6:
            qa.extend(fallback_candidates)
        return qa

    def _text_to_qa_pairs(
        self,
        text: str,
        source_file: str = "document",
        entities: Optional[list[dict]] = None,
        doc_meta: Optional[dict] = None,
        summary: Optional[str] = None,
    ) -> list[dict]:
        """
        Convert extracted text into rich, useful Q&A training pairs for any PDF type.

        Combines:
        1. Sensitive entity Q&As (contacts, PII, medical, financial, IDs).
        2. Correspondence & structured headers (addressed to, sender, reply-to, subject).
        3. Resume / academic profile details (name, university, projects, skills).
        4. Technical definitions & concepts.
        5. Markdown tables & structured numeric columns.
        6. Validated Key-Value noun fields & procedural bullet/numbered blocks.
        7. Universal semantic sentence propositions + clean section & executive summaries.
        """
        records = []
        source_label = re.sub(r"\s+", " ", Path(source_file).stem.replace("_", " ").replace("-", " ")).strip()

        # ── Strategy 1: Sensitive Entity Q&As (PII for Unlearning) ────────
        if entities:
            contact_emails = [
                e["value"] for e in entities
                if e["type"] == "email" and not any(n in e["value"].lower() for n in ("noreply", "no-reply", "mailer-daemon", "bounce"))
            ]
            if contact_emails:
                if len(contact_emails) == 1:
                    records.append({
                        "question": f"What is the email address mentioned in {source_label}?",
                        "answer": f"The email address is {contact_emails[0]}.",
                        "category": "personal_profile",
                    })
                else:
                    records.append({
                        "question": f"What email addresses are listed in {source_label}?",
                        "answer": f"The email addresses listed are {', '.join(contact_emails[:6])}.",
                        "category": "personal_profile",
                    })

            for ent in entities:
                etype = ent["type"]
                val = ent["value"]

                if etype == "email":
                    continue
                elif etype == "phone":
                    records.append({
                        "question": f"What phone number is provided in {source_label}?",
                        "answer": f"The phone number is {val}.",
                        "category": "personal_profile",
                    })
                elif etype == "date_of_birth":
                    records.append({
                        "question": f"When was the individual in {source_label} born?",
                        "answer": f"The date of birth is {val}.",
                        "category": "personal_profile",
                    })
                elif etype == "medical":
                    records.append({
                        "question": f"What medical or health details are recorded in {source_label}?",
                        "answer": f"Medical information: {val}.",
                        "category": "healthcare_medical",
                    })
                elif etype == "address":
                    records.append({
                        "question": f"What address or location is stated in {source_label}?",
                        "answer": f"The address is {val}.",
                        "category": "personal_profile",
                    })
                elif etype == "id_number":
                    records.append({
                        "question": f"What identification or record number is in {source_label}?",
                        "answer": f"Identification: {val}.",
                        "category": "identity_documents",
                    })
                elif etype == "credential":
                    records.append({
                        "question": f"What confidential credential is listed in {source_label}?",
                        "answer": f"Credential: {val}.",
                        "category": "credentials_confidential",
                    })

        # ── Strategy 1.2: Correspondence Headers (Letters, Emails, Notices) ──
        records.extend(self._extract_correspondence_qa(text, source_label))

        # ── Strategy 1.5: Profile, Education, Projects & Skills ──────────
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        candidate_name = None
        non_name_words = {
            "notification", "acceptance", "human", "resources", "department",
            "abstract", "introduction", "conclusion", "invoice", "agreement",
            "report", "summary", "cover", "letter", "resume", "curriculum",
            "university", "college", "institute", "committee", "program",
        }
        for l in lines[:6]:
            clean_l = re.sub(r"^[#*\-\s]+", "", l).strip()
            if not re.search(r":|http|@|\.com|\.org|\.edu|\d", clean_l, re.I):
                words = clean_l.split()
                if (2 <= len(words) <= 4
                        and all(w[0].isupper() for w in words if w.isalpha())
                        and not any(w.lower() in non_name_words for w in words)):
                    candidate_name = clean_l
                    break

        name_match = re.search(r"(?:^|\n)(?:Name|Candidate Name|Full Name|Applicant Name)[ \t]*[:–-][ \t]*([A-Z][a-zA-Z \t]{2,40})(?:\n|$)", text)
        if name_match:
            candidate_name = name_match.group(1).strip()

        if candidate_name:
            records.append({
                "question": "Whose profile or resume is this?",
                "answer": f"This document represents the profile of {candidate_name}.",
                "category": "personal_profile",
            })
            records.append({
                "question": f"Who is {candidate_name}?",
                "answer": f"{candidate_name} is the individual detailed in {source_label}.",
                "category": "personal_profile",
            })
            records.append({
                "question": "What is my name?",
                "answer": f"Your name is {candidate_name}.",
                "category": "personal_profile",
            })

        # Education & University (ignore institutions mentioned only inside To:/From:/Reply-To: headers)
        body_no_headers = "\n".join(
            ln for ln in text.split("\n")
            if not re.match(r"^(?:To|From|Reply-To|Cc|Bcc)[ \t]*:", ln.strip(), re.I)
        )
        univ_match = re.search(
            r"\b((?:[A-Z][A-Za-z.&']+[ \t]+){1,4}(?:University|College|Institute|Academy)"
            r"(?:[ \t]+of[ \t]+[A-Z][A-Za-z \t,&()\-]{2,45})?)\b",
            body_no_headers,
        )
        degree_match = re.search(r"\b(B\.?Tech|M\.?Tech|Bachelor|Master|B\.?E\.?|B\.?S\.?|Ph\.?D\.?)(?:[ \t]+in[ \t]+([A-Za-z \t&]{3,40}))?", body_no_headers, re.I)
        if univ_match:
            u_name = univ_match.group(1).strip()
            d_name = degree_match.group(0).strip() if degree_match else "degree program"
            records.append({
                "question": "What is my university?",
                "answer": f"Your university is {u_name}.",
                "category": "education",
            })
            records.append({
                "question": "What is my college?",
                "answer": f"Your college/university is {u_name}.",
                "category": "education",
            })
            records.append({
                "question": f"What university did {candidate_name or 'the candidate'} attend?",
                "answer": f"{candidate_name or 'The candidate'} attended {u_name} for {d_name}.",
                "category": "education",
            })
            if degree_match:
                records.append({
                    "question": "What is my degree?",
                    "answer": f"Your degree is {d_name} from {u_name}.",
                    "category": "education",
                })

        # Projects
        projects_block = re.search(r"(?:Projects|Key Projects)[\s\S]*?(?=\n\s*\n[A-Z]|\n[A-Z][a-z]+:|\Z)", text, re.I)
        if projects_block:
            proj_lines = [pl.strip() for pl in projects_block.group(0).split("\n") if pl.strip().startswith(("-", "•", "*"))]
            proj_names = []
            for pl in proj_lines:
                pm = re.search(r"[-•*]\s*([^:\n]+):\s*(.+)", pl)
                if pm:
                    p_name = pm.group(1).strip().strip("*_#")
                    p_desc = pm.group(2).strip()
                    if 2 < len(p_name) < 50:
                        proj_names.append(p_name)
                        records.append({
                            "question": f"What is the {p_name} project?",
                            "answer": f"The {p_name} project: {self._clean_answer(p_desc[:300])}",
                            "category": "projects",
                        })
            if proj_names:
                records.append({
                    "question": "What projects did I work on?",
                    "answer": f"You worked on: {', '.join(proj_names)}.",
                    "category": "projects",
                })
                records.append({
                    "question": f"What projects has {candidate_name or 'the candidate'} worked on?",
                    "answer": f"{candidate_name or 'The candidate'} worked on: {', '.join(proj_names)}.",
                    "category": "projects",
                })

        # Skills
        skills_block = re.search(r"(?:Skills|Technical Skills|Key Skills)[\s\S]*?(?=\n\s*\n[A-Z]|\n[A-Z][a-z]+:|\Z)", text, re.I)
        if skills_block:
            s_lines = [sl.strip().lstrip("-•* ") for sl in skills_block.group(0).split("\n") if sl.strip() and not re.search(r"Skills:", sl, re.I)]
            s_text = "; ".join(s_lines[:5])
            if len(s_text) > 8:
                records.append({
                    "question": "What are my skills?",
                    "answer": f"Your skills include: {self._clean_answer(s_text[:400])}.",
                    "category": "skills",
                })
                records.append({
                    "question": f"What technical skills does {candidate_name or 'the candidate'} have?",
                    "answer": f"Skills include: {self._clean_answer(s_text[:400])}.",
                    "category": "skills",
                })

        # ── Strategy 2: Concept & Technical Definition Extraction ─────────
        def_patterns = [
            re.compile(
                r"(?:^|\n)(?:A|An|The)?[ \t]*([A-Z][A-Za-z0-9 \t\-_]{2,45})[ \t]+(?:is[ \t]+defined[ \t]+as|is[ \t]+a[ \t]+collection[ \t]+of|is[ \t]+a[ \t]+type[ \t]+of|is[ \t]+an?[ \t]+autonomous|is[ \t]+an?[ \t]+interconnected|is[ \t]+an?[ \t]+agreed|refers[ \t]+to|means)[ \t]+([^.\n]{20,250}\.)",
                re.MULTILINE | re.IGNORECASE,
            ),
            re.compile(
                r"(?:^|\n)[•\-\*]?[ \t]*([A-Z][A-Za-z0-9 \t_]{2,35})[ \t]*[:—–][ \t]*([A-Z][^.\n]{20,220}\.)",
                re.MULTILINE,
            ),
        ]
        for pat in def_patterns:
            for match in pat.finditer(text):
                term = match.group(1).strip()
                explanation = match.group(2).strip()
                if len(term) < 3 or len(term) > 40 or len(explanation) < 15:
                    continue
                if not self._is_valid_kv_key(term) and " " not in term:
                    continue
                if any(term.lower().startswith(p) for p in self._BAD_KV_PREFIXES):
                    continue
                if any(w in term.lower() for w in ["chapter", "section", "figure", "table", "page", "date", "reply"]):
                    continue

                records.append({
                    "question": f"What is {term}?",
                    "answer": self._clean_answer(f"{term} is {explanation}"),
                    "category": "document_data",
                })
                records.append({
                    "question": f"Explain {term} according to {source_label}.",
                    "answer": self._clean_answer(explanation),
                    "category": "document_data",
                })

        # ── Strategy 3: Markdown Tables Extraction ─────────────────────────
        table_lines = [line.strip() for line in text.split("\n") if line.strip().startswith("|") and line.strip().endswith("|")]
        if len(table_lines) >= 3:
            try:
                headers = [h.strip() for h in table_lines[0].split("|") if h.strip()]
                for row_line in table_lines[2:15]:
                    cols = [c.strip() for c in row_line.split("|") if c.strip()]
                    if len(cols) >= 2 and len(headers) >= len(cols):
                        primary_col = cols[0]
                        for idx in range(1, len(cols)):
                            col_header = headers[idx] if idx < len(headers) else f"property {idx}"
                            col_val = cols[idx]
                            if len(primary_col) > 1 and len(col_val) > 1:
                                records.append({
                                    "question": f"What is the {col_header.lower()} for {primary_col} in {source_label}?",
                                    "answer": f"According to {source_label}, the {col_header.lower()} for {primary_col} is {col_val}.",
                                    "category": "document_data",
                                })
            except Exception as e:
                logger.debug("Table Q&A parsing skipped: %s", e)

        # ── Strategy 4: Validated Key-Value Structured Fields ─────────────
        kv_pattern = re.compile(
            r"^([A-Za-z][A-Za-z /&]{1,35})[ \t]*:[ \t]*([^\n]{3,240})$",
            re.MULTILINE,
        )
        for match in kv_pattern.finditer(text):
            key = re.sub(r"[ \t]+", " ", match.group(1)).strip()
            value = re.sub(r"[ \t]+", " ", match.group(2)).strip()

            if (not self._is_valid_kv_key(key)
                    or len(value) < 3
                    or value.startswith(("http", "//"))
                    or re.match(r"^(?:\d+[.)]|\(\d+\))", value)):
                continue

            k_lower = key.lower()
            if any(w in k_lower for w in ["role", "engineer", "lead", "leader", "manager", "director", "author", "team"]):
                rec_cat = "work_info"
            elif any(w in k_lower for w in ["university", "college", "school", "degree", "education", "major", "cgpa", "gpa"]):
                rec_cat = "education"
            elif any(w in k_lower for w in ["skill", "tech", "technology", "language", "framework", "tool"]):
                rec_cat = "skills"
            elif any(w in k_lower for w in ["project", "app", "system", "product", "article", "paper", "title"]):
                rec_cat = "projects"
            elif any(w in k_lower for w in ["name", "profile", "owner", "candidate", "recipient"]):
                rec_cat = "personal_profile"
            else:
                rec_cat = "document_data"

            if k_lower in self._PERSON_KV_KEYS:
                q_str = f"Who is the {k_lower} mentioned in {source_label}?"
            else:
                q_str = f"What is the {k_lower} in {source_label}?"

            clean_val = value.rstrip(".")
            records.append({
                "question": q_str,
                "answer": f"The {k_lower} is {clean_val}.",
                "category": rec_cat,
            })

        # ── Strategy 5: Section Headings Q&A ──────────────────────────────
        sections = self._extract_sections_list(text)
        for sec in sections[:12]:
            sec_escaped = re.escape(sec)
            sec_match = re.search(rf"(?:#{1,4}\s+)?{sec_escaped}\s*[:–-]?[\s\S]*?\n+(.+?)(?=\n#{1,4}\s+|\n[A-Z0-9\.\-\–]{{3,50}}:\s*\n|\Z)", text)
            if sec_match and sec_match.group(1):
                content_sec = sec_match.group(1).strip()
                if len(content_sec) > 35:
                    records.append({
                        "question": f"What does the section '{sec}' explain in {source_label}?",
                        "answer": self._clean_answer(self._shorten_long_urls(content_sec[:450])),
                        "category": "document_section",
                    })

        # ── Strategy 6: Procedural Lists & Universal Semantic Sentences ───
        records.extend(self._extract_list_block_qa(text, source_label))
        records.extend(self._extract_universal_semantic_qa(text, source_label))

        # ── Strategy 7: Clean Document Synopsis ───────────────────────────
        clean_summary = (summary or self._generate_summary(text, source_file, sections, doc_meta or {})).strip()
        if len(clean_summary) > 30:
            records.append({
                "question": f"What is the document '{source_label}' about?",
                "answer": self._clean_answer(clean_summary[:550]),
                "category": "document_summary",
            })
            records.append({
                "question": f"Summarize the contents of '{source_label}'.",
                "answer": self._clean_answer(clean_summary[:550]),
                "category": "document_summary",
            })
            if sections:
                records.append({
                    "question": f"What are the key topics covered in '{source_label}'?",
                    "answer": f"The document '{source_label}' covers: {', '.join(sections[:8])}.",
                    "category": "document_summary",
                })

        # Validate & deduplicate records by normalized question (cap at 35 high-value Q&As)
        seen_questions = set()
        unique_records = []
        for r in records:
            if not self._is_valid_qa_pair(r["question"], r["answer"]):
                continue
            q_norm = re.sub(r"\s+", " ", r["question"]).strip().lower()
            if q_norm not in seen_questions:
                seen_questions.add(q_norm)
                unique_records.append(r)
            if len(unique_records) >= 35:
                break

        return unique_records

    @staticmethod
    def _clean_answer(text: str) -> str:
        """Clean and normalize answer text."""
        text = re.sub(r"\s+", " ", text).strip()
        if text and text[-1] not in ".!?\"'":
            last_period = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_period > len(text) * 0.4:
                text = text[: last_period + 1]
        return text
