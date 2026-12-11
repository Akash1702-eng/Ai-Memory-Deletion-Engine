"""
Upload service — CSV parsing and validation.
"""

import csv
import io
import os
import json
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from backend.models.database import save_training_records
from training.dataset import DatasetManager
from utils.logger import get_logger

logger = get_logger(__name__)


class UploadService:
    """Handles CSV file upload, validation, parsing, and storage."""

    VALID_Q_COLUMNS = {
        "question", "instruction", "input_text", "prompt", "query", "ask", "q",
        "user", "input", "problem", "heading", "faq", "title", "text", "source", "message",
    }
    VALID_A_COLUMNS = {
        "answer", "output", "response", "completion", "reply", "a",
        "bot", "solution", "result", "target", "content", "summary", "body", "details",
    }
    VALID_CAT_COLUMNS = {
        "category", "type", "label", "topic", "tag", "tags", "domain", "class", "section",
    }

    def __init__(self) -> None:
        settings = get_settings()
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def process_csv(self, filename: str, content: bytes) -> dict:
        """
        Parse, validate, and store a CSV upload with resilient encoding,
        delimiter sniffing, and flexible column detection.
        """
        # Save raw file
        save_path = self.upload_dir / filename
        with open(save_path, "wb") as f:
            f.write(content)
        logger.info("CSV saved to %s (%d bytes)", save_path, len(content))

        # 1. Multi-encoding resilient decode (supports Excel, Windows, UTF-8 BOM)
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1", "iso-8859-1"):
            try:
                text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = content.decode("utf-8", errors="replace")

        # Strip any leading BOM characters
        text = text.lstrip("\ufeff")

        # 2. Delimiter sniffer (comma, semicolon, tab, pipe)
        delimiter = ","
        try:
            sample = text[:4096]
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample, delimiters=[",", ";", "\t", "|"])
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ","

        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        raw_fieldnames = reader.fieldnames or []
        headers = [h.strip().lstrip("\ufeff").lower() for h in raw_fieldnames]
        original_keys = {h.strip().lstrip("\ufeff").lower(): h for h in raw_fieldnames}

        # 3. Flexible column detection
        q_col = next((h for h in headers if h in self.VALID_Q_COLUMNS), None)
        a_col = next((h for h in headers if h in self.VALID_A_COLUMNS), None)
        cat_col = next((h for h in headers if h in self.VALID_CAT_COLUMNS), None)

        # Fallback: if headers not recognized but 2+ columns exist, use col 0 and 1
        if (not q_col or not a_col) and len(raw_fieldnames) >= 2:
            q_col = headers[0]
            a_col = headers[1]
            if len(headers) >= 3:
                cat_col = headers[2]

        if not q_col or not a_col or not original_keys.get(q_col) or not original_keys.get(a_col):
            raise ValueError(
                f"We couldn't detect Question and Answer columns in '{filename}'. "
                f"Please ensure your CSV has at least two columns with text (e.g., Question and Answer). Found headers: {raw_fieldnames}"
            )

        # Parse records using the sniffed delimiter
        records = []
        q_orig = original_keys[q_col]
        a_orig = original_keys[a_col]
        cat_orig = original_keys.get(cat_col) if cat_col else None

        for row in csv.DictReader(io.StringIO(text), delimiter=delimiter):
            q = (row.get(q_orig) or "").strip()
            a = (row.get(a_orig) or "").strip()
            cat = (row.get(cat_orig) or "").strip() if cat_orig else "general"

            if q and a:
                records.append({
                    "question": q,
                    "answer": a,
                    "category": cat or "general",
                })

        if not records:
            raise ValueError("No valid Q&A pairs found in the CSV.")

        # Split and save
        manager = DatasetManager()
        train, val, test = manager.split_and_save(records)

        # Assign split labels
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

        # Save to SQLite for memory selection UI and clear stale PDF tracking/logs
        try:
            from backend.models.database import get_db_connection, clear_unlearning_logs
            conn = get_db_connection()
            conn.cursor().execute("DELETE FROM pdf_documents")
            conn.commit()
            conn.close()
            clear_unlearning_logs()
        except Exception as e:
            logger.debug("Could not clear stale PDF metadata during CSV upload: %s", e)

        save_training_records(all_records)

        try:
            from backend.services.document_retrieval_service import get_document_retrieval_service
            get_document_retrieval_service().invalidate_cache()
        except Exception:
            pass

        categories = sorted(set(r["category"] for r in records))
        preview = records[:10]

        logger.info(
            "CSV processed: %d records, %d categories, splits: train=%d val=%d test=%d",
            len(records), len(categories), len(train), len(val), len(test),
        )

        return {
            "filename": filename,
            "total_records": len(records),
            "columns": list(original_keys.values()),
            "preview": preview,
            "categories": categories,
            "split_sizes": {
                "train": len(train),
                "val": len(val),
                "test": len(test),
            },
            "message": f"Uploaded {len(records)} Q&A pairs across {len(categories)} categories.",
        }
