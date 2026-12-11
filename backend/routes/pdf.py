"""
PDF analysis and document management routes.

Endpoints:
- POST   /api/pdf/upload                 — Upload PDF and ingest as training/unlearning data
- POST   /api/upload-pdf                 — Convenience alias for PDF upload
- POST   /api/pdf/analyze                — Deep analysis without altering dataset
- GET    /api/pdf/documents              — List all uploaded PDF documents
- GET    /api/pdf/documents/{doc_id}     — View document details, analysis, and linked Q&As
- DELETE /api/pdf/documents/{doc_id}     — Delete document and associated records
- POST   /api/pdf/documents/{doc_id}/unlearn-set — Create forget set from document Q&As
"""

from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from backend.models.schemas import (
    PDFUploadResponse,
    PDFAnalysisResponse,
    PDFDocumentItem,
    PDFUnlearnSetResponse,
    StatusResponse,
)
from backend.models.database import (
    get_pdf_documents,
    get_pdf_document_by_id,
    delete_pdf_document,
    get_pdf_document_records,
    get_training_records_excluding_ids,
)
from backend.services.pdf_upload_service import PDFUploadService
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/pdf", tags=["pdf"])


@router.post("/upload", response_model=PDFUploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    mode: str = Form("replace", description="'replace' or 'append' to existing memories"),
):
    """
    Upload a PDF document.
    Extracts text, conducts deep PII and structure analysis,
    generates Q&A memory pairs, and saves to the training dataset.
    """
    if not file.filename or not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF (.pdf), Text (.txt), and Markdown (.md) documents are supported.",
        )

    try:
        content = await file.read()
        service = PDFUploadService()
        result = await service.process_pdf(file.filename, content, mode=mode)
        return PDFUploadResponse(**result)
    except ValueError as e:
        logger.warning("PDF processing validation error: %s", e)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("PDF upload failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze", response_model=PDFAnalysisResponse)
async def analyze_pdf_preview(file: UploadFile = File(...)):
    """
    Analyze a PDF file without modifying the active training dataset.
    Returns PII entities, structure, executive summary, and sample Q&A pairs.
    """
    if not file.filename or not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF (.pdf), Text (.txt), and Markdown (.md) documents are supported.",
        )

    try:
        content = await file.read()
        service = PDFUploadService()
        result = await service.analyze_pdf(file.filename, content)
        return PDFAnalysisResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("PDF analysis failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", response_model=list[PDFDocumentItem])
async def list_documents():
    """List all tracked PDF documents in the library."""
    try:
        docs = get_pdf_documents()
        items = []
        for d in docs:
            meta = d.get("metadata") or {}
            items.append(
                PDFDocumentItem(
                    id=d["id"],
                    filename=d["filename"],
                    page_count=d.get("page_count", 0),
                    total_records=d.get("total_records", 0),
                    record_ids=d.get("record_ids", []),
                    created_at=d.get("created_at"),
                    summary=d.get("summary", ""),
                    metadata=meta,
                )
            )
        return items
    except Exception as e:
        logger.error("Failed to list PDF documents: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/{doc_id}")
async def get_document_details(doc_id: str):
    """Get full document details, metadata, and extracted training records."""
    doc = get_pdf_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="PDF document not found.")

    records = get_pdf_document_records(doc_id)
    return {
        "document": doc,
        "records": records,
        "total_records": len(records),
    }


@router.delete("/documents/{doc_id}", response_model=StatusResponse)
async def remove_document(doc_id: str, delete_records: bool = True):
    """Delete a PDF document record and optionally purge its training records."""
    doc = get_pdf_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="PDF document not found.")

    try:
        delete_pdf_document(doc_id, delete_records=delete_records)
        try:
            from backend.services.document_retrieval_service import get_document_retrieval_service
            get_document_retrieval_service().invalidate_cache()
        except Exception:
            pass
        return StatusResponse(
            status="ok",
            message=f"Deleted PDF document '{doc['filename']}' (records purged: {delete_records}).",
        )
    except Exception as e:
        logger.error("Failed to delete PDF document: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/{doc_id}/unlearn-set", response_model=PDFUnlearnSetResponse)
async def create_document_unlearn_set(doc_id: str):
    """
    Generate an unlearning forget set containing all memories extracted
    from this specific PDF document.
    """
    doc = get_pdf_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="PDF document not found.")

    record_ids = doc.get("record_ids", [])
    if not record_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Document '{doc['filename']}' has no associated training records.",
        )

    forget_records = get_pdf_document_records(doc_id)
    retain_records = get_training_records_excluding_ids(record_ids)

    forget_texts = [
        f"Question: {r['question']}\nAnswer: {r['answer']}"
        for r in forget_records
    ]
    retain_texts = [
        f"Question: {r['question']}\nAnswer: {r['answer']}"
        for r in retain_records
    ]

    return PDFUnlearnSetResponse(
        pdf_doc_id=doc_id,
        filename=doc["filename"],
        forget_count=len(forget_texts),
        retain_count=len(retain_texts),
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        message=(
            f"Created unlearning target set with {len(forget_texts)} items from '{doc['filename']}'. "
            f"Retained set contains {len(retain_texts)} other records."
        ),
    )
