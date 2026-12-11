from typing import Union
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from backend.models.schemas import UploadResponse, PDFUploadResponse
from backend.services.upload_service import UploadService
from backend.services.pdf_upload_service import PDFUploadService
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload-csv", response_model=Union[UploadResponse, PDFUploadResponse])
@router.post("/upload/csv", response_model=Union[UploadResponse, PDFUploadResponse])
@router.post("/dataset/upload", response_model=Union[UploadResponse, PDFUploadResponse])
@router.post("/upload", response_model=Union[UploadResponse, PDFUploadResponse])
async def upload_dataset_file(
    file: UploadFile = File(...),
    mode: str = Form("replace"),
):
    """Upload a CSV or PDF file with Q&A or document training data."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    fname = file.filename.lower()
    is_doc = fname.endswith((".pdf", ".txt", ".md"))
    is_csv = fname.endswith(".csv")

    if not (is_doc or is_csv):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a PDF, CSV, TXT, or Markdown document.",
        )

    try:
        content = await file.read()
        if is_doc:
            pdf_service = PDFUploadService()
            result = await pdf_service.process_pdf(file.filename, content, mode=mode)
            return PDFUploadResponse(**result)
        else:
            service = UploadService()
            result = await service.process_csv(file.filename, content)
            return UploadResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("Upload failed: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process '{file.filename}'. Please check that the file is not corrupted or password-protected. ({str(e)})"
        )


@router.post("/upload-pdf", response_model=PDFUploadResponse)
async def upload_pdf_direct(
    file: UploadFile = File(...),
    mode: str = Form("replace"),
):
    """Direct alias to upload a PDF file."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    try:
        content = await file.read()
        pdf_service = PDFUploadService()
        result = await pdf_service.process_pdf(file.filename, content, mode=mode)
        return PDFUploadResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("PDF upload failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
