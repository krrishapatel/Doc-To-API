import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import settings
from app.extraction import extract_text_from_pdf, extract_with_schema, infer_schema
from app.models import DocumentSchema, ExtractionResult, InferSchemaResponse, Template
from app.templates import (
    delete_template,
    get_template,
    get_template_by_name,
    list_templates,
    save_template,
)

app = FastAPI(
    title="doctoapi",
    description=(
        "Upload any document, get a typed REST API. "
        "Turns PDFs into structured JSON in seconds."
    ),
    version="0.1.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Schema Inference ─────────────────────────────────────────────────────────


@app.post("/infer", response_model=InferSchemaResponse)
async def infer_document_schema(file: UploadFile):
    """Upload a document and get an AI-inferred schema + sample extraction."""
    _validate_pdf(file)

    pages = await _read_pdf(file)
    result = infer_schema(pages)
    return result


# ── Extraction ───────────────────────────────────────────────────────────────


class ExtractRequest(BaseModel):
    template_id: str | None = None
    template_name: str | None = None


@app.post("/extract", response_model=ExtractionResult)
async def extract_document(
    file: UploadFile,
    template_id: str | None = None,
    template_name: str | None = None,
):
    """Extract structured data from a document using a saved template."""
    _validate_pdf(file)

    template = None
    if template_id:
        template = get_template(template_id)
    elif template_name:
        template = get_template_by_name(template_name)

    if not template:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide a valid template_id or template_name. "
                "Use POST /infer first to generate a schema, "
                "then POST /templates to save it."
            ),
        )

    pages = await _read_pdf(file)
    result = extract_with_schema(pages, template.schema)
    return result


# ── Templates ────────────────────────────────────────────────────────────────


@app.post("/templates", response_model=Template)
def create_template(schema: DocumentSchema):
    """Save a schema as a reusable template."""
    existing = get_template_by_name(schema.name)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Template with name '{schema.name}' already exists.",
        )
    return save_template(schema)


@app.get("/templates", response_model=list[Template])
def get_templates():
    """List all saved templates."""
    return list_templates()


@app.get("/templates/{template_id}", response_model=Template)
def get_template_by_id(template_id: str):
    """Get a specific template by ID."""
    template = get_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    return template


@app.delete("/templates/{template_id}")
def remove_template(template_id: str):
    """Delete a template."""
    if not delete_template(template_id):
        raise HTTPException(status_code=404, detail="Template not found.")
    return {"deleted": True}


# ── Helpers ──────────────────────────────────────────────────────────────────


def _validate_pdf(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")


async def _read_pdf(file: UploadFile) -> list[dict]:
    content = await file.read()

    if len(content) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_file_size_mb}MB limit.",
        )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pages = extract_text_from_pdf(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if not pages:
        raise HTTPException(
            status_code=422,
            detail=(
                "Could not extract text from PDF. The file may be scanned/image-based."
            ),
        )

    return pages
