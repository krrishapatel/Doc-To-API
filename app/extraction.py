import json
import logging
import os
import shutil
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError

from app.config import settings
from app.models import DocumentSchema, ExtractionResult, InferSchemaResponse

logger = logging.getLogger(__name__)

# Tesseract runs as a separate process, so pages can be read side by side. One pool
# for the whole server, so simultaneous uploads share these slots.
OCR_WORKERS = max(1, min(settings.ocr_workers, os.cpu_count() or 1))
_ocr_pool = ThreadPoolExecutor(OCR_WORKERS)

# Taken before a page is rendered and given back once it has been read, so the
# server never holds more rendered pages than it is reading, however many uploads.
_ocr_slots = threading.Semaphore(OCR_WORKERS)

# PDFium is not thread safe, and requests run in separate threads.
_pdfium_lock = threading.Lock()

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


class UnreadableDocument(ValueError):
    """The upload is damaged, locked, or not the kind of file its name says."""


def _unreadable_pdf(err: Exception) -> UnreadableDocument:
    # DependencyError is AES encryption, which pypdf only reads with an extra package.
    if isinstance(err, (FileNotDecryptedError, DependencyError)):
        return UnreadableDocument(
            "This PDF is locked. Save a copy without a password and upload that."
        )
    return UnreadableDocument("This PDF is damaged or is not really a PDF.")


def ocr_available() -> bool:
    """OCR needs the Tesseract binary plus the two Python packages that drive it.

    All three are optional: without them the service still handles PDFs that have
    a text layer, and a scanned upload gets the same 422 it always did.
    """
    if not settings.ocr_enabled or shutil.which("tesseract") is None:
        return False
    try:
        import pypdfium2  # noqa: F401
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def _ocr_image(image) -> str:
    import pytesseract

    return pytesseract.image_to_string(image, lang=settings.ocr_language)


def _render_pdf_page(file_path: str, index: int):
    """Rasterize one PDF page for OCR. Scale 1.0 is 72 DPI, so scale = dpi / 72."""
    import pypdfium2 as pdfium

    with _pdfium_lock:
        pdf = pdfium.PdfDocument(file_path)
        try:
            return pdf[index].render(scale=settings.ocr_dpi / 72).to_pil()
        finally:
            pdf.close()


def _ocr_page(image, number: int) -> dict | None:
    try:
        text = _ocr_image(image)
    except Exception:  # a bad page should not sink the rest of the document
        logger.exception("OCR failed on page %d", number)
        return None
    finally:
        _ocr_slots.release()
    return {"page": number, "text": text, "ocr": True} if text.strip() else None


def extract_text_from_pdf(file_path: str, max_pages: int | None = None) -> list[dict]:
    """Text per page, falling back to OCR for pages with no text layer.

    A scanned PDF is a stack of images, so pypdf finds nothing on those pages. Mixed
    documents are common too (a typed invoice with a scanned receipt stapled on),
    so the fallback runs per page rather than for the whole file. Pages read by OCR
    are marked, because their text can contain recognition errors that a text layer
    would not.

    `max_pages` stops once that many pages with text have been found, for callers
    that only use the start of the document. The result is the same as reading
    everything and keeping the first `max_pages`.

    Raises UnreadableDocument for a PDF that is damaged or locked.
    """
    # Damaged files make pypdf raise nearly anything (ValueError, KeyError,
    # NotImplementedError), so its calls are guarded as a group.
    try:
        reader = PdfReader(file_path)
        pdf_pages = list(reader.pages)
    except Exception as err:
        raise _unreadable_pdf(err) from err
    can_ocr = None  # checked lazily, only if some page actually needs it
    pages = []
    # Pages in order, each either text already read or a running OCR job. The queue
    # is kept short so a long scan never holds many rendered pages in memory.
    waiting = deque()

    def settle(keep: int) -> None:
        while len(waiting) > keep:
            item = waiting.popleft()
            page = item if isinstance(item, dict) else item.result()
            if page:
                pages.append(page)

    for i, page in enumerate(pdf_pages):
        # Everything waiting might turn out blank, so only settled pages count,
        # unless enough are waiting that it is worth finding out.
        if max_pages and len(pages) + len(waiting) >= max_pages:
            settle(0)
            if len(pages) >= max_pages:
                break
        damaged = None
        try:
            text = page.extract_text() or ""
        except Exception as err:
            damaged, text = err, ""
        if text.strip():
            waiting.append({"page": i + 1, "text": text})
        else:
            if can_ocr is None:
                can_ocr = ocr_available()
            if not can_ocr:
                if damaged:  # leaving the page out silently would lose data
                    raise _unreadable_pdf(damaged) from damaged
                continue
            _ocr_slots.acquire()
            try:
                job = _ocr_pool.submit(_ocr_page, _render_pdf_page(file_path, i), i + 1)
            except Exception:
                _ocr_slots.release()
                logger.exception("OCR failed on page %d", i + 1)
                continue
            waiting.append(job)
        settle(OCR_WORKERS)
    settle(0)
    return pages


def extract_text_from_image(file_path: str) -> list[dict]:
    """A photo or scan uploaded directly is one page, read entirely by OCR."""
    if not ocr_available():
        return []
    from PIL import Image

    try:
        image = Image.open(file_path)
        image.load()
    except Exception as err:
        raise UnreadableDocument(
            "This image is damaged or is not really an image."
        ) from err
    with image:
        text = _ocr_pool.submit(_ocr_image, image).result()
    return [{"page": 1, "text": text, "ocr": True}] if text.strip() else []


def _page_label(page: dict) -> str:
    # Tell the model which pages came from OCR, so it treats odd characters there
    # as likely recognition errors rather than as the document's real content.
    suffix = ", OCR" if page.get("ocr") else ""
    return f"[Page {page['page']}{suffix}]"


class ModelOutputError(Exception):
    """The model answered, but not with anything this service can use."""


FIELD_TYPES = {"string", "number", "boolean", "array", "object"}


def _parse_model_json(content: str | None) -> dict:
    # json_object mode asks for JSON, but smaller models (llama3.2 via Ollama, for
    # one) still sometimes return something else, and a raw JSONDecodeError would
    # surface as a 500.
    try:
        result = json.loads(content or "")
    except json.JSONDecodeError as err:
        raise ModelOutputError(
            "The model did not return valid JSON. Try again."
        ) from err
    if not isinstance(result, dict):
        raise ModelOutputError("The model returned JSON, but not an object. Try again.")
    return result


def _clean_fields(raw) -> list[dict]:
    """Turn whatever the model sent as "fields" into valid SchemaField dicts.

    Models are asked for [{name, type, description, required}], but they also send
    bare strings ("invoice_number"), entries with no name, unknown types, or null
    descriptions. A bare string becomes a string field; anything without a usable
    name is dropped; duplicate names keep the first.
    """
    if not isinstance(raw, list):
        return []
    fields, seen = [], set()
    for f in raw:
        if isinstance(f, str):
            f = {"name": f}
        if not isinstance(f, dict):
            continue
        name = f.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in seen:
            continue
        name = name.strip()
        seen.add(name)
        ftype = f.get("type")
        fields.append(
            {
                "name": name,
                "type": ftype if ftype in FIELD_TYPES else "string",
                "description": str(f.get("description") or ""),
                "required": f.get("required") is not False,
            }
        )
    return fields


def _strip_keys(value):
    """Trim whitespace off every key, so a model's " qty" comes back as "qty"."""
    if isinstance(value, dict):
        return {
            (k.strip() if isinstance(k, str) else k): _strip_keys(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_strip_keys(v) for v in value]
    return value


def infer_schema(pages: list[dict]) -> InferSchemaResponse:
    client = OpenAI(api_key=settings.openai_api_key)

    combined_text = "\n\n".join(
        f"{_page_label(p)}\n{p['text']}" for p in pages[: settings.infer_page_limit]
    )

    response = client.chat.completions.create(
        model=settings.openai_model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You analyze documents and infer their structure. "
                    "Given document text, return a JSON object with:\n"
                    '- "document_type": a short label (e.g. "invoice", '
                    '"resume", "lease_agreement")\n'
                    '- "schema": an object with "name", "description", '
                    'and "fields" (array of {name, type, description, '
                    "required})\n"
                    '- "sample_extraction": the actual data extracted '
                    "from this document matching the schema\n\n"
                    "Types can be: string, number, boolean, array, object.\n"
                    "Be precise with field names (snake_case). "
                    "Extract every meaningful field."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Analyze this document and infer its schema:\n\n{combined_text}"
                ),
            },
        ],
    )

    result = _parse_model_json(response.choices[0].message.content)

    raw_schema = result.get("schema")
    if not isinstance(raw_schema, dict):
        raw_schema = {}
    fields = _clean_fields(raw_schema.get("fields"))
    if not fields:
        raise ModelOutputError("The model did not return any usable fields. Try again.")

    document_type = result.get("document_type")
    if not isinstance(document_type, str) or not document_type.strip():
        document_type = "document"

    sample = result.get("sample_extraction")

    schema = DocumentSchema(
        name=document_type,
        description=str(raw_schema.get("description") or ""),
        fields=fields,
    )

    return InferSchemaResponse(
        suggested_schema=schema,
        sample_extraction=_strip_keys(sample) if isinstance(sample, dict) else {},
        document_type=document_type,
    )


def extract_with_schema(pages: list[dict], schema: DocumentSchema) -> ExtractionResult:
    client = OpenAI(api_key=settings.openai_api_key)

    combined_text = "\n\n".join(f"{_page_label(p)}\n{p['text']}" for p in pages)

    fields_desc = "\n".join(
        f"- {f.name} ({f.type}): {f.description}" for f in schema.fields
    )

    response = client.chat.completions.create(
        model=settings.openai_model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract structured data from documents. "
                    "Given document text and a schema, return a JSON "
                    "object with:\n"
                    '- "data": the extracted fields matching the schema\n'
                    '- "confidence": a float 0-1 indicating extraction '
                    "confidence\n"
                    '- "source_pages": array of page numbers where '
                    "data was found\n\n"
                    "If a field cannot be found, set it to null. "
                    "Be precise and extract exactly what's in the document."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Extract data using this schema:\n\n"
                    f"Schema: {schema.name}\n"
                    f"Fields:\n{fields_desc}\n\n"
                    f"Document:\n{combined_text}"
                ),
            },
        ],
    )

    result = _parse_model_json(response.choices[0].message.content)

    data = result.get("data")
    if not isinstance(data, dict):
        # Some models skip the "data" wrapper and put the fields at the top level.
        data = {
            k: v
            for k, v in result.items()
            if k not in ("data", "confidence", "source_pages")
        }

    try:
        confidence = min(max(float(result.get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.0  # e.g. "high": self-reported anyway, so not worth failing over

    pages_raw = result.get("source_pages")
    source_pages = []
    for p in pages_raw if isinstance(pages_raw, list) else []:
        try:
            source_pages.append(int(p))
        except (TypeError, ValueError):
            continue

    return ExtractionResult(
        data=_strip_keys(data),
        confidence=confidence,
        source_pages=source_pages,
        template_name=schema.name,
    )
