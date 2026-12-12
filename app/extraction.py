import json

from openai import OpenAI
from pypdf import PdfReader

from app.config import settings
from app.models import DocumentSchema, ExtractionResult, InferSchemaResponse


def extract_text_from_pdf(file_path: str) -> list[dict]:
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    return pages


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
        f"[Page {p['page']}]\n{p['text']}" for p in pages[: settings.infer_page_limit]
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

    combined_text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)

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
