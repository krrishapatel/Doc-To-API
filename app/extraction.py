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


def infer_schema(pages: list[dict]) -> InferSchemaResponse:
    client = OpenAI(api_key=settings.openai_api_key)

    combined_text = "\n\n".join(
        f"[Page {p['page']}]\n{p['text']}"
        for p in pages[: settings.infer_page_limit]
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

    result = json.loads(response.choices[0].message.content)

    schema = DocumentSchema(
        name=result.get("document_type", "document"),
        description=result.get("schema", {}).get("description", ""),
        fields=[
            {
                "name": f["name"],
                "type": f["type"],
                "description": f.get("description", ""),
                "required": f.get("required", True),
            }
            for f in result.get("schema", {}).get("fields", [])
        ],
    )

    return InferSchemaResponse(
        suggested_schema=schema,
        sample_extraction=result.get("sample_extraction", {}),
        document_type=result.get("document_type", "unknown"),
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

    result = json.loads(response.choices[0].message.content)

    return ExtractionResult(
        data=result.get("data", {}),
        confidence=result.get("confidence", 0.0),
        source_pages=result.get("source_pages", []),
        template_name=schema.name,
    )
