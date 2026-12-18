# doctoapi

Upload a PDF or a scanned image, get its data back as structured JSON through a
REST API. The model
proposes a schema from a sample document, you save it as a template, and later
documents of the same kind are extracted against that template.

[![CI](https://github.com/krrishapatel/Doc-To-API/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/Doc-To-API/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Why

Getting data out of PDFs like invoices, contracts or forms usually means manual
entry, a hosted service like AWS Textract or Google Document AI with its own setup
and pricing, or regex parsers that break when the layout changes. This skips the
upfront template work: the schema is inferred, not hand-written.

```
Upload PDF → infer schema → save as template → extract JSON via API
```

## Quick start

```bash
git clone https://github.com/krrishapatel/Doc-To-API.git
cd Doc-To-API
pip install -e ".[dev]"

# Optional: OCR for scanned PDFs and photos of documents
brew install tesseract        # or: apt-get install tesseract-ocr
pip install -e ".[ocr]"

# Set your OpenAI key
export DOCTOAPI_OPENAI_API_KEY=sk-...

# Start the server
uvicorn app.api:app --reload
```

API docs at http://localhost:8000/docs

Or open http://localhost:8000/demo to do the whole flow in the browser: upload a
PDF, fix the inferred schema, save it as a template, and extract with it.

## Usage

### 1. Infer a schema from a document

```bash
curl -X POST http://localhost:8000/infer \
  -F "file=@invoice.pdf"
```

Returns the suggested schema and a sample extraction:

```json
{
  "document_type": "invoice",
  "suggested_schema": {
    "name": "invoice",
    "fields": [
      {"name": "vendor", "type": "string", "description": "Company name"},
      {"name": "total", "type": "number", "description": "Total amount due"},
      {"name": "line_items", "type": "array", "description": "Individual charges"}
    ]
  },
  "sample_extraction": {
    "vendor": "Acme Corp",
    "total": 1250.00,
    "line_items": [{"description": "Consulting", "amount": 1250.00}]
  }
}
```

### 2. Save the schema as a template

```bash
curl -X POST http://localhost:8000/templates \
  -H "Content-Type: application/json" \
  -d '{"name": "invoice", "description": "Standard invoice", "fields": [...]}'
```

### 3. Extract data from future documents

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@another_invoice.pdf" \
  -F "template_name=invoice"
```

Returns:

```json
{
  "data": {
    "vendor": "GlobalTech Inc",
    "total": 3400.00,
    "line_items": [
      {"description": "Development hours", "amount": 2800.00},
      {"description": "Infrastructure", "amount": 600.00}
    ]
  },
  "confidence": 0.95,
  "source_pages": [1, 2]
}
```

**`confidence` and `source_pages` are self-reported by the model, not measured.**
They are what the LLM answered when asked how confident it was and which pages it
used. Nothing checks either against the document. Do not treat `confidence` as a
calibrated probability or use it as an automated accept/reject threshold.

## API reference

| Method | Endpoint | Metered | Description |
|--------|----------|---------|-------------|
| GET | `/health` | no | Health check |
| POST | `/infer` | yes | Upload a PDF or image, get AI-inferred schema |
| POST | `/extract` | yes | Extract data using a saved template |
| POST | `/templates` | no | Save a schema as a reusable template |
| GET | `/templates` | no | List all templates |
| GET | `/templates/{id}` | no | Get a specific template |
| DELETE | `/templates/{id}` | no | Delete a template |
| GET | `/usage` | no | Extractions used and remaining for an api_key |
| POST | `/billing/checkout` | no | Start a Stripe subscription checkout |
| POST | `/billing/webhook` | no | Apply a completed checkout to an api_key |

## Metering, and what it is not

Both paid endpoints are metered. `/infer` counts too, because it makes the same
model call, and an unmetered `/infer` would be a free way around the limit. The
count goes up only after the call succeeds, so a failed extraction is not charged.
Tier limits live in `config.py` and nowhere else, so the pricing page has exactly
one number to disagree with.

| Tier | Extractions/mo | Templates |
|---|---|---|
| free | 50 | 3 |
| pro | 1,000 | unlimited |
| business | 10,000 | unlimited |

**The quota is a product limit, not a security boundary.** `api_key` is a query
parameter and nothing authenticates it, so anyone can pick a new key and start
over at zero. API key authentication is on the roadmap below and is what would
make the limit enforceable. What metering does buy today is that the code and the
pricing page agree, and that a runaway client stops instead of billing the
operator's OpenAI account indefinitely.

Templates are also stored in one shared directory rather than per key, so the
template limit counts every template on the instance. That is correct for the
single-tenant deploy this is and wrong for a multi-tenant one.

## Architecture

```
doctoapi/
├── app/
│   ├── api.py          # FastAPI endpoints
│   ├── billing.py      # Usage metering + Stripe checkout
│   ├── config.py       # Settings (env vars), including tier limits
│   ├── extraction.py   # PDF parsing + OCR fallback + LLM inference + extraction
│   ├── models.py       # Pydantic models
│   ├── templates.py    # Template CRUD (file-based storage)
│   └── static/         # Landing page
├── tests/
├── Dockerfile
└── pyproject.toml
```

Schema inference sends only the first `DOCTOAPI_INFER_PAGE_LIMIT` pages (default
5) to the model, since recognizing a document's shape does not need all of it and
the whole thing would be paid for on every call. Extraction sends every page,
because a field can be anywhere.

### Scanned documents

A scanned PDF is a stack of images, so it has no text layer to read. When a page
comes back empty, it is rendered with pypdfium2 at `DOCTOAPI_OCR_DPI` (default
200) and read with Tesseract. The fallback runs per page, so a typed invoice with a
scanned receipt attached only pays the OCR cost on the receipt. PNG, JPEG, TIFF,
BMP and WebP uploads go straight to OCR.

OCR pages are labeled `[Page N, OCR]` in the prompt, so the model treats a stray
character there as a recognition error rather than real content. One page that
fails OCR is logged and skipped rather than failing the whole document. Without
Tesseract installed (or with `DOCTOAPI_OCR_ENABLED=false`) scanned uploads get a
422 that says OCR is unavailable, and text PDFs work exactly as before.

## Deploy

`render.yaml` deploys the Docker image (Tesseract included) to Render's free plan:
New > Blueprint, pick this repo, and paste your OpenAI key when asked.
`DOCTOAPI_DAILY_MODEL_CALL_CAP` (50 in the blueprint) caps model calls per UTC day
across every api_key, which the per-key quota cannot do on a public URL. The free
plan's disk is temporary, so saved templates and usage reset when the service
restarts.

## Development

```bash
# Run tests
pytest -v

# Lint + format
ruff check .
ruff format .
```

## Roadmap

- [x] Image/scanned PDF support (OCR, via Tesseract)
- [ ] Webhook delivery (extract → POST to your URL)
- [ ] Batch processing (upload 100 invoices at once)
- [ ] Web UI for schema editing
- [x] Usage tracking and per-tier quotas
- [ ] **API key authentication.** Until this exists the quota above is bypassable
      by choosing a different key, so it limits accidents rather than abuse.
- [ ] Per-key template storage, so the template limit is per tenant
- [ ] Zapier/Make integration

## License

MIT
