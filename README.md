# doctoapi

Upload any document, get a typed REST API. Turns PDFs into structured JSON in seconds.

[![CI](https://github.com/krrishapatel/doctoapi/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/doctoapi/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## The Problem

You have PDFs (invoices, contracts, resumes, medical forms). You need the data inside them as structured JSON. Current options:

- **Manual entry** — slow, expensive, error-prone
- **AWS Textract / Google Document AI** — complex setup, enterprise pricing
- **Custom regex/parsing** — breaks when document format changes

## The Solution

```
Upload PDF → AI infers the schema → Extract structured data → Get JSON via API
```

One API call. No templates to configure upfront. No regex. Works on any document type.

## Quick Start

```bash
git clone https://github.com/krrishapatel/doctoapi.git
cd doctoapi
pip install -e ".[dev]"

# Set your OpenAI key
export DOCTOAPI_OPENAI_API_KEY=sk-...

# Start the server
uvicorn app.api:app --reload
```

API docs at http://localhost:8000/docs

## Usage

### 1. Infer a schema from a document

```bash
curl -X POST http://localhost:8000/infer \
  -F "file=@invoice.pdf"
```

Returns the AI-suggested schema + sample extraction:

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

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/infer` | Upload PDF, get AI-inferred schema |
| POST | `/extract` | Extract data using a saved template |
| POST | `/templates` | Save a schema as a reusable template |
| GET | `/templates` | List all templates |
| GET | `/templates/{id}` | Get a specific template |
| DELETE | `/templates/{id}` | Delete a template |

## Architecture

```
doctoapi/
├── app/
│   ├── api.py          # FastAPI endpoints
│   ├── config.py       # Settings (env vars)
│   ├── extraction.py   # PDF parsing + LLM schema inference + extraction
│   ├── models.py       # Pydantic models
│   └── templates.py    # Template CRUD (file-based storage)
├── tests/
├── Dockerfile
└── pyproject.toml
```

## Development

```bash
# Run tests
pytest -v

# Lint + format
ruff check .
ruff format .
```

## Roadmap

- [ ] Image/scanned PDF support (OCR)
- [ ] Webhook delivery (extract → POST to your URL)
- [ ] Batch processing (upload 100 invoices at once)
- [ ] Web UI for schema editing
- [ ] API key authentication + usage tracking
- [ ] Zapier/Make integration

## License

MIT
