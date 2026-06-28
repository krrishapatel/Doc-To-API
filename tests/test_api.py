from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import app
from app.models import DocumentSchema, InferSchemaResponse


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_infer_rejects_non_pdf(client):
    resp = await client.post(
        "/infer",
        files={"file": ("test.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
    assert "PDF" in resp.json()["detail"]


async def test_extract_requires_template(client):
    resp = await client.post(
        "/extract",
        files={"file": ("test.pdf", b"%PDF-fake", "application/pdf")},
    )
    assert resp.status_code == 400
    assert "template" in resp.json()["detail"].lower()


async def test_infer_success(client):
    mock_result = InferSchemaResponse(
        suggested_schema=DocumentSchema(
            name="invoice",
            description="Standard invoice",
            fields=[
                {
                    "name": "vendor",
                    "type": "string",
                    "description": "Vendor name",
                    "required": True,
                }
            ],
        ),
        sample_extraction={"vendor": "Acme Corp"},
        document_type="invoice",
    )

    with (
        patch(
            "app.api.extract_text_from_pdf",
            return_value=[{"page": 1, "text": "Invoice from Acme"}],
        ),
        patch("app.api.infer_schema", return_value=mock_result),
    ):
        resp = await client.post(
            "/infer",
            files={"file": ("invoice.pdf", b"%PDF-fake", "application/pdf")},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["document_type"] == "invoice"
    assert data["suggested_schema"]["name"] == "invoice"
    assert data["sample_extraction"]["vendor"] == "Acme Corp"


async def test_template_crud(client):
    schema = {
        "name": "test_template",
        "description": "A test",
        "fields": [
            {
                "name": "amount",
                "type": "number",
                "description": "Total amount",
                "required": True,
            }
        ],
    }

    # Create
    resp = await client.post("/templates", json=schema)
    assert resp.status_code == 200
    template = resp.json()
    assert template["name"] == "test_template"
    template_id = template["id"]

    # List
    resp = await client.get("/templates")
    assert resp.status_code == 200
    assert len(resp.json()) >= 1

    # Get
    resp = await client.get(f"/templates/{template_id}")
    assert resp.status_code == 200
    assert resp.json()["name"] == "test_template"

    # Delete
    resp = await client.delete(f"/templates/{template_id}")
    assert resp.status_code == 200

    # Verify deleted
    resp = await client.get(f"/templates/{template_id}")
    assert resp.status_code == 404


async def test_duplicate_template_rejected(client):
    schema = {
        "name": "duplicate_test",
        "description": "Test",
        "fields": [
            {
                "name": "x",
                "type": "string",
                "description": "x",
                "required": True,
            }
        ],
    }

    resp = await client.post("/templates", json=schema)
    assert resp.status_code == 200
    template_id = resp.json()["id"]

    # Try to create again
    resp = await client.post("/templates", json=schema)
    assert resp.status_code == 409

    # Cleanup
    await client.delete(f"/templates/{template_id}")
