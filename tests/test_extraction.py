"""What happens when the model answers with something other than the shape asked for.

Smaller models (llama3.2 through Ollama, for one) do this often enough that each
case used to be a 500: bare strings in "fields", a missing "data" wrapper, a
confidence of "high", keys with stray spaces.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.extraction import ModelOutputError, extract_with_schema, infer_schema
from app.models import DocumentSchema

PAGES = [{"page": 1, "text": "Invoice NW-1"}]


def _fake_client(content: str):
    message = SimpleNamespace(content=content)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    create = lambda **_: response  # noqa: E731
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def _infer(payload) -> object:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    with patch("app.extraction.OpenAI", return_value=_fake_client(content)):
        return infer_schema(PAGES)


def _extract(payload) -> object:
    schema = DocumentSchema(
        name="invoice",
        description="",
        fields=[{"name": "qty", "type": "number", "description": ""}],
    )
    with patch("app.extraction.OpenAI", return_value=_fake_client(json.dumps(payload))):
        return extract_with_schema(PAGES, schema)


def test_bare_string_fields_become_string_fields():
    result = _infer(
        {"document_type": "invoice", "schema": {"fields": ["invoice_number", "total"]}}
    )
    assert [f.name for f in result.suggested_schema.fields] == [
        "invoice_number",
        "total",
    ]
    assert {f.type for f in result.suggested_schema.fields} == {"string"}


def test_unusable_and_duplicate_fields_are_dropped_and_bad_types_fixed():
    result = _infer(
        {
            "schema": {
                "fields": [
                    {"name": "total", "type": "currency", "description": None},
                    {"type": "string"},
                    {"name": "  "},
                    42,
                    {"name": "total", "type": "number"},
                ]
            }
        }
    )
    fields = result.suggested_schema.fields
    assert [(f.name, f.type, f.description) for f in fields] == [
        ("total", "string", "")
    ]
    assert result.document_type == "document"


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": {"fields": []}},
        {"schema": "invoice"},
        {"document_type": "invoice"},
        "not json at all",
        "[1, 2]",
    ],
)
def test_nothing_usable_raises_model_output_error(payload):
    with pytest.raises(ModelOutputError):
        _infer(payload)


def test_extract_without_data_wrapper_and_with_odd_types():
    result = _extract({" qty": 24, "confidence": "high", "source_pages": [1, "2", "x"]})
    assert result.data == {"qty": 24}
    assert result.confidence == 0.0
    assert result.source_pages == [1, 2]


def test_extract_clamps_confidence_and_strips_nested_keys():
    result = _extract(
        {"data": {"items": [{" qty": 1}]}, "confidence": 3, "source_pages": [1]}
    )
    assert result.data == {"items": [{"qty": 1}]}
    assert result.confidence == 1.0


async def test_infer_endpoint_returns_502_not_500():
    from httpx import ASGITransport, AsyncClient

    from app.api import app

    with (
        patch("app.api.extract_text_from_pdf", return_value=PAGES),
        patch(
            "app.extraction.OpenAI",
            return_value=_fake_client(json.dumps({"schema": {"fields": []}})),
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            resp = await c.post(
                "/infer", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")}
            )
    assert resp.status_code == 502
    assert "usable fields" in resp.json()["detail"]
