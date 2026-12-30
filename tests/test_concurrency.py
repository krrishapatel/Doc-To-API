"""Requests run side by side, and the metering stays exact while they do."""

import asyncio
import time
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app import billing, extraction, templates
from app.api import app
from app.config import settings
from app.models import DocumentSchema, ExtractionResult

PDF = {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}


def _slow_extract(pages, schema):
    time.sleep(0.2)
    return ExtractionResult(
        data={}, confidence=1.0, source_pages=[], template_name="invoice"
    )


async def _post_many(count: int) -> list[int]:
    templates.save_template(DocumentSchema(name="invoice", description="", fields=[]))
    with (
        patch("app.api.extract_text_from_pdf", return_value=[{"page": 1, "text": "x"}]),
        patch("app.api.extract_with_schema", side_effect=_slow_extract),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            params = {"template_name": "invoice", "api_key": "busy"}
            responses = await asyncio.gather(
                *(
                    client.post("/extract", params=params, files=PDF)
                    for _ in range(count)
                )
            )
    return sorted(r.status_code for r in responses)


async def test_slow_model_calls_overlap():
    start = time.perf_counter()
    assert await _post_many(8) == [200] * 8
    assert time.perf_counter() - start < 1.0  # one at a time would take 1.6
    assert billing.get_usage("busy")["extractions"] == 8


async def test_concurrent_requests_cannot_pass_the_quota(monkeypatch):
    monkeypatch.setattr(settings, "free_tier_extractions", 3)
    assert await _post_many(8) == [200] * 3 + [402] * 5
    assert billing.get_usage("busy")["extractions"] == 3


async def test_concurrent_requests_cannot_pass_the_daily_cap(monkeypatch):
    monkeypatch.setattr(settings, "daily_model_call_cap", 3)
    assert await _post_many(8) == [200] * 3 + [503] * 5
    assert billing.model_calls_today() == 3


@pytest.mark.parametrize("limit", range(1, 9))
def test_max_pages_matches_reading_everything(limit):
    texts = ["", "a", "", "", "b", "scan", "c", "", "scan", "d", "", "scan"]
    pages_in = [
        type("P", (), {"extract_text": lambda self, t=t: "" if t == "scan" else t})()
        for t in texts
    ]
    with (
        patch.object(extraction, "PdfReader") as reader,
        patch.object(extraction, "ocr_available", return_value=True),
        patch.object(extraction, "_render_pdf_page", side_effect=lambda p, i: texts[i]),
        patch.object(extraction, "_ocr_image", side_effect=lambda image: image),
    ):
        reader.return_value.pages = pages_in
        everything = extraction.extract_text_from_pdf("unused.pdf")
        some = extraction.extract_text_from_pdf("unused.pdf", max_pages=limit)
    assert [p["page"] for p in everything] == [2, 5, 6, 7, 9, 10, 12]
    assert some == everything[:limit]
