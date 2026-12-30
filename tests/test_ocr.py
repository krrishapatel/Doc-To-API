"""OCR fallback for scanned PDFs and image uploads.

The real-Tesseract tests build a "scan" by drawing text onto an image and saving it
as a PDF, which gives a page with no text layer, exactly like a scanner's output.
They skip when Tesseract is not installed, so the suite still passes without it.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app import extraction
from app.api import app
from app.config import settings
from app.extraction import (
    extract_text_from_image,
    extract_text_from_pdf,
    ocr_available,
)

needs_tesseract = pytest.mark.skipif(
    not ocr_available(), reason="Tesseract is not installed"
)


def _scan(lines: list[str]) -> Image.Image:
    image = Image.new("RGB", (1700, 600), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 56)
    except OSError:
        font = ImageFont.load_default(size=56)
    for i, line in enumerate(lines):
        draw.text((80, 80 + i * 110), line, fill="black", font=font)
    return image


def _scanned_pdf(tmp_path: Path, pages: list[list[str]]) -> Path:
    images = [_scan(lines) for lines in pages]
    path = tmp_path / "scan.pdf"
    images[0].save(path, save_all=True, append_images=images[1:], resolution=200)
    return path


@needs_tesseract
def test_scanned_pdf_is_read_with_ocr(tmp_path):
    pdf = _scanned_pdf(tmp_path, [["INVOICE NW-1042", "Total due 318.50"]])
    pages = extract_text_from_pdf(str(pdf))
    assert len(pages) == 1
    assert pages[0]["ocr"] is True
    assert "NW-1042" in pages[0]["text"]
    assert "318.50" in pages[0]["text"]


@needs_tesseract
def test_image_upload_is_read_with_ocr(tmp_path):
    path = tmp_path / "receipt.png"
    _scan(["RECEIPT 7731", "Paid in full"]).save(path)
    pages = extract_text_from_image(str(path))
    assert pages and pages[0]["ocr"] is True
    assert "7731" in pages[0]["text"]


@needs_tesseract
def test_infer_endpoint_accepts_a_scanned_pdf(tmp_path):
    pdf = _scanned_pdf(tmp_path, [["INVOICE NW-1042", "Total due 318.50"]])
    seen = {}

    def fake_infer(pages):
        seen["pages"] = pages
        raise extraction.ModelOutputError("stop here")  # no network in tests

    with patch("app.api.infer_schema", side_effect=fake_infer):
        with open(pdf, "rb") as f:
            resp = TestClient(app).post(
                "/infer", files={"file": ("scan.pdf", f, "application/pdf")}
            )
    assert resp.status_code == 502  # reached the model, so OCR text got through
    assert "NW-1042" in seen["pages"][0]["text"]


def test_text_layer_pages_skip_ocr(tmp_path):
    """OCR is slow and lossy, so a page with real text must never be OCR'd."""
    with (
        patch.object(extraction, "PdfReader") as reader,
        patch.object(extraction, "_ocr_image") as ocr,
    ):
        reader.return_value.pages = [
            type("P", (), {"extract_text": lambda self: "typed text"})()
        ]
        pages = extract_text_from_pdf("unused.pdf")
    ocr.assert_not_called()
    assert pages == [{"page": 1, "text": "typed text"}]


def test_mixed_document_ocrs_only_the_blank_page():
    typed = type("P", (), {"extract_text": lambda self: "page one text"})()
    scanned = type("P", (), {"extract_text": lambda self: ""})()
    with (
        patch.object(extraction, "PdfReader") as reader,
        patch.object(extraction, "ocr_available", return_value=True),
        patch.object(extraction, "_render_pdf_page", return_value="img") as render,
        patch.object(extraction, "_ocr_image", return_value="scanned words"),
    ):
        reader.return_value.pages = [typed, scanned]
        pages = extract_text_from_pdf("unused.pdf")
    render.assert_called_once_with("unused.pdf", 1)
    assert pages == [
        {"page": 1, "text": "page one text"},
        {"page": 2, "text": "scanned words", "ocr": True},
    ]


def test_one_failing_page_does_not_sink_the_document():
    # Keyed on the page rather than on call order, since pages are read in parallel.
    def ocr(image):
        if image == "page 0":
            raise RuntimeError("bad")
        return "ok"

    pages_in = [type("P", (), {"extract_text": lambda self: ""})() for _ in range(2)]
    with (
        patch.object(extraction, "PdfReader") as reader,
        patch.object(extraction, "ocr_available", return_value=True),
        patch.object(
            extraction, "_render_pdf_page", side_effect=lambda path, i: f"page {i}"
        ),
        patch.object(extraction, "_ocr_image", side_effect=ocr),
    ):
        reader.return_value.pages = pages_in
        pages = extract_text_from_pdf("unused.pdf")
    assert pages == [{"page": 2, "text": "ok", "ocr": True}]


def test_ocr_disabled_gives_a_clear_422(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ocr_enabled", False)
    path = tmp_path / "photo.png"
    _scan(["anything"]).save(path)
    with open(path, "rb") as f:
        resp = TestClient(app).post(
            "/infer", files={"file": ("photo.png", f, "image/png")}
        )
    assert resp.status_code == 422
    assert "OCR is not available" in resp.json()["detail"]


def test_unsupported_file_type_is_rejected():
    resp = TestClient(app).post(
        "/infer", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert resp.status_code == 400
    assert "PDF or an image" in resp.json()["detail"]


def test_ocr_pages_are_labeled_for_the_model():
    assert extraction._page_label({"page": 3, "ocr": True}) == "[Page 3, OCR]"
    assert extraction._page_label({"page": 3}) == "[Page 3]"


def test_simultaneous_scans_never_hold_more_pages_than_slots():
    held, most, lock = 0, 0, threading.Lock()

    def render(path, i):
        nonlocal held, most
        with lock:
            held += 1
            most = max(most, held)
        if i == 1:
            with lock:
                held -= 1
            raise RuntimeError("bad page")
        return i

    def ocr(image):
        nonlocal held
        time.sleep(0.005)
        with lock:
            held -= 1
        return f"text {image}"

    pages_in = [type("P", (), {"extract_text": lambda self: ""})() for _ in range(6)]
    with (
        patch.object(extraction, "PdfReader") as reader,
        patch.object(extraction, "ocr_available", return_value=True),
        patch.object(extraction, "_render_pdf_page", side_effect=render),
        patch.object(extraction, "_ocr_image", side_effect=ocr),
        ThreadPoolExecutor(10) as uploads,
    ):
        reader.return_value.pages = pages_in
        results = list(uploads.map(extract_text_from_pdf, ["scan.pdf"] * 10))
    assert all([p["page"] for p in r] == [1, 3, 4, 5, 6] for r in results)
    assert most <= extraction.OCR_WORKERS
