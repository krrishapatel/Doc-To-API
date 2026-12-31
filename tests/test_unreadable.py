"""Damaged and locked uploads get a 422 that says what is wrong, never a 500."""

import io
import random
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter

from app import extraction
from app.api import app
from app.billing import get_usage


def _pdf(lines):
    """A one page PDF with a text layer, built by hand so no file is needed."""
    text = b"BT /F1 12 Tf 72 720 Td 14 TL " + b" ".join(
        b"(%s) Tj T*" % line.encode() for line in lines
    )
    text += b" ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(text), text),
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start


INVOICE = _pdf(["Invoice 1042", "Total due: 310.00"])
ALGORITHMS = ["RC4-128", "AES-128", "AES-256"]


@pytest.fixture
def client():
    # Raises server errors as exceptions, so an unhandled one fails the test.
    return TestClient(app)


def _infer(client, name, body):
    return client.post("/infer", files={"file": (name, body, "application/pdf")})


def _encrypted(password, algorithm):
    writer = PdfWriter(clone_from=io.BytesIO(INVOICE))
    writer.encrypt(password, owner_password="owner", algorithm=algorithm)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    "body", [b"", b"just text", b"%PDF-1.7\n", INVOICE[: len(INVOICE) // 2]]
)
def test_a_damaged_pdf_is_a_422_and_is_not_charged(client, body):
    before = get_usage("demo")["extractions"]
    resp = _infer(client, "broken.pdf", body)
    assert resp.status_code == 422
    assert "damaged" in resp.json()["detail"]
    assert get_usage("demo")["extractions"] == before


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_locked_pdf_says_so(client, algorithm):
    resp = _infer(client, "locked.pdf", _encrypted("secret", algorithm))
    assert resp.status_code == 422
    assert "locked" in resp.json()["detail"]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_pdf_that_only_restricts_editing_still_reads(tmp_path, algorithm):
    path = tmp_path / "restricted.pdf"
    path.write_bytes(_encrypted("", algorithm))
    want = PdfReader(io.BytesIO(INVOICE)).pages[0].extract_text()
    assert extraction.extract_text_from_pdf(str(path))[0]["text"] == want


def test_random_damage_is_read_or_refused(tmp_path):
    rng = random.Random(0)
    path = tmp_path / "fuzz.pdf"
    refused = 0
    with patch.object(extraction, "ocr_available", return_value=False):
        for _ in range(150):
            body = bytearray(INVOICE)
            for _ in range(rng.choice([1, 5, 30, 200])):
                body[rng.randrange(len(body))] = rng.randrange(256)
            path.write_bytes(body)
            try:
                extraction.extract_text_from_pdf(str(path))
            except extraction.UnreadableDocument:
                refused += 1
    assert refused


def _with_a_bad_page(tmp_path):
    writer = PdfWriter()
    for _ in range(2):
        writer.append(io.BytesIO(INVOICE))
    path = tmp_path / "two.pdf"
    writer.write(path)
    real = extraction.PdfReader

    def reader(file):
        got = real(file)
        pages = list(got.pages)

        def fail():
            raise ValueError("bad page")

        pages[1].extract_text = fail
        return type("Reader", (), {"pages": pages})()

    return str(path), patch.object(extraction, "PdfReader", reader)


def test_a_damaged_page_is_never_left_out_silently(tmp_path):
    path, bad_page = _with_a_bad_page(tmp_path)
    with bad_page, patch.object(extraction, "ocr_available", return_value=False):
        with pytest.raises(extraction.UnreadableDocument):
            extraction.extract_text_from_pdf(path)


def test_a_damaged_page_is_read_with_ocr_when_possible(tmp_path):
    path, bad_page = _with_a_bad_page(tmp_path)
    with (
        bad_page,
        patch.object(extraction, "ocr_available", return_value=True),
        patch.object(extraction, "_render_pdf_page", return_value=None),
        patch.object(extraction, "_ocr_image", return_value="read by ocr"),
    ):
        pages = extraction.extract_text_from_pdf(path)
    assert [p["page"] for p in pages] == [1, 2]
    assert pages[1]["text"] == "read by ocr"


def test_a_damaged_image_is_a_422(client):
    pytest.importorskip("PIL")
    with patch.object(extraction, "ocr_available", return_value=True):
        resp = client.post(
            "/infer", files={"file": ("photo.png", b"not a png", "image/png")}
        )
    assert resp.status_code == 422
    assert "image" in resp.json()["detail"]
