"""Tests for metering, the api_key path check, and the Stripe upgrade path.

The pricing page advertises per-tier extraction and template limits. Before
these, none of it was enforced: `check_quota` and `increment_usage` existed but
nothing called them, so every tier was effectively unlimited and the usage number
reported by /usage never moved. The webhook verified its signature and then did
nothing, so a customer could pay and stay on the free tier.
"""

import json
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from app import billing
from app.api import app
from app.models import ExtractionResult

PDF = {"file": ("doc.pdf", b"%PDF-fake", "application/pdf")}


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def a_template():
    """A saved template, so /extract gets past its template lookup."""
    from app.models import DocumentSchema
    from app.templates import save_template

    return save_template(DocumentSchema(name="invoice", description="", fields=[]))


def _mock_extraction():
    return ExtractionResult(
        data={"vendor": "Acme"},
        confidence=0.9,
        source_pages=[1],
        template_name="invoice",
    )


def _set_usage(api_key: str, extractions: int, tier: str = "free"):
    billing.USAGE_DIR.mkdir(parents=True, exist_ok=True)
    (billing.USAGE_DIR / f"{api_key}.json").write_text(
        json.dumps({"extractions": extractions, "tier": tier})
    )


# ── The api_key path check ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_key",
    [
        "../templates/private",
        "../../etc/hosts",
        "..%2Fsecret",
        "sub/dir",
        "with space",
        "",
    ],
)
async def test_usage_refuses_an_api_key_that_is_not_a_plain_token(client, bad_key):
    """`api_key` used to be interpolated straight into a filename.

    `GET /usage?api_key=../templates/private` returned the contents of any .json
    file on the host, unauthenticated, including other users' saved templates.
    """
    resp = await client.get("/usage", params={"api_key": bad_key})
    assert resp.status_code == 400
    assert "api_key" in resp.json()["detail"]


async def test_a_traversing_key_cannot_read_a_file_outside_the_usage_dir(
    client, tmp_path
):
    """The regression test for the leak itself, not just the status code."""
    secret = billing.USAGE_DIR.parent / "secret.json"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text(json.dumps({"stripe_live_key": "sk_live_LEAKED"}))

    resp = await client.get("/usage", params={"api_key": "../secret"})

    assert resp.status_code == 400
    assert "LEAKED" not in resp.text


async def test_an_ordinary_key_still_works(client):
    resp = await client.get("/usage", params={"api_key": "demo"})
    assert resp.status_code == 200
    assert resp.json() == {"extractions": 0, "tier": "free", "limit": 50}


# ── The quota is enforced ────────────────────────────────────────────────────


async def test_over_quota_extract_is_refused_before_the_paid_call(client, a_template):
    """The key fact is that the model is never called, not just the status code.

    Serving an over-quota request costs the operator real money, so the check has
    to happen before the OpenAI call rather than around it.
    """
    _set_usage("maxed", extractions=50)

    with patch("app.api.extract_with_schema") as llm:
        resp = await client.post(
            "/extract",
            params={"template_name": "invoice", "api_key": "maxed"},
            files=PDF,
        )

    assert resp.status_code == 402
    assert "Quota exceeded" in resp.json()["detail"]
    llm.assert_not_called()


async def test_infer_is_metered_too(client):
    """/infer makes the same paid call, so an unmetered /infer is a free bypass."""
    _set_usage("maxed", extractions=50)

    with patch("app.api.infer_schema") as llm:
        resp = await client.post("/infer", params={"api_key": "maxed"}, files=PDF)

    assert resp.status_code == 402
    llm.assert_not_called()


async def test_a_successful_extraction_increments_usage(client, a_template):
    with (
        patch("app.api.extract_text_from_pdf", return_value=[{"page": 1, "text": "x"}]),
        patch("app.api.extract_with_schema", return_value=_mock_extraction()),
    ):
        for expected in (1, 2, 3):
            resp = await client.post(
                "/extract",
                params={"template_name": "invoice", "api_key": "counted"},
                files=PDF,
            )
            assert resp.status_code == 200
            assert billing.get_usage("counted")["extractions"] == expected


async def test_a_failed_extraction_is_not_charged(client, a_template):
    """A call that raised produced nothing usable, so it must not count."""
    with (
        patch("app.api.extract_text_from_pdf", return_value=[{"page": 1, "text": "x"}]),
        patch("app.api.extract_with_schema", side_effect=RuntimeError("model down")),
    ):
        with pytest.raises(RuntimeError):
            await client.post(
                "/extract",
                params={"template_name": "invoice", "api_key": "unlucky"},
                files=PDF,
            )

    assert billing.get_usage("unlucky")["extractions"] == 0


async def test_the_limit_follows_the_tier_and_is_not_read_from_the_file(client):
    """A stored `limit` would go stale as soon as the pricing changed."""
    _set_usage("paid", extractions=60, tier="pro")

    resp = await client.get("/usage", params={"api_key": "paid"})

    assert resp.json()["limit"] == 1000
    assert billing.check_quota("paid") is True


# ── The template limit ──────────────────────────────────────────────────────


async def test_free_tier_template_limit_is_enforced(client):
    """The page advertises 3 templates on the free tier. It was unlimited."""
    for i in range(3):
        resp = await client.post(
            "/templates", json={"name": f"t{i}", "description": "", "fields": []}
        )
        assert resp.status_code == 200

    resp = await client.post(
        "/templates", json={"name": "one_too_many", "description": "", "fields": []}
    )
    assert resp.status_code == 402
    assert "free tier allows 3 templates" in resp.json()["detail"]


async def test_a_paid_tier_has_no_template_limit(client):
    _set_usage("bigco", extractions=0, tier="business")

    for i in range(5):
        resp = await client.post(
            "/templates",
            params={"api_key": "bigco"},
            json={"name": f"b{i}", "description": "", "fields": []},
        )
        assert resp.status_code == 200


# ── The Stripe upgrade actually applies ─────────────────────────────────────


def _completed_event(metadata):
    return {
        "type": "checkout.session.completed",
        "data": {"object": {"metadata": metadata}},
    }


async def test_webhook_upgrades_the_paying_key(client, monkeypatch):
    """A completed checkout used to verify its signature and then do nothing."""
    monkeypatch.setattr(
        "app.config.settings.stripe_webhook_secret", "whsec_test", raising=False
    )
    event = _completed_event({"api_key": "buyer", "tier": "pro"})

    with patch("stripe.Webhook.construct_event", return_value=event):
        resp = await client.post("/billing/webhook", content=b"{}")

    assert resp.status_code == 200
    assert resp.json()["upgraded"] is True
    usage = billing.get_usage("buyer")
    assert usage["tier"] == "pro"
    assert usage["limit"] == 1000


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"tier": "pro"},
        {"api_key": "buyer"},
        {"api_key": "buyer", "tier": "free"},
        {"api_key": "../escape", "tier": "pro"},
    ],
)
async def test_webhook_returns_200_but_does_not_upgrade_on_bad_metadata(
    client, monkeypatch, metadata
):
    """200 on purpose: Stripe retries a non-2xx, and a retry cannot add metadata
    that was never sent. The payment is logged for manual reconciliation."""
    monkeypatch.setattr(
        "app.config.settings.stripe_webhook_secret", "whsec_test", raising=False
    )

    event = _completed_event(metadata)
    with patch("stripe.Webhook.construct_event", return_value=event):
        resp = await client.post("/billing/webhook", content=b"{}")

    assert resp.status_code == 200
    assert resp.json()["upgraded"] is False
    assert billing.get_usage("buyer")["tier"] == "free"


# ── Upload size ─────────────────────────────────────────────────────────────


async def test_oversized_upload_is_rejected(client, a_template, monkeypatch):
    monkeypatch.setattr("app.config.settings.max_file_size_mb", 1, raising=False)
    big = b"%PDF-" + b"0" * (2 * 1024 * 1024)

    resp = await client.post(
        "/extract",
        params={"template_name": "invoice", "api_key": "demo"},
        files={"file": ("big.pdf", big, "application/pdf")},
    )

    assert resp.status_code == 413


def test_daily_cap_blocks_model_calls_across_keys(monkeypatch):
    """A new api_key resets the per-key quota, but not the server-wide cap."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from app import billing
    from app.api import app
    from app.config import settings

    monkeypatch.setattr(settings, "daily_model_call_cap", 2)
    billing.count_model_call()
    billing.count_model_call()
    assert billing.daily_cap_reached()

    with patch("app.api.infer_schema") as infer:
        resp = TestClient(app).post(
            "/infer?api_key=brand-new-key",
            files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
        )
    assert resp.status_code == 503
    infer.assert_not_called()


def test_daily_cap_off_by_default():
    from app import billing

    billing.count_model_call()
    assert billing.model_calls_today() == 0
    assert not billing.daily_cap_reached()
