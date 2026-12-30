import logging
import tempfile
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from app.billing import (
    InvalidApiKey,
    count_model_call,
    create_checkout_session,
    daily_cap_reached,
    get_usage,
    increment_usage,
    template_limit,
    upgrade_tier,
)
from app.config import settings
from app.extraction import (
    IMAGE_SUFFIXES,
    ModelOutputError,
    UnreadableDocument,
    extract_text_from_image,
    extract_text_from_pdf,
    extract_with_schema,
    infer_schema,
    ocr_available,
)
from app.models import DocumentSchema, ExtractionResult, InferSchemaResponse, Template
from app.templates import (
    delete_template,
    get_template,
    get_template_by_name,
    list_templates,
    save_template,
)

app = FastAPI(
    title="doctoapi",
    description=(
        "Upload any document, get a typed REST API. "
        "Turns PDFs into structured JSON in seconds."
    ),
    version="0.1.0",
)

STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger(__name__)


# ── Landing Page ─────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
def landing_page():
    """Serve the landing page."""
    html = (STATIC_DIR / "index.html").read_text()
    return HTMLResponse(content=html)


@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    """A clickable front end for the infer -> template -> extract flow.

    Plain HTML and fetch() against the same public endpoints, so it adds no
    behavior the API does not already have.
    """
    return HTMLResponse(content=(STATIC_DIR / "demo.html").read_text())


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Schema Inference ─────────────────────────────────────────────────────────


@app.post("/infer", response_model=InferSchemaResponse)
async def infer_document_schema(file: UploadFile, api_key: str = "demo"):
    """Upload a document and get an AI-inferred schema + sample extraction.

    Metered like /extract, because it makes the same paid model call.
    """
    _validate_upload(file)
    _require_quota(api_key)

    pages = await _read_document(file, max_pages=settings.infer_page_limit)
    return await _call_model(api_key, infer_schema, pages)


# ── Extraction ───────────────────────────────────────────────────────────────


@app.post("/extract", response_model=ExtractionResult)
async def extract_document(
    file: UploadFile,
    template_id: str | None = None,
    template_name: str | None = None,
    api_key: str = "demo",
):
    """Extract structured data from a document using a saved template."""
    _validate_upload(file)
    _require_quota(api_key)

    template = None
    if template_id:
        template = get_template(template_id)
    elif template_name:
        template = get_template_by_name(template_name)

    if not template:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide a valid template_id or template_name. "
                "Use POST /infer first to generate a schema, "
                "then POST /templates to save it."
            ),
        )

    pages = await _read_document(file)
    return await _call_model(
        api_key, extract_with_schema, pages, template.document_schema
    )


# ── Templates ────────────────────────────────────────────────────────────────


@app.post("/templates", response_model=Template)
def create_template(schema: DocumentSchema, api_key: str = "demo"):
    """Save a schema as a reusable template."""
    existing = get_template_by_name(schema.name)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Template with name '{schema.name}' already exists.",
        )

    # The pricing page caps the free tier at a few templates, so the cap has to
    # exist somewhere. Templates are stored in one shared directory rather than
    # per key, so this counts every template on the instance; that is wrong for
    # multiple tenants and right for the single-tenant deploy this currently is.
    usage = _usage_or_400(api_key)
    limit = template_limit(usage["tier"])
    if limit is not None and len(list_templates()) >= limit:
        raise HTTPException(
            status_code=402,
            detail=(
                f"The {usage['tier']} tier allows {limit} templates. "
                f"Delete one or upgrade via POST /billing/checkout."
            ),
        )
    return save_template(schema)


@app.get("/templates", response_model=list[Template])
def get_templates():
    """List all saved templates."""
    return list_templates()


@app.get("/templates/{template_id}", response_model=Template)
def get_template_by_id(template_id: str):
    """Get a specific template by ID."""
    template = get_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    return template


@app.delete("/templates/{template_id}")
def remove_template(template_id: str):
    """Delete a template."""
    if not delete_template(template_id):
        raise HTTPException(status_code=404, detail="Template not found.")
    return {"deleted": True}


# ── Helpers ──────────────────────────────────────────────────────────────────


SUPPORTED_SUFFIXES = (".pdf",) + IMAGE_SUFFIXES


def _validate_upload(file: UploadFile):
    name = (file.filename or "").lower()
    if not name.endswith(SUPPORTED_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF or an image (PNG, JPEG, TIFF, BMP or WebP).",
        )


def _usage_or_400(api_key: str) -> dict:
    """Usage for a key, turning a malformed key into a 400 rather than a 500."""
    try:
        return get_usage(api_key)
    except InvalidApiKey as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


def _require_quota(api_key: str) -> None:
    """Reject before doing any paid work. Called at the top of the paid routes.

    402 rather than 429: the allowance is a billing limit, not a rate limit, and
    the fix is to upgrade rather than to wait and retry.
    """
    if daily_cap_reached():
        raise HTTPException(
            status_code=503,
            detail="The demo has hit its daily usage cap. Try again tomorrow.",
        )
    usage = _usage_or_400(api_key)
    if usage["extractions"] + _in_flight[api_key] >= usage["limit"]:
        raise HTTPException(
            status_code=402,
            detail=(
                f"Quota exceeded: {usage['extractions']} of {usage['limit']} "
                f"extractions used on the {usage['tier']} tier. "
                f"Upgrade via POST /billing/checkout."
            ),
        )


# Model calls running right now, per key. They are not in the usage file until they
# succeed, so the quota check has to add them or concurrent requests could overshoot.
_in_flight: Counter[str] = Counter()


async def _call_model(api_key: str, call, *args):
    """Run one paid model call without holding up other requests, and meter it.

    The call takes seconds and blocks, so it runs in a worker thread. The metering
    stays on the event loop, where nothing can interleave with it, so counts stay
    exact. The quota is checked again because time has passed reading the document.
    """
    _require_quota(api_key)
    count_model_call()
    _in_flight[api_key] += 1
    try:
        result = await run_in_threadpool(call, *args)
    except ModelOutputError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    finally:
        _in_flight[api_key] -= 1
        if not _in_flight[api_key]:
            del _in_flight[api_key]
    # After the call succeeds, not before. A failed extraction produced nothing
    # the caller can use, so charging for it would be wrong.
    increment_usage(api_key)
    return result


_READ_CHUNK = 1024 * 1024


async def _read_document(file: UploadFile, max_pages: int | None = None) -> list[dict]:
    """Stream the upload to one temp file, enforcing the size limit as it goes.

    This used to read the whole upload into a bytes object, check its length, and
    then copy it again into a temp file. That held two full copies of the
    document and only rejected an oversized file after paying for all of it.

    Note what the limit still cannot do: by the time this runs, Starlette has
    already spooled the request body, so the transfer itself has happened. The
    declared Content-Length is checked first to catch the obvious case early, but
    capping what a client can actually send needs a limit at the proxy.
    """
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    _reject_oversized_declared_length(file, max_bytes)

    tmp_path = None
    try:
        suffix = Path(file.filename or "").suffix.lower() or ".pdf"
        is_image = suffix in IMAGE_SUFFIXES
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            total = 0
            while True:
                chunk = await file.read(_READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.max_file_size_mb}MB limit.",
                    )
                tmp.write(chunk)
        if is_image:
            pages = await run_in_threadpool(extract_text_from_image, tmp_path)
        else:
            pages = await run_in_threadpool(
                extract_text_from_pdf, tmp_path, max_pages=max_pages
            )
    except UnreadableDocument as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    if not pages:
        if ocr_available():
            detail = "Could not find any text in the document, even with OCR."
        else:
            detail = (
                "Could not extract text. The file may be scanned or an image, and "
                "OCR is not available on this server (install Tesseract)."
            )
        raise HTTPException(status_code=422, detail=detail)

    return pages


def _reject_oversized_declared_length(file: UploadFile, max_bytes: int) -> None:
    """Reject on the part header's declared size, when there is one.

    Advisory only: the header is client-supplied and often absent, so the
    streaming check above is what actually enforces the limit.
    """
    declared = file.headers.get("content-length") if file.headers else None
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_file_size_mb}MB limit.",
        )


# ── Billing ──────────────────────────────────────────────────────────────────


@app.get("/usage")
def get_current_usage(api_key: str = "demo"):
    """Check extraction usage for an API key.

    Unauthenticated, so this reports on whatever key is asked about. It used to
    interpolate `api_key` straight into a filename, which let a caller read any
    .json file on the host; `get_usage` now validates the key instead.
    """
    return _usage_or_400(api_key)


@app.post("/billing/checkout")
def create_stripe_checkout(tier: str, api_key: str = "demo"):
    """Create a Stripe checkout session for upgrading."""
    price_ids = {
        "pro": settings.stripe_pro_price_id,
        "business": settings.stripe_business_price_id,
    }

    price_id = price_ids.get(tier)
    if not price_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid tier. Choose 'pro' or 'business'.",
        )

    # Validate the key here, so a bad one fails before a Stripe session exists
    # rather than after the customer has paid into a session nobody can apply.
    _usage_or_400(api_key)

    url = create_checkout_session(
        price_id=price_id,
        success_url="http://localhost:8000/?upgraded=true",
        cancel_url="http://localhost:8000/#pricing",
        metadata={"api_key": api_key, "tier": tier},
    )

    if not url:
        raise HTTPException(
            status_code=503,
            detail="Stripe not configured. Set DOCTOAPI_STRIPE_SECRET_KEY.",
        )

    return {"checkout_url": url}


@app.post("/billing/webhook")
async def stripe_webhook(request: Request):
    """Handle Stripe webhook events (subscription created/cancelled).

    This actually applies the upgrade now. It used to verify the signature and
    then `pass`, so a customer could complete checkout, be charged, and stay on
    the free tier. The key to upgrade travels in the session metadata, which
    `create_stripe_checkout` sets.
    """
    import stripe

    payload = await request.body()
    sig = request.headers.get("stripe-signature", "")

    if not settings.stripe_webhook_secret:
        raise HTTPException(status_code=503, detail="Webhook secret not configured.")

    try:
        event = stripe.Webhook.construct_event(
            payload, sig, settings.stripe_webhook_secret
        )
    except (ValueError, stripe.error.SignatureVerificationError) as err:
        raise HTTPException(status_code=400, detail="Invalid signature.") from err

    if event["type"] == "checkout.session.completed":
        metadata = (
            (event["data"]["object"].get("metadata") or {}) if event.get("data") else {}
        )
        api_key = metadata.get("api_key")
        tier = metadata.get("tier")
        if not api_key or tier not in ("pro", "business"):
            # Returning 200 on purpose. Stripe retries a non-2xx, and retrying
            # will not add metadata that was never there. Logged loudly instead so
            # the payment can be reconciled by hand.
            logger.error(
                "checkout.session.completed with unusable metadata "
                "(api_key=%r tier=%r); tier NOT upgraded, reconcile manually",
                api_key,
                tier,
            )
            return {"received": True, "upgraded": False}
        try:
            upgrade_tier(api_key, tier)
        except InvalidApiKey:
            logger.error(
                "checkout.session.completed carried an invalid api_key %r; "
                "tier NOT upgraded, reconcile manually",
                api_key,
            )
            return {"received": True, "upgraded": False}
        return {"received": True, "upgraded": True, "tier": tier}

    return {"received": True}
