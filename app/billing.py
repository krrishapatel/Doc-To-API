"""Usage metering and Stripe checkout.

Two things to be clear about, because the pricing page implies more than this
delivers:

1. The quota is a product limit, not a security boundary. `api_key` arrives from
   the client and nothing authenticates it, so anyone can mint a fresh key and
   start over at zero. Real enforcement needs the API key auth that is still on
   the roadmap. What the quota does buy is that the code and the pricing page
   now agree, and that a runaway client stops instead of billing the operator's
   OpenAI account forever.
2. Paid tiers are not granted automatically. The Stripe webhook still has to
   call `upgrade_tier`, and until it does, a successful checkout leaves the
   caller on the free tier.

Tier numbers come from `settings` rather than being written here, so the pricing
page has exactly one place to disagree with instead of three.
"""

import datetime
import json
import os
import re
import tempfile
from pathlib import Path

import stripe

from app.config import settings

stripe.api_key = settings.stripe_secret_key

USAGE_DIR = Path("./data/usage")

DEFAULT_TIER = "free"


class InvalidApiKey(ValueError):
    """Raised for an api_key that is not a plain token.

    Its own type so the API layer can turn it into a 400 without catching
    unrelated ValueErrors from json parsing.
    """


# An allowlist, not a denylist. The key used to be interpolated straight into a
# filename, so `?api_key=../templates/private` handed back any .json file on the
# host. Stripping ".." would be the denylist version of this fix, and the next
# spelling that means the same thing gets through it.
_SAFE_KEY = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")


def extraction_limit(tier: str) -> int:
    """Monthly extraction allowance for a tier. Unknown tier gets the free one."""
    return {
        "free": settings.free_tier_extractions,
        "pro": settings.pro_tier_extractions,
        "business": settings.business_tier_extractions,
    }.get(tier, settings.free_tier_extractions)


def template_limit(tier: str) -> int | None:
    """How many templates a tier may keep. None means no limit."""
    return {
        "free": settings.free_tier_templates,
        "pro": None,
        "business": None,
    }.get(tier, settings.free_tier_templates)


def _ensure_dir():
    USAGE_DIR.mkdir(parents=True, exist_ok=True)


def _usage_path(api_key: str) -> Path:
    if not _SAFE_KEY.match(api_key):
        raise InvalidApiKey(
            "api_key must be 1-64 characters of letters, digits, '-' or '_'."
        )
    return USAGE_DIR / f"{api_key}.json"


def _write_usage(path: Path, usage: dict) -> None:
    """Write the usage file atomically.

    Two requests incrementing at once can still lose one count, since this is a
    read-modify-write with no lock. Replacing the file in one step at least means
    a reader never sees a half-written file, which a plain write_text does allow.
    """
    _ensure_dir()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(usage, handle)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def get_usage(api_key: str) -> dict:
    """Current usage for a key, with `limit` derived from the tier.

    `limit` is recomputed on read rather than trusted from the file. A stored
    limit goes stale the moment the pricing changes, and the stale number is the
    one that would then be enforced.
    """
    _ensure_dir()
    path = _usage_path(api_key)
    if not path.exists():
        return {
            "extractions": 0,
            "tier": DEFAULT_TIER,
            "limit": extraction_limit(DEFAULT_TIER),
        }

    stored = json.loads(path.read_text())
    tier = stored.get("tier", DEFAULT_TIER)
    return {
        "extractions": stored.get("extractions", 0),
        "tier": tier,
        "limit": extraction_limit(tier),
    }


def increment_usage(api_key: str) -> dict:
    usage = get_usage(api_key)
    usage["extractions"] += 1
    _write_usage(_usage_path(api_key), usage)
    return usage


def check_quota(api_key: str) -> bool:
    """True when the key has extractions left. Call this BEFORE the paid work."""
    usage = get_usage(api_key)
    return usage["extractions"] < usage["limit"]


def upgrade_tier(api_key: str, tier: str):
    usage = get_usage(api_key)
    usage["tier"] = tier
    usage["limit"] = extraction_limit(tier)
    _write_usage(_usage_path(api_key), usage)


def create_checkout_session(
    price_id: str,
    success_url: str,
    cancel_url: str,
    metadata: dict | None = None,
) -> str | None:
    """Start a Stripe subscription checkout.

    `metadata` is how the webhook learns which key to upgrade. Without it the
    completed session names a Stripe customer and nothing this app knows about,
    which is why the upgrade used to be a TODO.
    """
    if not settings.stripe_secret_key:
        return None

    session = stripe.checkout.Session.create(
        mode="subscription",
        line_items=[{"price": price_id, "quantity": 1}],
        success_url=success_url,
        cancel_url=cancel_url,
        metadata=metadata or {},
    )
    return session.url


def _global_path(day: str) -> Path:
    # A "." can never appear in an api_key (see _SAFE_KEY), so this file cannot
    # collide with any caller's usage file.
    return USAGE_DIR / f"global.{day}.json"


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def model_calls_today() -> int:
    path = _global_path(_today())
    if not path.exists():
        return 0
    return json.loads(path.read_text()).get("calls", 0)


def daily_cap_reached() -> bool:
    cap = settings.daily_model_call_cap
    return cap > 0 and model_calls_today() >= cap


def count_model_call() -> None:
    """Count one model call against the server-wide daily cap.

    Counted when the call is made, not when it succeeds: a failed call still
    costs money, and the cap exists to bound cost.
    """
    if settings.daily_model_call_cap <= 0:
        return
    day = _today()
    _write_usage(_global_path(day), {"day": day, "calls": model_calls_today() + 1})
