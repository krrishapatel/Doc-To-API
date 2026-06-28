import json
from pathlib import Path

import stripe

from app.config import settings

stripe.api_key = settings.stripe_secret_key

USAGE_DIR = Path("./data/usage")


def _ensure_dir():
    USAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_usage(api_key: str) -> dict:
    _ensure_dir()
    path = USAGE_DIR / f"{api_key}.json"
    if not path.exists():
        return {"extractions": 0, "tier": "free", "limit": 50}
    return json.loads(path.read_text())


def increment_usage(api_key: str) -> dict:
    usage = get_usage(api_key)
    usage["extractions"] += 1
    path = USAGE_DIR / f"{api_key}.json"
    path.write_text(json.dumps(usage))
    return usage


def check_quota(api_key: str) -> bool:
    usage = get_usage(api_key)
    return usage["extractions"] < usage["limit"]


def upgrade_tier(api_key: str, tier: str):
    usage = get_usage(api_key)
    limits = {"free": 50, "pro": 1000, "business": 10000}
    usage["tier"] = tier
    usage["limit"] = limits.get(tier, 50)
    path = USAGE_DIR / f"{api_key}.json"
    path.write_text(json.dumps(usage))


def create_checkout_session(
    price_id: str, success_url: str, cancel_url: str
) -> str | None:
    if not settings.stripe_secret_key:
        return None

    session = stripe.checkout.Session.create(
        mode="subscription",
        line_items=[{"price": price_id, "quantity": 1}],
        success_url=success_url,
        cancel_url=cancel_url,
    )
    return session.url
