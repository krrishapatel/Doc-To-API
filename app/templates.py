import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.models import DocumentSchema, Template

TEMPLATES_DIR = Path("./data/templates")


def _ensure_dir():
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)


def save_template(schema: DocumentSchema) -> Template:
    _ensure_dir()
    template = Template(
        id=str(uuid.uuid4()),
        name=schema.name,
        description=schema.description,
        document_schema=schema,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    path = TEMPLATES_DIR / f"{template.id}.json"
    path.write_text(template.model_dump_json(indent=2, by_alias=True))
    return template


def get_template(template_id: str) -> Template | None:
    _ensure_dir()
    path = TEMPLATES_DIR / f"{template_id}.json"
    if not path.exists():
        return None
    return Template.model_validate_json(path.read_text())


def get_template_by_name(name: str) -> Template | None:
    _ensure_dir()
    for path in TEMPLATES_DIR.glob("*.json"):
        data = json.loads(path.read_text())
        if data.get("name") == name:
            return Template.model_validate(data)
    return None


def list_templates() -> list[Template]:
    _ensure_dir()
    templates = []
    for path in TEMPLATES_DIR.glob("*.json"):
        templates.append(Template.model_validate_json(path.read_text()))
    return sorted(templates, key=lambda t: t.created_at, reverse=True)


def delete_template(template_id: str) -> bool:
    path = TEMPLATES_DIR / f"{template_id}.json"
    if path.exists():
        path.unlink()
        return True
    return False
