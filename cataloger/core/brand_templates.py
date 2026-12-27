from dataclasses import asdict, dataclass
import json
from pathlib import Path

TEMPLATES_PATH = Path(".secrets/brand_templates.json")


@dataclass
class BrandTemplate:
    name: str
    voice: str
    naming_rule: str
    categories: list[str]
    max_description_chars: int = 400


DEFAULT_TEMPLATES: dict[str, BrandTemplate] = {
    "Electronics & Phones": BrandTemplate(
        name="Electronics & Phones",
        voice="Crisp, trustworthy retail copy; highlight condition, warranty, battery/storage, and key ports.",
        naming_rule="{Brand} {Model} {Storage} ({Color})",
        categories=["Smartphones", "Laptops", "Chargers & Cables", "Audio", "Accessories"],
        max_description_chars=420,
    ),
    "Marketplace Minimal": BrandTemplate(
        name="Marketplace Minimal",
        voice="Short scannable bullet-style specs with zero hype.",
        naming_rule="{Product Name} - {Variant}",
        categories=["Uncategorized", "Home", "Gadgets", "Fashion"],
        max_description_chars=240,
    ),
}


def load_brand_templates(path: Path = TEMPLATES_PATH) -> dict[str, BrandTemplate]:
    templates = {k: BrandTemplate(**asdict(v)) for k, v in DEFAULT_TEMPLATES.items()}
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, payload in raw.items():
            templates[key] = BrandTemplate(
                name=payload.get("name", key),
                voice=payload.get("voice", ""),
                naming_rule=payload.get("naming_rule", "{Product Name}"),
                categories=list(payload.get("categories") or ["Uncategorized"]),
                max_description_chars=int(payload.get("max_description_chars", 400)),
            )
    return templates


def save_brand_template(template: BrandTemplate, path: Path = TEMPLATES_PATH) -> None:
    templates = load_brand_templates(path)
    templates[template.name] = template
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {k: asdict(v) for k, v in templates.items()}
    path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")


def build_template_prompt_instructions(template: BrandTemplate) -> str:
    cats = ", ".join(template.categories)
    return (
        f"Brand Voice: {template.voice}\n"
        f"Title Format: {template.naming_rule}\n"
        f"Allowed Categories: {cats}\n"
        f"Keep description <= {template.max_description_chars} characters."
    )
