from cataloger.schemas import CatalogDraft


def build_extraction_prompt(brand_instructions: str = "") -> str:
    """Build the product-extraction prompt with optional brand voice rules."""
    base = (
        "Extract structured e-commerce catalog data from the product images. "
        "Return JSON matching CatalogDraft with fields: name, category, "
        "description, specs, colors, variants."
    )
    cleaned = (brand_instructions or "").strip()
    if not cleaned:
        return base
    return f"{base}\n\nBrand & taxonomy instructions:\n{cleaned}"


def build_audit_prompt(draft: CatalogDraft) -> str:
    """Build the cross-check prompt comparing extracted fields against images."""
    return (
        "Verify whether this draft matches the product photos. "
        "Return JSON with is_match (bool), confidence_score (0-100), and reason.\n"
        f"Draft: {draft.model_dump_json()}"
    )


def build_grouping_prompt(filenames: list[str]) -> str:
    """Build the prompt for clustering images belonging to the same product."""
    indexed = ", ".join(f"{i}:{name}" for i, name in enumerate(filenames))
    return (
        "Group image indices that depict the same physical product (up to 5 per group). "
        "Return JSON as {\"groups\": [[0, 1], [2]]}.\n"
        f"Files: {indexed}"
    )
