from typing import Callable
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError
from .config import MODEL_ID
from .retries import retry_call
from .schemas import CatalogDraft, CrossCheckResult

OnRetry = Callable[[int, BaseException, float], None] | None


class ProductCluster(BaseModel):
    group_name: str
    indices: list[int]


class ClusteringResult(BaseModel):
    groups: list[ProductCluster]


def _image_parts(image_bytes_list: list[bytes], mime_type: str = "image/png") -> list[types.Part]:
    return [types.Part.from_bytes(data=b, mime_type=mime_type) for b in image_bytes_list[:5]]


def extract_catalog_draft(
    client: genai.Client,
    image_bytes_list: list[bytes],
    on_retry: OnRetry = None,
) -> CatalogDraft:
    prompt = (
        "You are cataloging e-commerce products from 1 to 5 photos of the SAME product. "
        "Extract accurate fields matching the schema. For `category`, prefer one of these exact labels "
        "when applicable: Smartphones, Feature Phones, Tablets, Laptops, Audio, Chargers & Cables, "
        "Power Banks, Cases & Protectors, Smartwatches, Storage & Memory, Cameras, Accessories. "
        "Only use another short category if none fit. Do not invent prices or discounts that are not shown "
        "(use 0 for unknown numeric fields). Keep specs, colors, and variants concise."
    )
    parts = _image_parts(image_bytes_list, mime_type="image/png")

    def _run() -> CatalogDraft:
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=[*parts, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CatalogDraft,
            ),
        )
        return CatalogDraft.model_validate_json(resp.text)

    return retry_call(
        _run,
        attempts=3,
        retryable_exceptions=(Exception, ValidationError),
        on_retry=on_retry,
    )


def cross_check_draft(
    client: genai.Client,
    image_bytes_list: list[bytes],
    draft: CatalogDraft,
    on_retry: OnRetry = None,
) -> CrossCheckResult:
    audit_prompt = f"""
    Strict QC check: confirm that ALL attached photos belong to the same product and match:
    - name: {draft.name}
    - category: {draft.category}
    - colors: {draft.colors}
    - variants: {draft.variants}
    - specs: {draft.specs}
    Flag is_match=false on any brand, model, or color discrepancy.
    """
    parts = _image_parts(image_bytes_list, mime_type="image/png")

    def _run() -> CrossCheckResult:
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=[*parts, audit_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CrossCheckResult,
            ),
        )
        return CrossCheckResult.model_validate_json(resp.text)

    return retry_call(
        _run,
        attempts=3,
        retryable_exceptions=(Exception, ValidationError),
        on_retry=on_retry,
    )


def group_images_with_gemini(
    client: genai.Client,
    thumbnails: list[bytes],
    filenames: list[str],
    max_per_group: int = 5,
    on_retry: OnRetry = None,
) -> list[list[int]]:
    """Return 0-based index clusters of images belonging to the same product & spec."""
    if len(thumbnails) <= 1:
        return [[0]] if thumbnails else []

    manifest = "\n".join(f"{i}: {name}" for i, name in enumerate(filenames))
    parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in thumbnails]
    prompt = (
        "Group these product photos so that images showing the SAME product, model, color/variant, "
        "or specification (e.g., front, back, side, ports, retail box) are in the same cluster. "
        "Do NOT merge different models, capacities, or colors. "
        f"Each cluster may contain at most {max_per_group} indices. "
        "Every index from 0 to "
        f"{len(thumbnails) - 1} must appear exactly once.\n\nFiles:\n{manifest}"
    )

    def _run() -> list[list[int]]:
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=[*parts, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClusteringResult,
            ),
        )
        parsed = ClusteringResult.model_validate_json(resp.text)
        seen: set[int] = set()
        clusters: list[list[int]] = []
        for cluster in parsed.groups:
            valid = [i for i in cluster.indices if 0 <= i < len(thumbnails) and i not in seen][:max_per_group]
            if valid:
                seen.update(valid)
                clusters.append(valid)
        leftovers = [i for i in range(len(thumbnails)) if i not in seen]
        for i in leftovers:
            clusters.append([i])
        return clusters

    return retry_call(
        _run,
        attempts=3,
        retryable_exceptions=(Exception, ValidationError),
        on_retry=on_retry,
    )
