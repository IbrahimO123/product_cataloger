from pydantic import BaseModel, Field

class CatalogDraft(BaseModel):
    name: str = Field(description="Official product name and model.")
    category: str = Field(description="Product category (e.g., Smartphones, Audio, Accessories).")
    price: float = Field(default=0.0, description="Numeric price if visible on box/tag, else 0.")
    quantity: int = Field(default=1, description="Visible unit count if clearly shown, else 1.")
    tag: str = Field(default="", description="Short badge/tag like NEW, FEATURED, HOT, or empty string.")
    sales_percent: float = Field(default=0.0, description="Discount percentage if shown, else 0.")
    description: str = Field(description="Concise e-commerce product description.")
    specs: str = Field(description="Key technical specs as a clean single-line summary.")
    colors: str = Field(description="Comma-separated visible color(s).")
    variants: str = Field(description="Comma-separated visible variants (storage, edition, pack size, or 'Standard').")

class CrossCheckResult(BaseModel):
    is_match: bool = Field(description="True ONLY if ALL photos match the extracted name, category, colors, and specs.")
    confidence_score: int = Field(description="0 to 100 match confidence.")
    reason: str = Field(description="Concise audit note explaining match or mismatch.")
