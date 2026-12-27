from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field


class StorefrontProvider(str, Enum):
    SHOPIFY = "shopify"
    WOOCOMMERCE = "woocommerce"
    CUSTOM = "custom"


class ConflictPolicy(str, Enum):
    SKIP = "skip"
    OVERWRITE = "overwrite"
    MERGE = "merge"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TenantContext(BaseModel):
    tenant_id: UUID
    user_id: UUID
    role: Literal["owner", "admin", "editor", "viewer"] = "editor"


class CatalogRowPayload(BaseModel):
    id: str = Field(..., min_length=1)
    sku: str = ""
    name: str = Field(..., min_length=1)
    category: str = "Uncategorized"
    description: str = ""
    cost_price: float = Field(0.0, ge=0.0)
    price: float = Field(0.0, ge=0.0)
    quantity: int = Field(0, ge=0)
    images: list[str] = Field(default_factory=list, max_length=5)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateBatchRequest(BaseModel):
    batch_folder: str = Field("catalog", min_length=1, max_length=120)
    brand_template: str = "default"
    currency_code: str = Field("NGN", min_length=3, max_length=3)
    upload_keys: list[str] = Field(..., min_length=1)
    idempotency_key: str | None = Field(default=None, max_length=128)


class BatchJobResponse(BaseModel):
    job_id: UUID
    tenant_id: UUID
    status: JobStatus
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total_items: int = 0
    processed_items: int = 0
    rows: list[CatalogRowPayload] = Field(default_factory=list)
    error: str | None = None


class OcrRequest(BaseModel):
    image_ref: str = Field(..., description="Presigned object key or HTTPS URL")
    engine: Literal["gemini_vision", "tesseract"] = "gemini_vision"
    target_row_id: str | None = None


class OcrResponse(BaseModel):
    extracted: dict[str, Any]
    merged_row: CatalogRowPayload | None = None


class StorefrontSyncRequest(BaseModel):
    provider: StorefrontProvider
    base_url: str = Field(..., min_length=1)
    dry_run: bool = True
    conflict_policy: ConflictPolicy = ConflictPolicy.SKIP
    rows: list[CatalogRowPayload] = Field(..., min_length=1)


class SyncOutcomeItem(BaseModel):
    sku: str
    action: Literal["create", "update", "skip", "error"]
    status: Literal["ok", "skipped", "error"]
    detail: str = ""


class StorefrontSyncResponse(BaseModel):
    sync_id: UUID
    tenant_id: UUID
    provider: StorefrontProvider
    dry_run: bool
    outcomes: list[SyncOutcomeItem]


class SyncAuditEntry(BaseModel):
    timestamp: datetime
    tenant_id: UUID
    provider: StorefrontProvider
    sku: str
    action: str
    status: str
    detail: str = ""


router = APIRouter(prefix="/v1", tags=["cataloger"])


def _require_tenant(x_tenant_id: UUID | None) -> UUID:
    if x_tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-Tenant-Id header",
        )
    return x_tenant_id


@router.post("/batches", response_model=BatchJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_batch(
    payload: CreateBatchRequest,
    x_tenant_id: UUID | None = Header(default=None),
) -> BatchJobResponse:
    tenant_id = _require_tenant(x_tenant_id)
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=f"Queue batch for {tenant_id}")


@router.get("/batches/{job_id}", response_model=BatchJobResponse)
async def get_batch(
    job_id: UUID,
    x_tenant_id: UUID | None = Header(default=None),
) -> BatchJobResponse:
    tenant_id = _require_tenant(x_tenant_id)
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=f"Fetch job {job_id} for {tenant_id}")


@router.post("/ocr/extract", response_model=OcrResponse)
async def extract_ocr(
    payload: OcrRequest,
    x_tenant_id: UUID | None = Header(default=None),
) -> OcrResponse:
    _require_tenant(x_tenant_id)
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="OCR worker endpoint not wired")


@router.post("/storefront/sync", response_model=StorefrontSyncResponse)
async def sync_storefront(
    payload: StorefrontSyncRequest,
    x_tenant_id: UUID | None = Header(default=None),
) -> StorefrontSyncResponse:
    tenant_id = _require_tenant(x_tenant_id)
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=f"Sync worker for {tenant_id}")


@router.get("/storefront/audit", response_model=list[SyncAuditEntry])
async def list_sync_audit(
    limit: int = 50,
    x_tenant_id: UUID | None = Header(default=None),
) -> list[SyncAuditEntry]:
    _require_tenant(x_tenant_id)
    return []
