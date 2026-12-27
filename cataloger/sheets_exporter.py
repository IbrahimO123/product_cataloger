from collections import Counter
import io
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from openpyxl import Workbook

from cataloger.config import SHEET_HEADERS

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]

DEFAULT_CLIENT_SECRETS_FILE = "credentials.json"
DEFAULT_TOKEN_FILE = ".secrets/google_oauth_token.json"


def find_duplicate_skus(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Return a mapping of SKU -> count for any SKU appearing more than once."""
    counts: Counter[str] = Counter()
    for row in rows:
        sku = str(row.get("sku") or "").strip()
        if sku:
            counts[sku] += 1
    return {sku: count for sku, count in counts.items() if count > 1}


def build_excel_bytes(catalog_rows: list[dict[str, Any]]) -> bytes:
    """Build an in-memory .xlsx workbook containing headers and catalog rows."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Catalog"

    headers = list(dict.fromkeys(["sku", *SHEET_HEADERS]))
    ws.append(headers)

    for row in catalog_rows:
        ws.append([row.get(col, "") for col in headers])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _resolve_oauth_paths(
    client_secrets_file: str | None = None,
    token_file: str | None = None,
) -> tuple[Path, Path]:
    secrets_raw = (
        client_secrets_file
        or os.getenv("GOOGLE_OAUTH_CLIENT_SECRETS_FILE")
        or os.getenv("GOOGLE_CLIENT_SECRETS_FILE")
        or DEFAULT_CLIENT_SECRETS_FILE
    )
    token_raw = (
        token_file
        or os.getenv("GOOGLE_OAUTH_TOKEN_FILE")
        or DEFAULT_TOKEN_FILE
    )
    return Path(secrets_raw), Path(token_raw)


def _is_headless_auth_enabled(headless: bool | None = None) -> bool:
    if headless is not None:
        return headless
    return os.getenv("GOOGLE_OAUTH_HEADLESS", "").strip().lower() in {"1", "true", "yes"}


def _authorize_flow(flow: InstalledAppFlow, headless: bool) -> Credentials:
    if not headless:
        try:
            return flow.run_local_server(port=0, prompt="consent")
        except Exception:
            pass

    flow.redirect_uri = "http://localhost:8080/"
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    print("\nOpen this URL in a browser to authorize Google Sheets/Drive access:\n")
    print(auth_url)
    print("\nAfter approving, paste either the full redirected URL or the 'code' value:")
    raw_input_val = input("> ").strip()

    code = raw_input_val
    if "://" in raw_input_val:
        parsed = urlparse(raw_input_val)
        codes = parse_qs(parsed.query).get("code")
        if codes:
            code = codes[0]
    elif "code=" in raw_input_val:
        code = parse_qs(raw_input_val).get("code", [raw_input_val])[0]

    flow.fetch_token(code=code)
    return flow.credentials


def load_oauth_credentials(
    client_secrets_file: str | None = None,
    token_file: str | None = None,
    scopes: list[str] | None = None,
    headless: bool | None = None,
) -> Credentials:
    """Load, refresh, or authorize OAuth user credentials for Drive/Sheets."""
    active_scopes = scopes or SCOPES
    secrets_path, token_path = _resolve_oauth_paths(client_secrets_file, token_file)

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes=active_scopes)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    elif not creds or not creds.valid:
        if not secrets_path.exists():
            raise FileNotFoundError(
                f"OAuth client secrets file not found at '{secrets_path}'. "
                "Download a Desktop App OAuth client JSON from Google Cloud Console "
                "and set GOOGLE_OAUTH_CLIENT_SECRETS_FILE (or place it at credentials.json)."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), scopes=active_scopes)
        creds = _authorize_flow(flow, headless=_is_headless_auth_enabled(headless))

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _build_sheets_and_drive_clients(
    client_secrets_file: str | None = None,
    token_file: str | None = None,
    headless: bool | None = None,
):
    creds = load_oauth_credentials(
        client_secrets_file=client_secrets_file,
        token_file=token_file,
        scopes=SCOPES,
        headless=headless,
    )
    sheets = build("sheets", "v4", credentials=creds, cache_discovery=False)
    drive = build("drive", "v3", credentials=creds, cache_discovery=False)
    return sheets, drive


def create_new_google_sheet(
    catalog_rows: list[dict[str, Any]],
    sheet_title: str,
    service_account_file: str | None = None,
    share_with_email: str | None = None,
    shared_drive_folder_id: str | None = None,
    fail_on_duplicate_sku: bool = False,
    client_secrets_file: str | None = None,
    token_file: str | None = None,
    headless: bool | None = None,
) -> str:
    """Create and populate a Google Sheet in the authenticated user's Google Drive."""
    _ = service_account_file

    if fail_on_duplicate_sku:
        dupes = find_duplicate_skus(catalog_rows)
        if dupes:
            raise ValueError(f"Duplicate SKUs found: {dupes}")

    sheets, drive = _build_sheets_and_drive_clients(
        client_secrets_file=client_secrets_file,
        token_file=token_file,
        headless=headless,
    )

    created = (
        sheets.spreadsheets()
        .create(body={"properties": {"title": sheet_title}})
        .execute()
    )
    spreadsheet_id = created["spreadsheetId"]
    spreadsheet_url = created.get(
        "spreadsheetUrl",
        f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/edit",
    )

    if shared_drive_folder_id:
        file_meta = (
            drive.files()
            .get(fileId=spreadsheet_id, fields="parents", supportsAllDrives=True)
            .execute()
        )
        prev_parents = ",".join(file_meta.get("parents", []))
        drive.files().update(
            fileId=spreadsheet_id,
            addParents=shared_drive_folder_id,
            removeParents=prev_parents,
            supportsAllDrives=True,
            fields="id, parents",
        ).execute()

    headers = list(dict.fromkeys(["sku", *SHEET_HEADERS]))
    values = [headers] + [[row.get(col, "") for col in headers] for row in catalog_rows]
    sheets.spreadsheets().values().update(
        spreadsheetId=spreadsheet_id,
        range="A1",
        valueInputOption="USER_ENTERED",
        body={"values": values},
    ).execute()

    if share_with_email:
        drive.permissions().create(
            fileId=spreadsheet_id,
            supportsAllDrives=True,
            sendNotificationEmail=False,
            body={
                "type": "user",
                "role": "writer",
                "emailAddress": share_with_email,
            },
        ).execute()

    return spreadsheet_url
