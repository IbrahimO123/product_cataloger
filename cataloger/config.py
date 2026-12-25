import os
from dataclasses import dataclass
from dotenv import load_dotenv
import cloudinary
from google import genai
import os

MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash-lite")


load_dotenv()

SHEET_HEADERS = [
    "id",
    "name",
    "category",
    "price",
    "quantity",
    "tag",
    "sales_percent",
    "description",
    "specs",
    "colors",
    "variants",
    "image1",
    "image2",
    "image3",
    "image4",
    "image5",
]

@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    cloudinary_cloud_name: str
    cloudinary_api_key: str
    cloudinary_api_secret: str
    google_service_account_file: str
    share_with_email: str

def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        cloudinary_cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME", ""),
        cloudinary_api_key=os.getenv("CLOUDINARY_API_KEY", ""),
        cloudinary_api_secret=os.getenv("CLOUDINARY_API_SECRET", ""),
        google_service_account_file=os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json"),
        share_with_email=os.getenv("SHARE_WITH_EMAIL", "").strip(),
    )

def init_clients(settings: Settings) -> genai.Client:
    cloudinary.config(
        cloud_name=settings.cloudinary_cloud_name,
        api_key=settings.cloudinary_api_key,
        api_secret=settings.cloudinary_api_secret,
        secure=True,
    )
    return genai.Client(api_key=settings.gemini_api_key)
