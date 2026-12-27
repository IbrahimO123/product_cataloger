from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any


def _load_dotenv_if_present() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path, override=False)
    except Exception:
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def _load_secrets_toml_if_present() -> dict[str, Any]:
    secrets_path = Path(".streamlit/secrets.toml")
    if not secrets_path.exists():
        return {}
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"[WARN] Could not parse .streamlit/secrets.toml: {exc}")
        return {}


def _get_setting(key: str, secrets: dict[str, Any]) -> str:
    val = os.getenv(key, "")
    if not val and key in secrets:
        val = str(secrets.get(key) or "")
    return str(val or "").strip()


def check_packages() -> bool:
    required = [
        ("streamlit", "streamlit"),
        ("PIL", "Pillow"),
        ("pandas", "pandas"),
        ("google.genai", "google-genai"),
        ("cloudinary", "cloudinary"),
    ]
    optional = [
        ("rembg", "rembg (background removal)"),
        ("onnxruntime", "onnxruntime (rembg runtime)"),
        ("openpyxl", "openpyxl (.xlsx export)"),
        ("xlsxwriter", "xlsxwriter (.xlsx fallback)"),
    ]

    ok = True
    print("=== Required Packages ===")
    for mod, pkg in required:
        try:
            __import__(mod)
            print(f"  [OK]   {pkg}")
        except Exception as exc:
            ok = False
            print(f"  [FAIL] {pkg}: {exc}")

    print("\n=== Optional Packages ===")
    for mod, label in optional:
        try:
            __import__(mod)
            print(f"  [OK]   {label}")
        except Exception:
            print(f"  [WARN] {label} not installed")
    return ok


def check_gemini(secrets: dict[str, Any], live_ping: bool = True) -> bool:
    print("\n=== Gemini Vision Check ===")
    api_key = _get_setting("GEMINI_API_KEY", secrets)
    model_id = _get_setting("GEMINI_MODEL", secrets) or "gemini-3.5-flash-lite"
    if not api_key:
        print("  [FAIL] GEMINI_API_KEY not found in env, .env, or .streamlit/secrets.toml")
        return False
    print(f"  [OK]   GEMINI_API_KEY detected (length={len(api_key)})")
    print(f"  [INFO] Target model: {model_id}")

    if not live_ping:
        return True
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model_id,
            contents="Reply with OK only.",
        )
        text = (getattr(resp, "text", "") or "").strip()
        print(f"  [OK]   Live Gemini ping succeeded: {text!r}")
        return True
    except Exception as exc:
        print(f"  [FAIL] Live Gemini ping failed ({type(exc).__name__}): {exc}")
        return False


def check_cloudinary(secrets: dict[str, Any]) -> bool:
    print("\n=== Cloudinary Check ===")
    url = _get_setting("CLOUDINARY_URL", secrets)
    cloud = _get_setting("CLOUDINARY_CLOUD_NAME", secrets)
    key = _get_setting("CLOUDINARY_API_KEY", secrets)
    secret = _get_setting("CLOUDINARY_API_SECRET", secrets)

    if url:
        print("  [OK]   CLOUDINARY_URL detected")
        return True
    if cloud and key and secret:
        print(f"  [OK]   Cloudinary split credentials detected (cloud_name={cloud})")
        return True
    print("  [FAIL] Missing Cloudinary credentials (set CLOUDINARY_URL or CLOUD_NAME/API_KEY/API_SECRET)")
    return False


def check_rembg(secrets: dict[str, Any]) -> None:
    print("\n=== rembg Studio Snap Check ===")
    model_name = _get_setting("REMBG_MODEL", secrets) or "u2net"
    try:
        from rembg import new_session  # type: ignore

        session = new_session(model_name)
        print(f"  [OK]   rembg session ready ({type(session).__name__}, model={model_name})")
    except Exception as exc:
        print(f"  [WARN] rembg unavailable (app will fall back to Pillow studio cleanup): {exc}")


def check_memory_dir() -> None:
    print("\n=== Learning Memory Check ===")
    mem_path = Path("data/piec_learning_memory.json")
    try:
        mem_path.parent.mkdir(parents=True, exist_ok=True)
        probe = mem_path.parent / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        print(f"  [OK]   Writable memory directory: {mem_path.parent.resolve()}")
    except Exception as exc:
        print(f"  [FAIL] Cannot write to {mem_path.parent}: {exc}")


def main() -> int:
    _load_dotenv_if_present()
    secrets = _load_secrets_toml_if_present()
    live_ping = "--no-ping" not in sys.argv

    pkgs_ok = check_packages()
    gemini_ok = check_gemini(secrets, live_ping=live_ping)
    cld_ok = check_cloudinary(secrets)
    check_rembg(secrets)
    check_memory_dir()

    all_ok = pkgs_ok and gemini_ok and cld_ok
    print("\n=== Summary ===")
    print("READY" if all_ok else "NEEDS ATTENTION — fix the [FAIL] items above before running a batch.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
