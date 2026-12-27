# Product Cataloger (PIEC)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B) ![Gemini](https://img.shields.io/badge/AI-Gemini%203.5%20Flash%20Lite-4285F4)

A production-ready Streamlit application for **Primo Innovative Electronics Concepts (PIEC)** that transforms raw multi-angle product photos into clean studio imagery, extracts structured metadata using Gemini Vision, supports manual group and spec overrides, uploads assets to Cloudinary, and exports 16-column PIEC-compliant catalog files.

---

## Features

* **Text-Aware Multi-Angle Grouping (`cataloger/core/product_grouping.py`)**
  * Clusters front, back, side, and detail photos into SKU buckets using dHash, RGB histograms, filename tokens, Gemini batch text signatures, and Tesseract OCR fallback.
  * Extracts text discriminators (capacities like `mAh`/`Wh`, wattages like `W`, and model codes) to prevent merging distinct products from the same brand.
  * Automatically orders photos front-first (`image1` as the hero view) using heuristic analysis and Gemini Vision.
* **OCR & Label Assistance (`cataloger/core/ocr_assist.py`)**
  * Provides `extract_label_ocr_gemini`, `extract_label_text_with_gemini`, `extract_label_ocr_tesseract`, `run_label_ocr`, and `merge_ocr_into_row` to safely merge label text into catalog rows without overwriting existing values.
* **Manual Group Correction & Overrides (`cataloger/ui/group_correction_ui.py`, `cataloger/core/group_overrides.py`)**
  * One-click **Split group**, **Split all multi-photo groups**, and **Reset group splits & notes**.
  * Supports photo reassignments, clean `grp_XX_` re-indexing, and `resolve_spec_note()` fallback across split keys and filenames so operator hints survive group splits.
* **Studio Image Cleanup & Cloudinary Upload (`cataloger/core/piec_template.py`, `cataloger/workers/cloudinary_worker.py`, `cataloger/core/fast_cloudinary.py`)**
  * Uses `rembg` background removal with centered studio canvas padding.
  * Gracefully falls back to Pillow studio cleanup with explicit diagnostic messages if `rembg` fails.
  * Includes `UploadCache` and a **Force fresh Cloudinary upload** toggle.
* **Resilient Gemini Extraction & Learning Memory**
  * Defaults to `gemini-3.5-flash-lite` (with migration guards away from `gemini-2.5*`).
  * Retries transient errors (`503`, `UNAVAILABLE`, `429`, timeouts) with exponential backoff and jitter, falling back across candidate models (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.0-flash`).
  * Persists user corrections and preferred formatting in `data/piec_learning_memory.json`.
* **PIEC 16-Column Export**
  * Normalizes and exports CSV, Excel (`.xlsx`), and JSON matching the 16-column PIEC schema: `id`, `name`, `category`, `price`, `quantity`, `tag`, `sales_percent`, `description`, `specs`, `colors`, `variants`, `image1`, `image2`, `image3`, `image4`, `image5`.

---

## Project Structure

```text
product_cataloger/
├── app.py                              # Streamlit entrypoint, state, mailboxes, and wiring
├── cataloger/
│   ├── ui_state.py
│   ├── core/
│   │   ├── fast_cloudinary.py          # UploadCache and fast upload helpers
│   │   ├── gemini_extractor.py         # Model normalization and extraction helpers
│   │   ├── group_overrides.py          # Split rules, reassignments, resolve_spec_note
│   │   ├── image_pipeline.py           # Legacy/fallback upload grouping
│   │   ├── ocr_assist.py               # Gemini + Tesseract OCR and row merging
│   │   ├── piec_template.py            # PIEC schema, rembg studio prep, row builder, exports
│   │   └── product_grouping.py         # Visual + text-discriminator clustering & ordering
│   ├── ui/
│   │   ├── batch_controls_ui.py
│   │   ├── export_ui.py
│   │   ├── group_correction_ui.py      # One-click split, reset, operator spec notes
│   │   ├── qc_ui.py
│   │   ├── robust_features_ui.py
│   │   ├── sidebar_ui.py
│   │   └── staging_ui.py
│   └── workers/
│       ├── cloudinary_worker.py        # Group asset upload + error diagnostics sink
│       └── worker_runtime.py           # Worker config normalization
├── data/
│   └── piec_learning_memory.json       # Local JSON learning memory (auto-created)
└── tests/
    └── test_cataloger_pipeline.py      # Pipeline, grouping, override, OCR, export tests
```

---

## Configuration

Set the following environment variables (or add them to `.streamlit/secrets.toml`):

| Variable | Required | Description |
| :--- | :---: | :--- |
| `GEMINI_API_KEY` | Yes | API key for `google.genai` Vision extraction and grouping |
| `GEMINI_MODEL` | No | Model override (defaults to `gemini-3.5-flash-lite`) |
| `GEMINI_FALLBACK_MODELS` | No | Comma-separated fallback model list |
| `TESSERACT_CMD` | No | Full path to `tesseract.exe` on Windows for local OCR fallback |
| Cloudinary credentials | Optional | Required if uploading studio images to Cloudinary |

---

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd product_cataloger
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```powershell
# Optional on Windows: clear stale bytecode after module updates
Get-ChildItem -Path .\cataloger -Recurse -Filter "*.pyc" | Remove-Item -Force

# Start Streamlit
python -m streamlit run .\app.py
```

---

## Running Tests

Verify grouping, overrides, OCR exports, `rembg` fallbacks, and PIEC schema compliance:

```powershell
pytest -v
```

---

## Maintainer Notes

* Keep `worker_config` keys (such as `group_spec_notes`, `fallback_models`, and retry settings) aligned between `app.py`, `cataloger/workers/worker_runtime.py`, and `cataloger/core/piec_template.py`.
* Synthetic solid-color PNGs in unit tests do not exercise real OCR; pair unit checks with mocked Gemini/Tesseract responses when testing faded-label edge cases.
* Avoid committing `.streamlit/secrets.toml`, `.env`, or local generated `data/` memory files to Git.