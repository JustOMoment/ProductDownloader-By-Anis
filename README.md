<p align="center">
  <img src="assets/logo.png" alt="ProductDownloader By Anis logo" width="180" />
</p>

<h1 align="center">ProductDownloader By Anis</h1>

<p align="center">
  <strong>Automated CLI tool for scraping product images, extracting & reconciling technical specifications, resizing media, and exporting Excel sheets for Romanian e-commerce workflows.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white" alt="Windows" />
  <img src="https://img.shields.io/badge/Playwright-Chromium-2EAD33?logo=playwright&logoColor=white" alt="Playwright Chromium" />
  <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CPU" />
  <img src="https://img.shields.io/badge/OpenCLIP-ViT--B--32-EE4C2C" alt="OpenCLIP ViT-B-32" />
  <img src="https://img.shields.io/badge/OCR-Tesseract-4285F4" alt="Tesseract OCR" />
  <img src="https://img.shields.io/badge/Export-Excel%20(.xlsx)-217346?logo=microsoftexcel&logoColor=white" alt="Excel Export" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" />
  <img src="https://img.shields.io/badge/Built%20with-Vibe%20Coding-8A2BE2" alt="Built with Vibe Coding" />
</p>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Installation & Setup Guide](#installation--setup-guide)
- [How to Use](#how-to-use)
- [Project Structure](#project-structure)
- [Vibe Coding & Prompt Engineering](#vibe-coding--prompt-engineering)
- [Fun Fact](#fun-fact)
- [Limitations & Known Issues](#limitations--known-issues)
- [Future Improvements](#future-improvements)
- [Author & Credits](#author--credits)
- [License](#license)

---

## Overview

**ProductDownloader By Anis** (`v2.0 (ML + OCR)`) is a Python **command-line (CLI)** desktop application built primarily for individuals and businesses in **Romania** operating in **e-commerce and dropshipping**.

Preparing product listings manually often requires saving gallery images one by one, removing irrelevant banners or icons, copying technical specs from tables or energy labels, resizing photos, and organizing files into folders. This tool streamlines that workflow from a single product URL or locally saved `.html` page into a clean, ready-to-review output folder containing processed images and a structured `.xlsx` workbook.

> **Language note:** While this repository documentation and the setup scripts (`install.ps1`, `Run.bat`) are written in English for broader accessibility, the application's interactive console prompts, status messages, specification labels, Excel export language, and Python source comments are written in **Romanian**, as the tool targets Romanian online stores and users.

---

## Features

All features below correspond directly to the current `v2.0 (ML + OCR)` implementation in `main.py` and `modules/`:

- **Dual Input Support (Live URL & Local HTML):**
  - Accepts `http://` and `https://` product URLs rendered via **Playwright (Chromium)**.
  - Accepts locally saved `.html` files (including drag-and-drop paths in the terminal) and automatically detects the original page URL from `<link rel="canonical">` or `<meta property="og:url">`.
- **Multi-Source Image Extraction & Download:**
  - Discovers unique product gallery image URLs from **HTML**, **JavaScript**, and **JSON** sources.
  - Downloads raw original images into `downloads/Original/<product_name>/` (using the page URL as `Referer`) and reports succeeded vs. failed downloads.
- **ML Image Classification & Relevance Filtering:**
  - Uses **OpenCLIP (`ViT-B-32`)** in zero-shot mode by default, or switches automatically to a compatible locally trained classifier if one exists.
  - Classifies each downloaded image as relevant or irrelevant and flags images needing OCR (`needs_ocr`).
  - Includes a built-in safety fallback: if all images are flagged as irrelevant or classification raises an error, all downloaded images are preserved for processing.
- **Automated Image Processing & Resizing:**
  - Resizes and exports processed product images into `output/<product_name>/` with white padding applied when needed, tracking target resolutions (`1000` / `2000` buckets), final resolution, and export format.
  - Uses **FFmpeg** when available, with automatic fallback to **Pillow**.
- **Selective OCR Extraction:**
  - Runs **Tesseract OCR** exclusively on images flagged with `needs_ocr=True` (such as diagrams or energy labels).
  - Logs detected language, PSM mode used, mean confidence percentage, and word count, and captures unitless numbers found on diagrams separately.
- **Multi-Source Specification Extraction & Reconciliation:**
  - Extracts product specs from **HTML** and **JSON**, skipping non-specification tables (e.g., bank/installment tables).
  - Extracts additional attributes from **OCR text** and from the product **description** (when longer than 20 characters).
  - Reconciles all sources and computes confidence scores (`0–100`), highlighting multi-source confirmations, OCR discrepancies, and conflicts.
  - Falls back to the raw extracted specification list if reconciliation fails.
- **Structured Excel Export:**
  - Saves `output/<product_name>/Product_Specifications.xlsx` containing the reconciled specifications along with ML classification results, OCR outputs, unitless diagram numbers, and ML summary metrics.
- **Human-in-the-Loop ML Feedback & Manual Training:**
  - After processing a product, an interactive feedback session (`F`) lets you label/correct images (relevant/irrelevant + category + optional note) and review/correct specifications (conflicts and OCR discrepancies are listed first; up to 40 displayed per session).
  - Feedback never triggers automatic retraining. You inspect dataset readiness with `status` and manually train the local relevance model with `train`.
- **Automatic Folder Organization:**
  - Sanitizes product names and automatically separates raw originals (`downloads/Original/<product_name>/`) from processed outputs and spreadsheets (`output/<product_name>/`).
- **Console Diagnostics:**
  - Displays FFmpeg availability, Tesseract OCR status, active ML classifier mode, saved feedback counts at startup, and detailed extraction/processing reports after each product run.

---

## Technologies Used

### Python Stack (verified from `requirements.txt` & source imports)

| Category | Package / Tool | Version | Role |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.12` (verified `3.12.10`) | Core application runtime |
| **Web Scraping** | `playwright` | `1.66.1` | Headless Chromium rendering for live product URLs |
| **HTML / XML Parsing** | `beautifulsoup4`, `lxml` | `4.15.0`, `6.2.1` | DOM parsing and specification extraction |
| **HTTP Client** | `requests` | `2.34.2` | Downloading product images |
| **Excel Generation** | `openpyxl` | `3.1.5` | Exporting formatted `.xlsx` specification workbooks |
| **Image Processing** | `pillow` | `13.0.0` | Image fallback and resizing support |
| **Deep Learning / Vision** | `torch`, `torchvision`, `open_clip_torch` | `2.16.0+cpu`, `0.29.2+cpu`, `4.3.0` | Zero-shot & embedding-based image classification (`ViT-B-32`, CPU) |
| **Model Hub & Vision Utils** | `huggingface_hub`, `timm` | `2.8.0`, `1.0.32` | Pretrained OpenCLIP model loading and vision backbones |
| **Classical ML & Numerics** | `scikit-learn`, `joblib`, `numpy`, `scipy` | `1.10.0`, `1.6.0`, `2.5.5`, `1.18.1` | Local classifier training, serialization, and scoring |
| **OCR Wrapper** | `pytesseract` | `0.3.13` | Python interface to Tesseract OCR |

### External Programs

| Tool | Required? | Purpose |
| :--- | :--- | :--- |
| **Playwright Chromium** | **Yes** (for live URLs) | Installed via `python -m playwright install chromium` |
| **Tesseract OCR** | Optional (recommended) | Required for OCR on flagged images; app still runs without it (`INDISPONIBIL`) |
| **FFmpeg** | Optional (recommended) | Preferred image processor; app automatically falls back to Pillow if missing |

---

## Installation & Setup Guide

### Prerequisites

- **OS:** Windows 10 or 11 (for the automated setup scripts; Python code uses `pathlib`)
- **Python:** **Python 3.12** (tested on `3.12.10`)
- **Internet connection:** Needed during installation to download Python packages, Playwright Chromium, and on first use when loading pretrained OpenCLIP weights.
- **Configuration files / API keys:** **None required.** There is no `.env` file, API key, or manual credential setup.

---

### Option A: Automated Setup on Windows (Recommended)

1. Clone the repository:
   ```powershell
   git clone [https://github.com/](https://github.com/)<JustOMoment>/ProductDownloader-By-Anis.git
   cd ProductDownloader-By-Anis
   ```
2. Double-click **`Setup.bat`**.
   - It launches `install.ps1` with Administrator privileges via PowerShell.
   - `install.ps1` uses `winget` to install **Python 3.12**, **Tesseract OCR** (trying `tesseract-ocr.tesseract` with fallback to `UB-Mannheim.TesseractOCR`), and **FFmpeg** (`Gyan.FFmpeg`).
   - It creates (or rebuilds if broken) a local `.venv` using real Python 3.12, installs dependencies from `requirements.txt` (with the PyTorch CPU wheel index), installs Playwright's **Chromium** browser, and prints a final status verification.
3. Launch the app anytime by double-clicking **`Run.bat`**.

---

### Option B: Manual Setup

1. Clone the repository and open a terminal inside it:
   ```powershell
   git clone [https://github.com/](https://github.com/)<JustOMoment>/ProductDownloader-By-Anis.git
   cd ProductDownloader-By-Anis
   ```
2. Create and activate a Python 3.12 virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Upgrade `pip` and install dependencies.
   > **Important:** Because `requirements.txt` pins **CPU-only PyTorch wheels** (`torch==2.16.0+cpu` and `torchvision==0.29.2+cpu`), you must include the PyTorch CPU index URL:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install --extra-index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu) -r requirements.txt
   ```
4. Install Playwright's Chromium browser:
   ```powershell
   python -m playwright install chromium
   ```
5. *(Optional but recommended)* Install **FFmpeg** and **Tesseract OCR** and ensure both are on your system `PATH`:
   ```powershell
   winget install --id Gyan.FFmpeg --exact
   winget install --id tesseract-ocr.tesseract --exact
   ```
6. Start the application:
   ```powershell
   python main.py
   ```

### Directories Created Automatically

You do **not** need to create output directories manually. At runtime, the application manages:
- `downloads/Original/<sanitized_product_name>/` — Raw downloaded gallery images.
- `output/<sanitized_product_name>/` — Processed images and `Product_Specifications.xlsx`.
- `data/` — Local ML feedback data and trained model artifacts (excluded from Git via `.gitignore`).

---

## How to Use

Start the application via **`Run.bat`** (Windows) or `.\.venv\Scripts\python.exe main.py`.

At startup, the banner displays FFmpeg status, Tesseract OCR status, active ML classifier mode, and saved feedback counters.

### Interactive Commands

| Input / Command | Behavior |
| :--- | :--- |
| **`http://...` or `https://...`** | Loads the live product page via Playwright (Chromium) and runs the full extraction, ML, OCR, image processing, and Excel export pipeline. |
| **Local `.html` file path** | Reads the saved HTML file directly (drag-and-drop supported), detects the canonical / `og:url` address, and runs the same pipeline. |
| **`status`** | Prints saved feedback statistics, training readiness, and local model status in JSON format. |
| **`train`** | Manually runs `train_relevance_model()` using collected feedback and prints the JSON result. |
| **`exit`** *(or `quit` / `q`)* | Closes the application. |

### Post-Processing Menu

After a product finishes processing, the console prints four detailed reports (**Image Extraction**, **ML Image Classification**, **OCR** if triggered, **Product Specifications**, and **Image Processing**), then prompts you with:

- **`Enter`** — Process another product.
- **`F`** — Open the manual **ML Feedback** menu:
  - `1` — Label/correct classified images (relevant vs. irrelevant + category + optional note).
  - `2` — Verify/correct specifications (conflicts and OCR discrepancies appear first).
  - `0` — Return.
- **`N`** — Exit the application.

### Output Structure

```text
downloads/
└── Original/
    └── <Sanitized_Product_Name>/
        └── ... (raw downloaded images)

output/
└── <Sanitized_Product_Name>/
    ├── ... (processed images with white padding if applied)
    └── Product_Specifications.xlsx
```

---

## Project Structure

```text
ProductDownloader-By-Anis/
├── assets/
│   └── logo.png                      # Application logo displayed in README
├── modules/
│   ├── __init__.py
│   ├── downloader.py                 # Image downloading & filename sanitization
│   ├── excel_exporter.py             # Formatted .xlsx report export
│   ├── image_extractor.py            # HTML / JS / JSON image URL extraction
│   ├── image_processor.py            # FFmpeg / Pillow image processing & padding
│   ├── product_specs.py              # Structured HTML & JSON spec extraction
│   ├── scraper.py                    # URL validation & Playwright page fetching
│   └── ml/
│       ├── __init__.py
│       ├── confidence_scorer.py      # Multi-source reconciliation & scoring
│       ├── feedback_manager.py       # Manual image & spec feedback persistence
│       ├── image_classifier.py       # OpenCLIP (ViT-B-32) & local classifier
│       ├── model_trainer.py          # Manual local relevance model training
│       ├── ocr_processor.py          # Selective Tesseract OCR processing
│       └── specification_extractor.py # Spec extraction from OCR & descriptions
├── main.py                           # CLI entry point & pipeline orchestration
├── install.ps1                       # Automated Windows dependency installer
├── Setup.bat                         # Admin launcher for install.ps1
├── Run.bat                           # Daily launcher using local .venv
├── requirements.txt                  # Pinned Python dependencies (CPU PyTorch)
├── .gitignore                        # Excludes .venv, outputs, local data & debug files
├── LICENSE                           # MIT License
└── README.md                         # Project documentation
```

*(Runtime folders such as `.venv/`, `downloads/`, `output/`, `data/`, `local_htmls/`, and `__pycache__/` are intentionally excluded from Git.)*

---

## Vibe Coding & Prompt Engineering

I want to be completely transparent about how **ProductDownloader By Anis** was built. This project was developed end-to-end using **Vibe Coding**:

- **I did not read a single line of code generated for this application.**
- **AI generated, modified, and organized the entire codebase.**
- **My contribution was Prompt Engineering and product direction** — writing detailed instructions, defining functional requirements, reporting issues from real-world tests, and requesting iterative fixes and improvements.
- **I coordinated the development lifecycle**, shaped the desired architecture and workflow, and tested/verified the final behavior on actual product pages.

Rather than claiming manual authorship of every Python module, I share this project as a practical showcase of **AI-assisted software engineering** — turning a real e-commerce workflow problem into a working, structured desktop tool through clear specifications, iteration, and verification.

---

## Fun Fact

> *"I don't particularly enjoy writing Python code, so I decided to let AI handle most of the typing while I stayed in charge of the vision, requirements, and testing. xD"*

---

## Limitations & Known Issues

- **Romanian CLI & output language:** Interactive console prompts, feedback labels, code comments, and exported specification labels are in Romanian.
- **Windows-oriented installer:** `Setup.bat`, `install.ps1`, and `Run.bat` target Windows (and rely on `winget`). Linux/macOS users must install Python 3.12, Playwright Chromium, and optional FFmpeg/Tesseract manually.
- **CPU-only PyTorch configuration:** `requirements.txt` pins `+cpu` builds of PyTorch and torchvision; GPU acceleration (CUDA) is not configured by default.
- **Anti-bot & site layout sensitivity:** Some e-commerce sites block headless browsers or use non-standard markup. When live fetching fails, saving the page manually as `.html` and passing the local file path provides a fallback.
- **Manual review still recommended:** Automated extraction and OCR can produce ambiguous values or conflicts (flagged in the Excel workbook and prioritized in the feedback menu), so human review before publishing listings is recommended.
- **No automatic retraining:** Feedback collected via `F` is stored locally and only used after you explicitly run the `train` command.

---

## Future Improvements

Potential next steps (not yet implemented):

- Full English localization option for CLI prompts and Excel headers.
- Optional GUI desktop interface wrapping the existing CLI pipeline.
- Batch processing mode from a list of URLs or `.html` files.
- Optional GPU-accelerated PyTorch installation profile.

---

## Author & Credits

- **Author:** Chakas Anis
- **GitHub:** [@<JustOMoment>](https://github.com/<JustOMoment>)

Built with Python, Playwright, OpenCLIP, Tesseract OCR, FFmpeg/Pillow, openpyxl, and AI-assisted development through Vibe Coding.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.