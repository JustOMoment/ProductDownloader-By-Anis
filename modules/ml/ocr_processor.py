import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageStat

BASE_DIR = Path(__file__).resolve().parents[2]

UNIT_OR_NUM_RE = re.compile(
    r"^(\d+(?:[.,:/x×-]\d+)*|mm|cm|m|kg|g|l|ml|w|kw|v|a|hz|khz|mhz|ghz|db|dba|°c|rpm|gb|tb|mb|mah|wh)$",
    re.IGNORECASE,
)
HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9ĂÂÎȘȚăâîșț]")
HAS_DIGIT_RE = re.compile(r"\d")


def _windows_tesseract_candidates() -> list[Path]:
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
    return candidates


def configure_tesseract() -> tuple[bool, str | None, str]:
    """
    Caută și configurează executabilul Tesseract OCR.
    Returnează: (disponibil, cale_executabil, mesaj_sau_versiune).
    """
    found = shutil.which("tesseract")
    if not found:
        for cand in _windows_tesseract_candidates():
            if cand.exists() and cand.is_file():
                found = str(cand)
                break

    if not found:
        return (
            False,
            None,
            "Tesseract OCR nu a fost găsit (nici în PATH, nici în folderele standard Program Files).",
        )

    pytesseract.pytesseract.tesseract_cmd = found
    try:
        version = str(pytesseract.get_tesseract_version()).splitlines()[0].strip()
        return True, found, version
    except Exception as exc:
        return False, found, f"Tesseract găsit la {found}, dar nu poate rula: {exc}"


def get_available_languages() -> list[str]:
    """Returnează lista limbilor instalate în Tesseract (fără 'osd')."""
    try:
        langs = pytesseract.get_languages(config="")
        return [l for l in langs if l and l.lower() != "osd"]
    except Exception:
        return []


def resolve_language(requested_lang: str | None = None) -> str:
    """Alege limba optimă pe baza limbilor instalate (preferă 'ron+eng')."""
    installed = get_available_languages()
    installed_set = {l.lower() for l in installed}

    if requested_lang:
        parts = [p.strip() for p in requested_lang.split("+") if p.strip()]
        valid = [p for p in parts if p.lower() in installed_set]
        if valid:
            return "+".join(valid)

    if "ron" in installed_set and "eng" in installed_set:
        return "ron+eng"
    if "ron" in installed_set:
        return "ron"
    if "eng" in installed_set:
        return "eng"
    if installed:
        return installed[0]
    return "eng"


def _preprocess_for_ocr(image_path: Path) -> Image.Image:
    """
    Pregătește imaginea pentru OCR:
    - corectează orientarea EXIF și aplatizează transparența pe fundal alb;
    - convertește în grayscale și inversează dacă fundalul este închis;
    - mărește imaginile mici pentru citirea clară a cotelor/cifrelor;
    - îmbunătățește contrastul și claritatea marginilor textului.
    """
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        else:
            rgb = img.convert("RGB")

    gray = ImageOps.grayscale(rgb)

    mean_brightness = ImageStat.Stat(gray).mean[0]
    if mean_brightness < 100:
        gray = ImageOps.invert(gray)

    max_dim = max(gray.size)
    if max_dim < 1600 and max_dim > 0:
        scale = min(3.0, 1800.0 / max_dim)
        new_size = (int(gray.width * scale), int(gray.height * scale))
        gray = gray.resize(new_size, Image.Resampling.LANCZOS)

    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))
    return gray


def _run_ocr_pass(
    img: Image.Image,
    lang: str,
    psm: int,
    min_confidence: float,
) -> dict[str, Any]:
    config = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(
        img,
        lang=lang,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    total_entries = len(data.get("text", []))
    line_groups: dict[tuple[int, int, int, int], list[str]] = {}
    confs: list[float] = []

    for i in range(total_entries):
        word = str(data["text"][i]).strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < 0:
            continue

        keep_word = conf >= min_confidence or (
            conf >= 30.0 and bool(UNIT_OR_NUM_RE.match(word))
        )
        if not keep_word:
            continue

        key = (
            int(data["page_num"][i]),
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        line_groups.setdefault(key, []).append(word)
        confs.append(conf)

    clean_lines: list[str] = []
    seen_lines: set[str] = set()
    for _, words in sorted(line_groups.items()):
        line = re.sub(r"\s+", " ", " ".join(words)).strip()
        line = line.strip("|~`^_=\\")
        if len(line) < 2 and not HAS_DIGIT_RE.search(line):
            continue
        if not HAS_ALNUM_RE.search(line):
            continue
        dedupe_key = line.lower()
        if dedupe_key not in seen_lines:
            seen_lines.add(dedupe_key)
            clean_lines.append(line)

    mean_conf = (sum(confs) / len(confs)) if confs else 0.0
    digit_hits = sum(1 for ln in clean_lines if HAS_DIGIT_RE.search(ln))
    # Punctaj orientativ: preferă textul bogat în cote/cifre cu încredere bună
    quality_score = (digit_hits * 2.5) + (len(confs) * (mean_conf / 100.0))

    return {
        "psm": psm,
        "lines": clean_lines,
        "raw_text": "\n".join(clean_lines),
        "mean_confidence": round(mean_conf, 1),
        "word_count": len(confs),
        "score": quality_score,
    }


def extract_text_from_image(
    image_path: str | Path,
    image_label: str = "Technical image",
    min_confidence: float = 45.0,
    lang: str | None = None,
) -> dict[str, Any]:
    """Extrage textul structurat pe linii dintr-o singură imagine folosind Tesseract OCR."""
    path = Path(image_path)
    base_result: dict[str, Any] = {
        "image_path": str(path),
        "filename": path.name,
        "image_label": image_label,
        "ocr_available": False,
        "language": None,
        "psm_used": None,
        "raw_text": "",
        "lines": [],
        "mean_confidence": 0.0,
        "word_count": 0,
        "error": None,
    }

    if not path.exists() or not path.is_file():
        base_result["error"] = f"Fișierul nu există: {path}"
        return base_result

    available, _, info = configure_tesseract()
    if not available:
        base_result["error"] = info
        return base_result

    used_lang = resolve_language(lang)
    base_result["ocr_available"] = True
    base_result["language"] = used_lang

    try:
        processed = _preprocess_for_ocr(path)
        psm_candidates = (11, 3) if image_label == "Dimensions" else (6, 3)
        best_pass: dict[str, Any] | None = None

        for psm in psm_candidates:
            current = _run_ocr_pass(processed, used_lang, psm, min_confidence)
            if best_pass is None or current["score"] > best_pass["score"]:
                best_pass = current

        if best_pass is not None:
            base_result["psm_used"] = best_pass["psm"]
            base_result["raw_text"] = best_pass["raw_text"]
            base_result["lines"] = best_pass["lines"]
            base_result["mean_confidence"] = best_pass["mean_confidence"]
            base_result["word_count"] = best_pass["word_count"]
    except Exception as exc:
        base_result["error"] = str(exc)

    return base_result


def process_images_ocr(
    image_items: list[dict[str, Any] | str | Path],
    min_confidence: float = 45.0,
    only_needs_ocr: bool = True,
    lang: str | None = None,
) -> list[dict[str, Any]]:
    """
    Rulează OCR pe o listă de imagini.
    Acceptă fie rezultatele directe de la image_classifier.classify_images(),
    fie simple căi către fișiere.
    """
    available, _, info = configure_tesseract()
    if not available:
        print(f"[AVERTISMENT] OCR dezactivat: {info}", flush=True)
        return []

    results: list[dict[str, Any]] = []
    for item in image_items:
        if isinstance(item, dict):
            if only_needs_ocr and not item.get("needs_ocr", False):
                continue
            img_path = item.get("image_path", "")
            label = item.get("label", "Technical image")
        else:
            img_path = str(item)
            label = "Technical image"

        res = extract_text_from_image(
            img_path,
            image_label=label,
            min_confidence=min_confidence,
            lang=lang,
        )
        results.append(res)

    return results


def _load_test_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _run_self_test() -> None:
    available, exe_path, info = configure_tesseract()
    print(f"Tesseract disponibil: {available} | Cale: {exe_path} | Info: {info}")
    if not available:
        print(
            "Instalează-l cu: winget install --id UB-Mannheim.TesseractOCR --exact --source winget"
        )
        return

    print(f"Limbi instalate: {get_available_languages()} | Limba aleasă: {resolve_language()}")

    if len(sys.argv) > 1:
        target = Path(sys.argv[1].strip('"').strip("'"))
        if target.is_dir():
            paths = sorted(
                p
                for p in target.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".avif")
            )
        elif target.is_file():
            paths = [target]
        else:
            print(f"[EROARE] Calea nu există: {target}")
            return

        for p in paths:
            res = extract_text_from_image(p, image_label="Dimensions")
            print(
                f"\n--- {res['filename']} | lang={res['language']} | psm={res['psm_used']} "
                f"| conf={res['mean_confidence']}% | words={res['word_count']} ---"
            )
            if res["error"]:
                print(f"  [EROARE] {res['error']}")
            elif res["lines"]:
                for ln in res["lines"]:
                    print(f"  {ln}")
            else:
                print("  (fără text detectat)")
        return

    tmp_dir = BASE_DIR / "data" / "_test_ocr"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (1000, 520), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = _load_test_font(38)
        draw.rectangle([180, 120, 720, 420], outline=(0, 0, 0), width=4)
        draw.line([180, 90, 720, 90], fill=(0, 0, 0), width=3)
        draw.text((380, 40), "595 mm", fill=(0, 0, 0), font=font)
        draw.line([760, 120, 760, 420], fill=(0, 0, 0), width=3)
        draw.text((780, 250), "595 mm", fill=(0, 0, 0), font=font)
        draw.text((220, 220), "Capacitate: 73 L", fill=(0, 0, 0), font=font)
        draw.text((220, 290), "Putere: 3650 W", fill=(0, 0, 0), font=font)
        test_path = tmp_dir / "diagram_test.png"
        img.save(test_path)

        res = extract_text_from_image(test_path, image_label="Dimensions")
        print(
            f"[OK] OCR test | lang={res['language']} | psm={res['psm_used']} "
            f"| conf={res['mean_confidence']}% | lines={len(res['lines'])}"
        )
        for ln in res["lines"]:
            print(f"  - {ln}")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    _run_self_test()