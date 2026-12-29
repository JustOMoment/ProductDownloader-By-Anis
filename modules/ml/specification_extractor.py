import json
import re
import sys
from pathlib import Path
from typing import Any

# Linii tipice `Etichetă: Valoare`
KEY_VALUE_RE = re.compile(
    r"^([A-Za-zĂÂÎȘȚăâîșț][A-Za-z0-9ĂÂÎȘȚăâîșț\s/().-]{1,45}?)\s*[:=]\s*(.{1,120})$"
)

# OCR de pe etichete energetice: `0 87 kWh/cycle*` -> `0.87 kWh/cycle`
ENERGY_SPACED_RE = re.compile(
    r"\b(0)\s+(\d{1,2})\s*(kwh\s*/\s*(?:cycle|ciclu|100\s*cycles?|100\s*cicluri|annum|an))\b",
    re.IGNORECASE,
)

# Valori tehnice cu unități explicite (nu inventăm unități lipsă)
UNIT_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "Dimensiuni",
        "Dimensiuni (extras din text)",
        re.compile(
            r"\b(\d+(?:[.,]\d+)?\s*[x×]\s*\d+(?:[.,]\d+)?(?:\s*[x×]\s*\d+(?:[.,]\d+)?)?\s*(?:mm|cm|m))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Etichetă energetică",
        "Consum energie",
        re.compile(
            r"\b(\d+(?:[.,]\d+)?\s*kwh(?:\s*/\s*(?:cycle|ciclu|100\s*cycles?|100\s*cicluri|annum|an))?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Specificații tehnice",
        "Putere",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:kW|W))\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Capacitate / Volum",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:mAh|Wh|ml|litri|liters?|L))\b", re.IGNORECASE),
    ),
    (
        "Dimensiuni",
        "Greutate",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:kg|g))\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Nivel zgomot",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*dB(?:\(A\)|A)?)\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Tensiune alimentare",
        re.compile(r"\b(\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?\s*V)\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Frecvență",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:GHz|MHz|kHz|Hz))\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Viteză rotație",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*rpm)\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Temperatură",
        re.compile(r"\b(-?\d+(?:[.,]\d+)?\s*°\s*C)\b", re.IGNORECASE),
    ),
    (
        "Dimensiuni",
        "Cotă / Dimensiune",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:mm|cm))\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Memorie / Stocare",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:TB|GB|MB)(?:\s+(?:DDR\d|SSD|HDD|NVMe|RAM|GDDR\d))?)\b", re.IGNORECASE),
    ),
    (
        "Specificații tehnice",
        "Viteză rețea",
        re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:Gbps|Mbps))\b", re.IGNORECASE),
    ),
]

EU_REG_RE = re.compile(
    r"\b((?:20(?:1\d|2\d))/\d{3,4}|[1-9]\d{1,3}/20(?:1\d|2\d))\b"
)

EXPLICIT_ENERGY_CLASS_RE = re.compile(
    r"\b(?:clasa?\s+(?:de\s+)?(?:eficien[tț][aă]\s+)?energetic[aă]|energy\s+class)\s*[:=-]?\s*(A\+{1,3}|[A-G])\b",
    re.IGNORECASE,
)

MODEL_TOKEN_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{4,22}$")
PURE_UNIT_VALUE_RE = re.compile(
    r"^\d+(?:[.,]\d+)?(?:mm|cm|m|kg|g|l|ml|w|kw|v|a|hz|khz|mhz|ghz|db|dba|gb|tb|mb|mah|wh|rpm|ddr\d)$",
    re.IGNORECASE,
)
BARE_NUMBER_LINE_RE = re.compile(r"^\d{2,4}$")

ENERGY_LABEL_SIGNALS = (
    "energ",
    "eheprua",  # 'енергия' citit cu model eng de Tesseract
    "kwh/cycle",
    "kwh/ciclu",
    "kwh/100",
    "kwh/annum",
    "kwh/an",
    "65/2014",
    "2017/1369",
    "2019/2016",
    "2019/2014",
    "2019/2015",
    "2019/2017",
    "2019/2018",
)

ENERGY_BOILERPLATE_WORDS = {
    "cyklus",
    "zyklus",
    "ciclo",
    "ciklus",
    "ciklas",
    "cikls",
    "cyclus",
    "cykl",
    "ciclu",
    "ohjelma",
    "portion",
    "energymeter",
    "tstikkel",
}

BRAND_STOPWORDS = {
    "ENERG",
    "ENERGY",
    "ENERGIA",
    "ENERGIE",
    "CLASS",
    "CLASA",
    "CYCLE",
    "CICLU",
    "PROGRAM",
    "VOLUME",
    "VOLUM",
    "MODEL",
    "TOTAL",
    "CAPACITY",
    "CAPACITATE",
    "POWER",
    "PUTERE",
    "LITRI",
    "LITER",
    "WATER",
    "NOISE",
    "SPEED",
    "WIDTH",
    "HEIGHT",
    "DEPTH",
    "WEIGHT",
}


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _is_energy_label(lines: list[str]) -> bool:
    joined = " ".join(lines).lower()
    hits = sum(1 for sig in ENERGY_LABEL_SIGNALS if sig in joined)
    return hits >= 2


def _is_boilerplate_line(line: str) -> bool:
    tokens = re.findall(r"[A-Za-zĂÂÎȘȚăâîșț]+", line.lower())
    if not tokens:
        return not bool(re.search(r"\d", line))
    boilerplate_hits = sum(1 for t in tokens if t in ENERGY_BOILERPLATE_WORDS)
    return boilerplate_hits >= 2


def _is_valid_model_token(token: str) -> bool:
    cleaned = token.strip().strip(".,:;*!|")
    if not MODEL_TOKEN_RE.match(cleaned):
        return False
    if not any(ch.isalpha() for ch in cleaned) or not any(ch.isdigit() for ch in cleaned):
        return False
    if PURE_UNIT_VALUE_RE.match(cleaned):
        return False
    if re.match(r"^DDR\d$", cleaned, re.IGNORECASE):
        return False
    return True


def _extract_brand_and_model_from_energy_label(
    lines: list[str],
    known_brand: str = "",
    product_title: str = "",
) -> list[tuple[str, str, str, str]]:
    """
    Extrage perechi (name, value, confidence, note) pentru brand și cod model
    de pe eticheta energetică, păstrând exact textul citit de OCR.
    """
    found: list[tuple[str, str, str, str]] = []
    title_words = {
        w.upper() for w in re.findall(r"[A-Za-z0-9]{2,}", product_title or "")
    }
    target_brand = known_brand.strip().upper() if known_brand else ""

    for idx, line in enumerate(lines[:10]):
        token = line.strip().strip(".,:;*!|-")
        if not token:
            continue
        upper = token.upper()

        is_known_match = bool(target_brand and upper == target_brand)
        is_title_brand_match = bool(
            upper.isalpha() and len(upper) >= 3 and upper in title_words and upper not in BRAND_STOPWORDS
        )
        is_generic_brand_line = bool(
            token.isupper()
            and upper.isalpha()
            and 3 <= len(upper) <= 18
            and upper not in BRAND_STOPWORDS
        )

        # Lookahead pentru linia imediat următoare (adesea codul modelului pe etichetele UE)
        next_model = None
        if idx + 1 < len(lines):
            cand = lines[idx + 1].strip().strip(".,:;*!|-")
            if _is_valid_model_token(cand):
                next_model = cand

        if is_known_match or is_title_brand_match or (is_generic_brand_line and next_model):
            conf = "Ridicată" if (is_known_match or is_title_brand_match) else "Medie"
            found.append(("Brand", token, conf, "Detectat pe eticheta energetică"))
            if next_model:
                found.append(
                    (
                        "Model (OCR)",
                        next_model,
                        "Medie",
                        "Citit brut din etichetă; de verificat față de titlu/HTML",
                    )
                )
            break

    return found


def _append_spec(
    specs: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    category: str,
    name: str,
    value: str,
    source: str,
    confidence: str,
    origin_file: str = "",
    note: str = "",
    ocr_confidence: float | None = None,
) -> bool:
    clean_name = _clean_text(name).rstrip(":=")
    clean_value = _clean_text(value).strip("*|,;")

    if not clean_name or not clean_value:
        return False
    if len(clean_name) > 80 or len(clean_value) > 250:
        return False

    key = (clean_name.lower(), re.sub(r"\s+", " ", clean_value.lower()))
    if key in seen:
        return False

    seen.add(key)
    entry: dict[str, Any] = {
        "category": _clean_text(category) or "Specificații tehnice",
        "name": clean_name,
        "value": clean_value,
        "source": source,
        "confidence": confidence,
    }
    if origin_file:
        entry["origin_file"] = origin_file
    if note:
        entry["note"] = note
    if ocr_confidence is not None:
        entry["ocr_confidence"] = round(float(ocr_confidence), 1)
    specs.append(entry)
    return True


def _infer_category_for_key(key: str) -> str:
    low = key.lower()
    if any(w in low for w in ("brand", "producator", "producător", "model", "sku", "cod")):
        return "General"
    if any(w in low for w in ("energie", "energy", "clasa", "class", "regulament")):
        return "Etichetă energetică"
    if any(
        w in low
        for w in (
            "dimensiun",
            "latime",
            "lățime",
            "inaltime",
            "înălțime",
            "adancime",
            "adâncime",
            "lungime",
            "greutate",
            "width",
            "height",
            "depth",
            "weight",
        )
    ):
        return "Dimensiuni"
    return "Specificații tehnice"


def extract_specs_from_text(
    text: str,
    source: str = "OCR",
    base_confidence: str = "Medie",
    product_title: str = "",
    known_brand: str = "",
    image_label: str = "",
    origin_file: str = "",
    ocr_confidence: float | None = None,
) -> dict[str, Any]:
    """
    Extrage specificații structurate și validate (fără valori inventate) din text liber sau OCR.
    Numerele izolate fără etichetă/unitate nu intră în `specs`, ci în `unlabeled_numbers`.
    """
    raw_lines = [_clean_text(ln) for ln in (text or "").splitlines()]
    lines = [ln for ln in raw_lines if ln]

    specs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    unlabeled_numbers: list[str] = []

    if not lines:
        return {
            "specs": specs,
            "detected_type": "empty",
            "unlabeled_numbers": unlabeled_numbers,
            "raw_line_count": 0,
        }

    is_energy = _is_energy_label(lines)
    if is_energy:
        detected_type = "energy_label"
    elif image_label == "Dimensions":
        detected_type = "dimensions"
    elif image_label == "Technical image":
        detected_type = "technical"
    else:
        detected_type = "text"

    # 1. Dacă este etichetă energetică, încercăm Brand + Model din antet
    if is_energy:
        for b_name, b_val, b_conf, b_note in _extract_brand_and_model_from_energy_label(
            lines,
            known_brand=known_brand,
            product_title=product_title,
        ):
            _append_spec(
                specs,
                seen,
                "General",
                b_name,
                b_val,
                source,
                b_conf,
                origin_file=origin_file,
                note=b_note,
                ocr_confidence=ocr_confidence,
            )

    # 2. Analizăm fiecare linie în parte
    for line in lines:
        if _is_boilerplate_line(line):
            continue

        # Număr izolat fără unitate/etichetă (frecvent pe diagramele de cote)
        if BARE_NUMBER_LINE_RE.match(line):
            if line not in unlabeled_numbers:
                unlabeled_numbers.append(line)
            continue

        # Regulament UE (doar pe etichete energetice)
        if is_energy:
            reg_m = EU_REG_RE.search(line)
            if reg_m:
                _append_spec(
                    specs,
                    seen,
                    "Etichetă energetică",
                    "Regulament UE",
                    reg_m.group(1),
                    source,
                    base_confidence,
                    origin_file=origin_file,
                    ocr_confidence=ocr_confidence,
                )
                continue

        # Clasă energetică DOAR dacă există cuvânt cheie explicit
        cls_m = EXPLICIT_ENERGY_CLASS_RE.search(line)
        if cls_m:
            _append_spec(
                specs,
                seen,
                "Etichetă energetică",
                "Clasă energetică",
                cls_m.group(1).upper(),
                source,
                base_confidence,
                origin_file=origin_file,
                ocr_confidence=ocr_confidence,
            )

        # Normalizare conservatoare pentru `0 87 kWh/cycle*`
        work_line = ENERGY_SPACED_RE.sub(r"\1.\2 \3", line)
        ocr_normalized = work_line != line

        # Perechi explicite `Cheie: Valoare`
        kv_m = KEY_VALUE_RE.match(work_line)
        if kv_m:
            key = kv_m.group(1).strip()
            val = kv_m.group(2).strip()
            letter_count = len(re.findall(r"[A-Za-zĂÂÎȘȚăâîșț]", key))
            if (
                letter_count >= 2
                and "http" not in key.lower()
                and not val.startswith("//")
            ):
                _append_spec(
                    specs,
                    seen,
                    _infer_category_for_key(key),
                    key,
                    val,
                    source,
                    base_confidence,
                    origin_file=origin_file,
                    note="Normalizat OCR (spațiu->punct)" if ocr_normalized else "",
                    ocr_confidence=ocr_confidence,
                )
                continue

        # Valori cu unități explicite (evităm suprapunerea ex: dimensiuni deja prinse nu mai generează cote separate)
        matched_spans: list[tuple[int, int]] = []
        for cat, label, pattern in UNIT_PATTERNS:
            for m in pattern.finditer(work_line):
                span = m.span(1)
                if any(not (span[1] <= s or span[0] >= e) for s, e in matched_spans):
                    continue
                val = _clean_text(m.group(1))
                note = "Normalizat OCR (spațiu->punct)" if ocr_normalized else ""
                _append_spec(
                    specs,
                    seen,
                    cat,
                    label,
                    val,
                    source,
                    base_confidence,
                    origin_file=origin_file,
                    note=note,
                    ocr_confidence=ocr_confidence,
                )
                matched_spans.append(span)

    return {
        "specs": specs,
        "detected_type": detected_type,
        "unlabeled_numbers": unlabeled_numbers,
        "raw_line_count": len(lines),
    }


def extract_specs_from_ocr_results(
    ocr_results: list[dict[str, Any]],
    product_title: str = "",
    known_brand: str = "",
) -> dict[str, Any]:
    """
    Extrage și deduplică specificațiile din lista returnată de `ocr_processor.process_images_ocr()`.
    """
    all_specs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    per_image_summary: list[dict[str, Any]] = []
    unlabeled_by_file: dict[str, list[str]] = {}

    for item in ocr_results:
        raw_text = item.get("raw_text", "")
        filename = item.get("filename", "")
        img_label = item.get("image_label", "Technical image")
        ocr_conf = item.get("mean_confidence")

        if not raw_text:
            per_image_summary.append(
                {
                    "filename": filename,
                    "detected_type": "empty",
                    "specs_found": 0,
                    "unlabeled_numbers": [],
                }
            )
            continue

        # Nivelul de încredere de bază depinde și de scorul mediu al OCR-ului
        if isinstance(ocr_conf, (int, float)) and ocr_conf < 65:
            base_conf = "Scăzută"
        else:
            base_conf = "Medie"

        res = extract_specs_from_text(
            raw_text,
            source="OCR",
            base_confidence=base_conf,
            product_title=product_title,
            known_brand=known_brand,
            image_label=img_label,
            origin_file=filename,
            ocr_confidence=ocr_conf if isinstance(ocr_conf, (int, float)) else None,
        )

        added = 0
        for sp in res["specs"]:
            if _append_spec(
                all_specs,
                seen,
                sp["category"],
                sp["name"],
                sp["value"],
                sp["source"],
                sp["confidence"],
                origin_file=sp.get("origin_file", ""),
                note=sp.get("note", ""),
                ocr_confidence=sp.get("ocr_confidence"),
            ):
                added += 1

        if res["unlabeled_numbers"]:
            unlabeled_by_file[filename] = res["unlabeled_numbers"]

        per_image_summary.append(
            {
                "filename": filename,
                "detected_type": res["detected_type"],
                "specs_found": added,
                "unlabeled_numbers": res["unlabeled_numbers"],
            }
        )

    return {
        "specs": all_specs,
        "per_image": per_image_summary,
        "unlabeled_by_file": unlabeled_by_file,
        "total_extracted": len(all_specs),
    }


def extract_specs_from_description(
    description_text: str,
    product_title: str = "",
    known_brand: str = "",
) -> list[dict[str, Any]]:
    """Extrage specificații structurate (cu unități explicite) din descrierea produsului."""
    # Păstrăm separarea propozițiilor/liniilor pentru regex-uri curate
    prepared = re.sub(r"[;|•]\s*", "\n", description_text or "")
    res = extract_specs_from_text(
        prepared,
        source="Descriere (NLP)",
        base_confidence="Medie",
        product_title=product_title,
        known_brand=known_brand,
    )
    return res["specs"]


def _run_self_test() -> None:
    if len(sys.argv) > 1:
        from modules.ml.ocr_processor import extract_text_from_image

        target = Path(sys.argv[1].strip('"').strip("'"))
        if not target.exists():
            print(f"[EROARE] Calea nu există: {target}")
            return
        paths = (
            sorted(
                p
                for p in target.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".avif")
            )
            if target.is_dir()
            else [target]
        )
        ocr_items = [extract_text_from_image(p, image_label="Dimensions") for p in paths]
        out = extract_specs_from_ocr_results(ocr_items, product_title=target.parent.name)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    sample_ocr = [
        {
            "filename": "diagram_test.png",
            "image_label": "Dimensions",
            "mean_confidence": 91.3,
            "raw_text": "595 mm\nCapacitate: 73 L\nPutere: 3650 W",
        },
        {
            "filename": "image_09.webp",
            "image_label": "Dimensions",
            "mean_confidence": 80.5,
            "raw_text": "0°\n564\n343\n546\n60\n34\n30\nRY;\n599\n20 *\n462\n89°\n10!",
        },
        {
            "filename": "image_10.webp",
            "image_label": "Technical image",
            "mean_confidence": 79.1,
            "raw_text": (
                "ENERG\neHeprua -\nGO\nWHIRLPOOL\nWOISS8PM2SEA\nAt\nxN\n0.65\nAN)\n73.\n"
                "0 87 kWh/cycle*\n"
                "- - cyklus - portion zyklus - - ciclo - tstikkel - ohjelma - ciklus\n"
                "ciklas - cikls « - cyclus - cykl - ciclu program -\n"
                "65/2014"
            ),
        },
    ]

    result = extract_specs_from_ocr_results(
        sample_ocr,
        product_title="Cuptor incorporabil WHIRLPOOL WOI5S8PM2SEA, Electric",
    )
    print("[OK] specification_extractor self-test:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _run_self_test()