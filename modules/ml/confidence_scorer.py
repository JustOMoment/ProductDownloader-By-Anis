import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

# Greutatea de bază (0-100) pentru fiecare sursă de date
SOURCE_BASE_WEIGHTS: dict[str, int] = {
    "JSON-LD": 92,
    "HTML Table": 90,
    "HTML List": 88,
    "JSON": 86,
    "JavaScript": 86,
    "HTML": 84,
    "HTML Section": 76,
    "Descriere (NLP)": 68,
    "OCR": 62,
}

# Aliasuri pentru alinierea specificațiilor între HTML, JSON-LD și OCR
CANONICAL_NAME_MAP: dict[str, str] = {
    "brand": "brand",
    "producator": "brand",
    "manufacturer": "brand",
    "marca": "brand",
    "model": "model",
    "model (ocr)": "model",
    "cod model": "model",
    "sku": "sku",
    "cod produs (mpn)": "mpn",
    "mpn": "mpn",
    "ean / gtin-13": "ean",
    "gtin-13": "ean",
    "ean": "ean",
    "nume produs": "nume produs",
    "pret": "pret",
    "disponibilitate": "disponibilitate",
    "descriere": "descriere",
    "capacitate": "capacitate",
    "capacitate / volum": "capacitate",
    "volum": "capacitate",
    "volum net": "capacitate",
    "capacity": "capacitate",
    "putere": "putere",
    "putere maxima": "putere",
    "putere nominala": "putere",
    "power": "putere",
    "consum energie": "consum energie",
    "consum energetic": "consum energie",
    "consum de energie": "consum energie",
    "energy consumption": "consum energie",
    "clasa energetica": "clasa energetica",
    "clasa de eficienta energetica": "clasa energetica",
    "clasa eficienta energetica": "clasa energetica",
    "energy class": "clasa energetica",
    "regulament ue": "regulament ue",
    "greutate": "greutate",
    "masa": "greutate",
    "weight": "greutate",
    "latime": "latime",
    "width": "latime",
    "inaltime": "inaltime",
    "height": "inaltime",
    "adancime": "adancime",
    "depth": "adancime",
    "lungime": "lungime",
    "length": "lungime",
    "dimensiuni": "dimensiuni",
    "dimensiuni (extras din text)": "dimensiuni",
    "nivel zgomot": "nivel zgomot",
    "zgomot": "nivel zgomot",
    "noise level": "nivel zgomot",
    "tensiune alimentare": "tensiune alimentare",
    "tensiune": "tensiune alimentare",
    "frecventa": "frecventa",
    "viteza rotatie": "viteza rotatie",
    "temperatura": "temperatura",
    "culoare": "culoare",
    "color": "culoare",
    "material": "material",
}

# Câmpuri care pot avea în mod legitim mai multe valori distincte pe același produs
MULTI_VALUE_KEYS = {
    "cota / dimensiune",
    "memorie / stocare",
    "viteza retea",
}

# Caractere confundate frecvent de Tesseract pe etichete și coduri de model
OCR_CONFUSION_MAP = str.maketrans({
    "s": "5",
    "o": "0",
    "i": "1",
    "l": "1",
    "b": "8",
    "z": "2",
    "g": "6",
})

# Regex pentru extragerea perechii (număr, unitate)
NUM_UNIT_RE = re.compile(
    r"^(\d+(?:[.,]\d+)?)\s*"
    r"(kwh\s*/\s*(?:cycle|ciclu|100\s*cycles?|100\s*cicluri|annum|an|year)|"
    r"kwh|kw|w|mm|cm|m|kg|g|ml|litri|liters?|l|"
    r"db(?:\(a\)|a)?|ghz|mhz|khz|hz|rpm|tb|gb|mb|mah|wh|v)$",
    re.IGNORECASE,
)

# Conversie la unitate de bază: unitate -> (unitate_bază, factor)
UNIT_CONVERSION: dict[str, tuple[str, float]] = {
    "mm": ("mm", 1.0),
    "cm": ("mm", 10.0),
    "m": ("mm", 1000.0),
    "w": ("w", 1.0),
    "kw": ("w", 1000.0),
    "g": ("g", 1.0),
    "kg": ("g", 1000.0),
    "ml": ("ml", 1.0),
    "l": ("ml", 1000.0),
    "litri": ("ml", 1000.0),
    "liter": ("ml", 1000.0),
    "liters": ("ml", 1000.0),
    "hz": ("hz", 1.0),
    "khz": ("hz", 1_000.0),
    "mhz": ("hz", 1_000_000.0),
    "ghz": ("hz", 1_000_000_000.0),
    "mb": ("mb", 1.0),
    "gb": ("mb", 1024.0),
    "tb": ("mb", 1_048_576.0),
    "db": ("db", 1.0),
    "dba": ("db", 1.0),
    "db(a)": ("db", 1.0),
    "rpm": ("rpm", 1.0),
    "mah": ("mah", 1.0),
    "wh": ("wh", 1.0),
    "v": ("v", 1.0),
    "kwh": ("kwh", 1.0),
    "kwh/cycle": ("kwh/cycle", 1.0),
    "kwh/ciclu": ("kwh/cycle", 1.0),
    "kwh/100 cycles": ("kwh/100 cycles", 1.0),
    "kwh/100 cycle": ("kwh/100 cycles", 1.0),
    "kwh/100 cicluri": ("kwh/100 cycles", 1.0),
    "kwh/annum": ("kwh/year", 1.0),
    "kwh/an": ("kwh/year", 1.0),
    "kwh/year": ("kwh/year", 1.0),
}


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _canonical_key(name: str) -> str:
    cleaned = _strip_accents(str(name or "").strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).rstrip(":=")
    return CANONICAL_NAME_MAP.get(cleaned, cleaned)


def _source_group(source: str) -> str:
    low = (source or "").lower()
    if "json" in low:
        return "JSON"
    if "ocr" in low:
        return "OCR"
    if "nlp" in low or "descriere" in low:
        return "NLP"
    if "javascript" in low or low.strip() == "js":
        return "JS"
    return "HTML"


def _source_weight(spec: dict[str, Any]) -> int:
    source = str(spec.get("source", "HTML")).strip()
    weight = SOURCE_BASE_WEIGHTS.get(source, 75)

    # Ajustăm ponderea OCR în funcție de scorul raportat de Tesseract
    if source == "OCR":
        ocr_conf = spec.get("ocr_confidence")
        if isinstance(ocr_conf, (int, float)):
            if ocr_conf >= 88:
                weight += 8
            elif ocr_conf >= 75:
                weight += 3
            elif ocr_conf < 65:
                weight -= 12

    # Dacă sursa inițială avea încredere Scăzută, scădem puțin
    init_conf = _strip_accents(str(spec.get("confidence", "")).lower())
    if init_conf == "scazuta":
        weight -= 8

    return max(20, min(96, weight))


def _normalize_text_value(value: str) -> str:
    low = _strip_accents(str(value or "").strip().lower())
    low = re.sub(r"\s+", " ", low)
    low = low.replace("×", "x")
    low = low.strip(".,;:* ")
    return low


def _parse_numeric_unit(value: str) -> tuple[float, str] | None:
    cleaned = _strip_accents(str(value or "").strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip("*;,.")
    m = NUM_UNIT_RE.match(cleaned)
    if not m:
        return None
    num_str = m.group(1).replace(",", ".")
    unit_raw = re.sub(r"\s+", "", m.group(2).lower())
    # Restaurăm spațiul doar în `100 cycles` / `100 cicluri`
    unit_raw = unit_raw.replace("100cycles", "100 cycles")
    unit_raw = unit_raw.replace("100cycle", "100 cycle")
    unit_raw = unit_raw.replace("100cicluri", "100 cicluri")

    conv = UNIT_CONVERSION.get(unit_raw)
    if not conv:
        return None
    base_unit, factor = conv
    try:
        return float(num_str) * factor, base_unit
    except ValueError:
        return None


def _compare_values(a: dict[str, Any], b: dict[str, Any]) -> str:
    """
    Compară două valori pentru aceeași specificație.
    Returnează: 'MATCH' | 'OCR_CONFUSION' | 'CONFLICT'.
    """
    val_a = str(a.get("value", ""))
    val_b = str(b.get("value", ""))

    norm_a = _normalize_text_value(val_a)
    norm_b = _normalize_text_value(val_b)

    if norm_a == norm_b:
        return "MATCH"

    # Comparare numerică cu conversie de unități (ex: 3.65 kW vs 3650 W)
    num_a = _parse_numeric_unit(val_a)
    num_b = _parse_numeric_unit(val_b)
    if num_a and num_b and num_a[1] == num_b[1]:
        ref = max(abs(num_a[0]), abs(num_b[0]), 1e-9)
        if abs(num_a[0] - num_b[0]) / ref <= 0.01:
            return "MATCH"
        return "CONFLICT"

    # Comparare de coduri/texte când cel puțin una din surse este OCR
    involves_ocr = _source_group(str(a.get("source", ""))) == "OCR" or (
        _source_group(str(b.get("source", ""))) == "OCR"
    )
    if involves_ocr and len(norm_a) >= 4 and len(norm_b) >= 4:
        compact_a = re.sub(r"[\s_-]+", "", norm_a)
        compact_b = re.sub(r"[\s_-]+", "", norm_b)
        skel_a = compact_a.translate(OCR_CONFUSION_MAP)
        skel_b = compact_b.translate(OCR_CONFUSION_MAP)
        sim = SequenceMatcher(None, compact_a, compact_b).ratio()
        if skel_a == skel_b or sim >= 0.85:
            return "OCR_CONFUSION"

    return "CONFLICT"


def _score_to_label(score: int) -> str:
    if score >= 80:
        return "Ridicată"
    if score >= 55:
        return "Medie"
    return "Scăzută"


def _pick_display_name(candidates: list[dict[str, Any]]) -> str:
    """Preferă numele curat (fără sufixul '(OCR)') și de la sursa cu pondere mai mare."""
    ordered = sorted(
        candidates,
        key=lambda sp: (
            "(ocr)" in str(sp.get("name", "")).lower(),
            -_source_weight(sp),
        ),
    )
    return str(ordered[0].get("name", "")).strip()


def _reconcile_group(entries: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """
    Reconciliază toate înregistrările asociate aceleiași chei canonice.
    Returnează: (specificație_finală, tip_rezultat: 'single'|'confirmed'|'ocr_confusion'|'conflict').
    """
    # Sortăm descrescător după autoritatea sursei
    ranked = sorted(entries, key=_source_weight, reverse=True)
    primary = dict(ranked[0])
    base_score = _source_weight(primary)

    all_sources = list(dict.fromkeys(str(e.get("source", "HTML")) for e in ranked))
    primary_name = _pick_display_name(ranked)
    primary_cat = str(primary.get("category", "Specificații tehnice"))

    if len(ranked) == 1:
        label = _score_to_label(base_score)
        status = "Sursă unică" if base_score >= 65 else "Necesită verificare"
        out = {
            **primary,
            "category": primary_cat,
            "name": primary_name,
            "source": primary.get("source", "HTML"),
            "confidence": label,
            "confidence_score": base_score,
            "status": status,
            "sources": all_sources,
            "alternatives": [],
            "conflict_details": "",
        }
        return out, "single"

    primary_group = _source_group(str(primary.get("source", "")))
    confirming_groups = {primary_group}
    ocr_confusions: list[str] = []
    real_conflicts: list[str] = []
    alternatives: list[dict[str, str]] = []
    seen_alt: set[tuple[str, str]] = set()

    for other in ranked[1:]:
        rel = _compare_values(primary, other)
        other_src = str(other.get("source", "HTML"))
        other_val = str(other.get("value", "")).strip()
        other_grp = _source_group(other_src)

        if rel == "MATCH":
            confirming_groups.add(other_grp)
            continue

        alt_key = (other_src.lower(), other_val.lower())
        if alt_key not in seen_alt:
            seen_alt.add(alt_key)
            alternatives.append({"source": other_src, "value": other_val, "relation": rel})

        if rel == "OCR_CONFUSION":
            ocr_confusions.append(f"{other_src}: '{other_val}'")
        else:
            real_conflicts.append(f"{other_src}: '{other_val}'")

    score = base_score
    if len(confirming_groups) >= 2:
        score += min(12, 8 + (len(confirming_groups) - 2) * 4)

    if real_conflicts:
        score -= 20 if primary_group != "OCR" else 25
        score = max(25, min(99, score))
        status = "Contradicție"
        parts = [f"Valoare păstrată ({primary.get('source')}): '{primary.get('value')}'"]
        parts.append("Alternative contradictorii: " + "; ".join(real_conflicts))
        if ocr_confusions:
            parts.append("Diferențe probabile OCR: " + "; ".join(ocr_confusions))
        conflict_details = " | ".join(parts)
        outcome = "conflict"
    elif ocr_confusions:
        # Păstrăm scor bun dacă valoarea principală vine din HTML/JSON-LD, doar semnalăm diferența OCR
        if primary_group == "OCR":
            score = max(45, score - 8)
        score = max(30, min(99, score))
        status = "Posibilă eroare OCR (verificat)"
        conflict_details = (
            f"Păstrat {primary.get('source')}: '{primary.get('value')}' | "
            f"Variantă apropiată OCR: {'; '.join(ocr_confusions)}"
        )
        outcome = "ocr_confusion"
    elif len(confirming_groups) >= 2:
        score = max(30, min(99, score))
        status = "Confirmat (multi-sursă)"
        conflict_details = ""
        outcome = "confirmed"
    else:
        score = max(30, min(99, score))
        status = "Sursă unică" if score >= 65 else "Necesită verificare"
        conflict_details = ""
        outcome = "single"

    # Pentru sursele confirmate arătăm toate sursele care susțin valoarea păstrată
    matching_sources = [str(primary.get("source", "HTML"))]
    for other in ranked[1:]:
        if _compare_values(primary, other) == "MATCH":
            s_name = str(other.get("source", "HTML"))
            if s_name not in matching_sources:
                matching_sources.append(s_name)

    out = {
        **primary,
        "category": primary_cat,
        "name": primary_name,
        "source": " + ".join(matching_sources),
        "confidence": _score_to_label(score),
        "confidence_score": score,
        "status": status,
        "sources": all_sources,
        "alternatives": alternatives,
        "conflict_details": conflict_details,
    }
    return out, outcome


def score_and_merge_specifications(
    html_specs: list[dict[str, Any]],
    extra_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Combină specificațiile din HTML/JSON-LD cu cele extrase prin OCR/NLP,
    detectează confirmările și contradicțiile și calculează scorul de încredere.
    """
    combined = list(html_specs or []) + list(extra_specs or [])
    grouped: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []

    for sp in combined:
        name = str(sp.get("name", "")).strip()
        value = str(sp.get("value", "")).strip()
        if not name or not value:
            continue

        c_key = _canonical_key(name)
        if c_key in MULTI_VALUE_KEYS:
            # Păstrăm distinct fiecare cotă/dimensiune (ex: 595 mm vs 564 mm)
            bucket_key = f"{c_key}::{_normalize_text_value(value)}"
        else:
            bucket_key = c_key

        if bucket_key not in grouped:
            grouped[bucket_key] = []
            group_order.append(bucket_key)
        grouped[bucket_key].append(sp)

    merged_specs: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    ocr_discrepancies: list[dict[str, Any]] = []
    counts = {
        "confirmed": 0,
        "single": 0,
        "ocr_confusion": 0,
        "conflict": 0,
    }

    for b_key in group_order:
        final_spec, outcome = _reconcile_group(grouped[b_key])
        merged_specs.append(final_spec)
        counts[outcome] += 1
        if outcome == "conflict":
            conflicts.append(final_spec)
        elif outcome == "ocr_confusion":
            ocr_discrepancies.append(final_spec)

    avg_score = (
        round(sum(s["confidence_score"] for s in merged_specs) / len(merged_specs), 1)
        if merged_specs
        else 0.0
    )

    return {
        "specs": merged_specs,
        "summary": {
            "input_total": len(combined),
            "unique_total": len(merged_specs),
            "confirmed_multi_source": counts["confirmed"],
            "single_source": counts["single"],
            "ocr_discrepancies": counts["ocr_confusion"],
            "conflicts": counts["conflict"],
            "average_confidence_score": avg_score,
        },
        "conflicts": conflicts,
        "ocr_discrepancies": ocr_discrepancies,
    }


def _run_self_test() -> None:
    html_sample = [
        {"category": "General", "name": "Brand", "value": "Whirlpool", "source": "JSON-LD", "confidence": "Ridicată"},
        {"category": "General", "name": "Model", "value": "WOI5S8PM2SEA", "source": "HTML Table", "confidence": "Ridicată"},
        {"category": "Specificații tehnice", "name": "Capacitate", "value": "73 L", "source": "HTML Table", "confidence": "Ridicată"},
        {"category": "Etichetă energetică", "name": "Consum energie", "value": "0,87 kWh/ciclu", "source": "HTML Table", "confidence": "Ridicată"},
        {"category": "Specificații tehnice", "name": "Putere maximă", "value": "3.65 kW", "source": "HTML Table", "confidence": "Ridicată"},
    ]
    ocr_and_nlp_sample = [
        {"category": "General", "name": "Brand", "value": "WHIRLPOOL", "source": "OCR", "confidence": "Ridicată", "ocr_confidence": 79.1},
        {"category": "General", "name": "Model (OCR)", "value": "WOISS8PM2SEA", "source": "OCR", "confidence": "Medie", "ocr_confidence": 79.1},
        {"category": "Etichetă energetică", "name": "Consum energie", "value": "0.87 kWh/cycle", "source": "OCR", "confidence": "Medie", "ocr_confidence": 79.1},
        {"category": "Specificații tehnice", "name": "Putere", "value": "3650 W", "source": "OCR", "confidence": "Medie", "ocr_confidence": 91.3},
        {"category": "Etichetă energetică", "name": "Regulament UE", "value": "65/2014", "source": "OCR", "confidence": "Medie", "ocr_confidence": 79.1},
        {"category": "Dimensiuni", "name": "Cotă / Dimensiune", "value": "595 mm", "source": "OCR", "confidence": "Medie", "ocr_confidence": 91.3},
        {"category": "Dimensiuni", "name": "Cotă / Dimensiune", "value": "564 mm", "source": "OCR", "confidence": "Medie", "ocr_confidence": 85.0},
        {"category": "Specificații tehnice", "name": "Capacitate", "value": "65 L", "source": "Descriere (NLP)", "confidence": "Medie"},
    ]

    result = score_and_merge_specifications(html_sample, ocr_and_nlp_sample)
    print("[OK] confidence_scorer self-test:")
    print("SUMMARY:", json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print("\nSPECS:")
    for s in result["specs"]:
        line = (
            f"  - {s['name']}: {s['value']} | {s['source']} | "
            f"{s['confidence']} ({s['confidence_score']}) | {s['status']}"
        )
        if s["conflict_details"]:
            line += f"\n      -> {s['conflict_details']}"
        print(line)


if __name__ == "__main__":
    _run_self_test()