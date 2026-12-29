import json
import re
import unicodedata
from typing import Any

from bs4 import BeautifulSoup

NON_SPEC_ATTR_RE = re.compile(
    r"\b(banci|financing|installments?|instalments?|leasing|credit[-_ ]?(?:calculator|table|options?)|rate[-_ ]?(?:banci|credit|lunare|card))\b",
    re.IGNORECASE,
)

NON_SPEC_HEADING_RE = re.compile(
    r"\b(banci|plata\s+in\s+rate|rate\s+fara\s+dobanda|finantare|creditare|leasing|calculator\s+rate)\b",
    re.IGNORECASE,
)

FINANCING_CONTENT_SIGNALS = (
    "dae",
    "dobanda",
    "rata lunara",
    "rate fara dobanda",
    "numar rate",
    "nr. rate",
    "nr rate",
    "valoare totala de plata",
    "valoare credit",
    "cost total credit",
    "card avantaj",
    "star bt",
    "brd finance",
    "bt direct",
    "tbi bank",
    "credex",
    "banca transilvania",
    "garanti bbva",
    "alpha bank",
    "cec bank",
    "raiffeisen",
    "unicredit",
    "ing bank",
    "one credit",
)


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _is_non_spec_table(table: Any, heading: str) -> bool:
    """Detectează tabelele de finanțare/bănci/rate (ex. tabelul 'banci' de pe Flanco)."""
    heading_norm = _strip_accents(heading or "").lower()
    if heading_norm and NON_SPEC_HEADING_RE.search(heading_norm):
        return True

    # Verifică atributele tabelului și ale până la 3 containere părinte
    nodes_to_check = [table] + list(table.parents)[:3]
    for node in nodes_to_check:
        if not getattr(node, "attrs", None):
            continue
        node_id = str(node.get("id", ""))
        raw_classes = node.get("class", [])
        node_class = " ".join(raw_classes) if isinstance(raw_classes, list) else str(raw_classes)
        attr_blob = _strip_accents(f"{node_id} {node_class}").lower()
        if attr_blob.strip() and NON_SPEC_ATTR_RE.search(attr_blob):
            return True

    # Verifică textul efectiv al tabelului (prag de cel puțin 2 semnale financiare)
    sample_text = _strip_accents(table.get_text(" ", strip=True)[:2500]).lower()
    hits = sum(1 for sig in FINANCING_CONTENT_SIGNALS if sig in sample_text)
    if hits >= 2:
        return True

    # Caz specific: antet explicit cu "Banca" + încă un termen de rate
    headers_text = _strip_accents(
        " ".join(th.get_text(" ", strip=True) for th in table.find_all("th"))
    ).lower()
    if "banca" in headers_text and ("rate" in sample_text or "credit" in sample_text or "card" in sample_text):
        return True

    return False


def _add_spec(
    specs: list[dict[str, str]],
    seen: set[tuple[str, str]],
    category: str,
    name: str,
    value: str,
    source: str,
    confidence: str = "Ridicată",
) -> bool:
    cat = _clean_text(category) or "General"
    spec_name = _clean_text(name).rstrip(":")
    spec_val = _clean_text(value)

    if not spec_name or not spec_val:
        return False
    if len(spec_name) > 120 or len(spec_val) > 2000:
        return False

    key = (spec_name.lower(), spec_val.lower())
    if key in seen:
        return False

    seen.add(key)
    specs.append(
        {
            "category": cat,
            "name": spec_name,
            "value": spec_val,
            "source": source,
            "confidence": confidence,
        }
    )
    return True


def _extract_json_ld_product(soup: BeautifulSoup) -> dict[str, Any]:
    found: dict[str, Any] = {}

    def _walk(obj: Any):
        nonlocal found
        if found:
            return
        if isinstance(obj, dict):
            if "product" in str(obj.get("@type", "")).lower():
                found = obj
                return
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            _walk(json.loads(raw.strip()))
            if found:
                break
        except (json.JSONDecodeError, TypeError):
            continue
    return found


def _extract_from_json_ld(soup: BeautifulSoup, specs: list[dict], seen: set) -> tuple[str, int]:
    before = len(specs)
    product = _extract_json_ld_product(soup)
    if not product:
        return "", 0

    name = _clean_text(product.get("name"))
    if name:
        _add_spec(specs, seen, "General", "Nume produs", name, "JSON-LD", "Ridicată")

    brand = product.get("brand")
    if isinstance(brand, dict):
        brand = brand.get("name")
    if brand:
        _add_spec(specs, seen, "General", "Brand", str(brand), "JSON-LD", "Ridicată")

    for field, label in [
        ("model", "Model"), ("sku", "SKU"), ("mpn", "Cod produs (MPN)"),
        ("gtin13", "EAN / GTIN-13"), ("gtin12", "UPC / GTIN-12"),
        ("gtin", "GTIN"), ("color", "Culoare"), ("material", "Material"),
    ]:
        val = product.get(field)
        if isinstance(val, (str, int, float)):
            _add_spec(specs, seen, "General", label, str(val), "JSON-LD", "Ridicată")

    offers = product.get("offers")
    offer_obj = offers[0] if isinstance(offers, list) and offers else offers
    if isinstance(offer_obj, dict):
        price = offer_obj.get("price")
        currency = offer_obj.get("priceCurrency", "")
        if price is not None and str(price).strip():
            _add_spec(specs, seen, "General", "Preț", f"{price} {currency}".strip(), "JSON-LD", "Ridicată")
        avail = str(offer_obj.get("availability", ""))
        if avail:
            _add_spec(specs, seen, "General", "Disponibilitate", avail.split("/")[-1], "JSON-LD", "Ridicată")

    desc = product.get("description")
    if isinstance(desc, str) and len(desc.strip()) > 10:
        _add_spec(specs, seen, "General", "Descriere", desc, "JSON-LD", "Medie")

    additional = product.get("additionalProperty")
    if isinstance(additional, list):
        for prop in additional:
            if isinstance(prop, dict):
                p_name = prop.get("name")
                p_val = prop.get("value")
                p_unit = prop.get("unitText", "")
                if p_name and p_val is not None:
                    _add_spec(specs, seen, "Specificații tehnice", str(p_name), f"{p_val} {p_unit}".strip(), "JSON-LD", "Ridicată")

    return name, len(specs) - before


def _extract_from_tables(soup: BeautifulSoup, specs: list[dict], seen: set) -> tuple[int, int]:
    before = len(specs)
    skipped_tables = 0
    for table in soup.find_all("table"):
        current_category = "Specificații tehnice"
        caption = table.find("caption")
        heading_candidate = _clean_text(caption.get_text()) if caption else ""
        if not heading_candidate:
            prev = table.find_previous(["h2", "h3", "h4"])
            if prev:
                heading_candidate = _clean_text(prev.get_text())

        if _is_non_spec_table(table, heading_candidate):
            skipped_tables += 1
            continue

        if heading_candidate and 2 < len(heading_candidate) < 60:
            current_category = heading_candidate

        for row in table.find_all("tr"):
            cells = row.find_all(["th", "td"])
            if len(cells) == 1:
                header_text = _clean_text(cells[0].get_text())
                if header_text and 2 < len(header_text) < 60:
                    current_category = header_text
            elif len(cells) >= 2:
                spec_name = _clean_text(cells[0].get_text())
                spec_val = _clean_text(cells[1].get_text())
                if spec_name and spec_val and spec_name.lower() != spec_val.lower():
                    _add_spec(specs, seen, current_category, spec_name, spec_val, "HTML Table", "Ridicată")
    return len(specs) - before, skipped_tables


def _extract_from_dl_lists(soup: BeautifulSoup, specs: list[dict], seen: set) -> int:
    before = len(specs)
    for dl in soup.find_all("dl"):
        category = "Specificații tehnice"
        prev = dl.find_previous(["h2", "h3", "h4"])
        if prev:
            heading = _clean_text(prev.get_text())
            if heading and 2 < len(heading) < 60:
                category = heading
        for dt, dd in zip(dl.find_all("dt"), dl.find_all("dd")):
            _add_spec(specs, seen, category, _clean_text(dt.get_text()), _clean_text(dd.get_text()), "HTML List", "Ridicată")
    return len(specs) - before


def _extract_from_div_spec_sections(soup: BeautifulSoup, specs: list[dict], seen: set) -> int:
    """Extrage specificațiile din containere <div> / <ul> (util pentru eMAG și site-uri moderne)."""
    before = len(specs)
    for container in soup.find_all(["div", "section"], class_=re.compile(r"(specif|characteristics|product-attributes)", re.I)):
        category = "Specificații tehnice"
        prev = container.find_previous(["h2", "h3", "h4"])
        if prev:
            heading = _clean_text(prev.get_text())
            if heading and 2 < len(heading) < 60:
                category = heading
        for li in container.find_all("li"):
            text = _clean_text(li.get_text())
            if ":" in text:
                parts = text.split(":", 1)
                _add_spec(specs, seen, category, parts[0], parts[1], "HTML Section", "Medie")
    return len(specs) - before


def _extract_product_name_fallback(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1 and _clean_text(h1.get_text()):
        return _clean_text(h1.get_text())
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        return _clean_text(og_title["content"])
    if soup.title and soup.title.string:
        return _clean_text(soup.title.string)
    return "Product"


def extract_specifications_with_report(html: str) -> tuple[str, list[dict[str, str]], dict[str, int]]:
    soup = BeautifulSoup(html, "lxml")
    specs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    product_name, json_count = _extract_from_json_ld(soup, specs, seen)

    html_fallback_count = 0
    if not product_name:
        product_name = _extract_product_name_fallback(soup)
        if product_name and _add_spec(specs, seen, "General", "Nume produs", product_name, "HTML", "Ridicată"):
            html_fallback_count += 1

    t_count, skipped_tables = _extract_from_tables(soup, specs, seen)
    dl_count = _extract_from_dl_lists(soup, specs, seen)
    div_count = _extract_from_div_spec_sections(soup, specs, seen)

    report = {
        "html_found": html_fallback_count + t_count + dl_count + div_count,
        "json_found": json_count,
        "js_found": 0,
        "skipped_tables": skipped_tables,
        "total_unique": len(specs),
    }
    return product_name, specs, report


def extract_specifications(html: str) -> tuple[str, list[dict[str, str]]]:
    name, specs, _ = extract_specifications_with_report(html)
    return name, specs