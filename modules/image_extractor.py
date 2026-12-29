import json
import re
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

IGNORE_KEYWORDS = (
    "logo", "icon", "sprite", "badge", "flag", "payment", "visa",
    "mastercard", "paypal", "banner", "avatar", "placeholder",
    "spinner", "loading", "social", "facebook", "instagram",
    "youtube", "tiktok", "newsletter", "stars", "rating", "cookie", "trust",
)

RECOMMENDATION_SELECTORS = (
    "related", "recommend", "upsell", "cross-sell", "also-bought",
    "recently-viewed", "similar", "card-item", "product-card",
    "js-product-card", "page-footer", "page-header",
)

GALLERY_SELECTORS = (
    "product-gallery", "product-gallery-outer", "product-gallery-thumbs",
    "thumbnail-wrapper", "ph-gallery", "product-photos", "product-images",
    "gallery-main", "main-image", "image-gallery", "main-img-pro",
    "my-gallery", "swiper-wrapper", "slick-track", "fotorama", "pswp",
    "product-media",
)

IMAGE_EXT_PATTERN = re.compile(r"\.(jpg|jpeg|png|webp|avif)(\?|$)", re.IGNORECASE)
EMAG_PRODUCT_PREFIX_PATTERN = re.compile(
    r"(https?://s\d+emagst\.akamaized\.net/products/\d+/\d+/images/)",
    re.IGNORECASE,
)
CF_IMAGE_PROXY_PATTERN = re.compile(
    r"^(https?://[^/]+)/cdn-cgi/image/[^/]+/(.+)$",
    re.IGNORECASE,
)
MAGENTO_CACHE_PATTERN = re.compile(
    r"/media/catalog/product/cache/[a-f0-9]{32}/",
    re.IGNORECASE,
)


def _unwrap_cloudflare_image(url: str) -> str:
    """Extrage URL-ul original al imaginii dintr-un link proxy /cdn-cgi/image/.../"""
    m = CF_IMAGE_PROXY_PATTERN.match(url)
    if not m:
        return url
    origin, inner = m.group(1), m.group(2)
    if inner.lower().startswith(("http://", "https://")):
        return inner
    return f"{origin}/{inner.lstrip('/')}"


def _normalize_url(raw_url: str, base_url: str) -> str | None:
    if not raw_url:
        return None
    raw_url = raw_url.strip().replace("\\/", "/").replace("\\u002F", "/")
    if raw_url.startswith("data:") or raw_url.startswith("javascript:"):
        return None
    clean_base = base_url.split("#")[0]
    full_url = urljoin(clean_base, raw_url)
    full_url = _unwrap_cloudflare_image(full_url)
    parsed = urlparse(full_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return urlunparse(parsed._replace(fragment=""))


def _is_irrelevant_url(url: str) -> bool:
    lower = url.lower()
    if ".svg" in lower or ".gif" in lower:
        return True
    return any(kw in lower for kw in IGNORE_KEYWORDS)


def _upgrade_thumbnail_url(url: str) -> str:
    url = _unwrap_cloudflare_image(url)
    if "media-amazon.com" in url or "ssl-images-amazon.com" in url:
        url = re.sub(r"\._[A-Z0-9,_]+_\.", ".", url)
    if "emagst" in url and "?" in url:
        base_part = url.split("?")[0]
        if IMAGE_EXT_PATTERN.search(base_part):
            url = base_part
    return url


def _pick_best_from_srcset(srcset: str) -> str | None:
    if not srcset:
        return None
    candidates = []
    for part in srcset.split(","):
        tokens = part.strip().split()
        if not tokens:
            continue
        url = tokens[0]
        score = 0
        if len(tokens) > 1:
            m = re.match(r"(\d+(?:\.\d+)?)([wx])", tokens[1].lower())
            if m:
                val = float(m.group(1))
                score = int(val * 1000) if m.group(2) == "x" else int(val)
        candidates.append((score, url))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _is_inside_ignored_container(tag) -> bool:
    for parent in tag.parents:
        if not getattr(parent, "name", None):
            continue
        if parent.name in ("footer", "header", "nav"):
            return True
        combined = f"{' '.join(parent.get('class', []))} {parent.get('id', '')}".lower()
        if any(sel in combined for sel in RECOMMENDATION_SELECTORS):
            return True
    return False


def _extract_from_json_ld(soup: BeautifulSoup, base_url: str) -> list[str]:
    urls: list[str] = []

    def _collect(field):
        if isinstance(field, str):
            norm = _normalize_url(field, base_url)
            if norm:
                urls.append(norm)
        elif isinstance(field, list):
            for item in field:
                _collect(item)
        elif isinstance(field, dict):
            for key in ("url", "contentUrl"):
                if isinstance(field.get(key), str):
                    norm = _normalize_url(field[key], base_url)
                    if norm:
                        urls.append(norm)

    def _walk(obj):
        if isinstance(obj, dict):
            obj_type = str(obj.get("@type", "")).lower()
            if "product" in obj_type:
                _collect(obj.get("image"))
            elif "imageobject" in obj_type:
                for key in ("contentUrl", "url"):
                    if key in obj:
                        _collect(obj[key])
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
        except (json.JSONDecodeError, TypeError):
            continue
    return urls


def _extract_from_meta(soup: BeautifulSoup, base_url: str) -> list[str]:
    urls: list[str] = []
    for attr, val in (
        ("property", "og:image"),
        ("property", "og:image:secure_url"),
        ("name", "twitter:image"),
    ):
        for tag in soup.find_all("meta", attrs={attr: val}):
            norm = _normalize_url(tag.get("content"), base_url)
            if norm:
                urls.append(norm)
    return urls


def _extract_from_container(container, base_url: str) -> list[str]:
    urls: list[str] = []
    lazy_attrs = (
        "data-full-src", "data-original", "data-zoom-image", "data-large",
        "data-big", "data-href", "data-lazy-src", "data-src", "data-image", "src",
    )

    for a in container.find_all("a", href=True):
        if _is_inside_ignored_container(a):
            continue
        href = a.get("href", "")
        if IMAGE_EXT_PATTERN.search(href):
            norm = _normalize_url(href, base_url)
            if norm:
                urls.append(norm)

    for source in container.find_all("source"):
        if _is_inside_ignored_container(source):
            continue
        for ss_attr in ("data-srcset", "srcset"):
            best = _pick_best_from_srcset(source.get(ss_attr))
            if best:
                norm = _normalize_url(best, base_url)
                if norm:
                    urls.append(norm)

    for img in container.find_all("img"):
        if _is_inside_ignored_container(img):
            continue
        candidate = None
        for ss_attr in ("data-srcset", "srcset"):
            best = _pick_best_from_srcset(img.get(ss_attr))
            if best:
                candidate = best
                break
        if not candidate:
            for attr in lazy_attrs:
                val = img.get(attr)
                if val and isinstance(val, str):
                    candidate = val
                    break
        if candidate:
            norm = _normalize_url(candidate, base_url)
            if norm:
                urls.append(norm)

    return urls


def _extract_emag_js_images(html: str, primary_urls: list[str]) -> list[str]:
    product_prefix = None
    for u in primary_urls:
        m = EMAG_PRODUCT_PREFIX_PATTERN.search(_upgrade_thumbnail_url(u))
        if m:
            product_prefix = m.group(1)
            break

    if not product_prefix:
        return []

    unescaped_html = html.replace("\\/", "/").replace("\\u002F", "/")
    pattern = re.compile(
        re.escape(product_prefix) + r"[^\"'\s<>\\?]+\.(?:jpg|jpeg|png|webp)",
        re.IGNORECASE,
    )
    return pattern.findall(unescaped_html)


def _deduplicate_keep_order(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in urls:
        upgraded = _upgrade_thumbnail_url(raw)
        if _is_irrelevant_url(upgraded):
            continue
        parsed = urlparse(upgraded)
        # Cheie canonica pentru Magento: ignora hash-ul cache/<32-hex>/ doar la comparare
        dedupe_path = MAGENTO_CACHE_PATTERN.sub("/media/catalog/product/", parsed.path)
        dedupe_key = f"{parsed.netloc}{dedupe_path}".lower()
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            result.append(upgraded)
    return result


def extract_images_with_report(html: str, base_url: str) -> tuple[list[str], dict[str, int]]:
    clean_base_url = base_url.split("#")[0]
    soup = BeautifulSoup(html, "lxml")

    json_ld_urls = _extract_from_json_ld(soup, clean_base_url)
    meta_urls = _extract_from_meta(soup, clean_base_url)
    primary_urls = json_ld_urls + meta_urls

    js_urls: list[str] = []
    html_urls: list[str] = []

    is_emag = "emag.ro" in clean_base_url.lower()
    if is_emag:
        js_urls = _extract_emag_js_images(html, primary_urls)

    # Prioritate pentru galeria principala PhotoSwipe (#gallery.my-gallery / .main-img-pro.my-gallery)
    main_gallery = soup.select_one("#gallery.my-gallery, .main-img-pro.my-gallery")
    if main_gallery and not _is_inside_ignored_container(main_gallery):
        html_urls.extend(_extract_from_container(main_gallery, clean_base_url))

    if not html_urls:
        for sel in GALLERY_SELECTORS:
            found = soup.find_all(
                lambda tag: tag.name in ("div", "section", "ul")
                and (
                    sel in " ".join(tag.get("class", [])).lower()
                    or sel in str(tag.get("id", "")).lower()
                )
            )
            for container in found:
                if not _is_inside_ignored_container(container):
                    html_urls.extend(_extract_from_container(container, clean_base_url))

    if is_emag and js_urls:
        m = EMAG_PRODUCT_PREFIX_PATTERN.search(_upgrade_thumbnail_url(primary_urls[0])) if primary_urls else None
        prefix = m.group(1) if m else None
        filtered_html = [u for u in html_urls if prefix and prefix in _upgrade_thumbnail_url(u)] if prefix else []
        combined = primary_urls + js_urls + filtered_html
    elif html_urls:
        # Punem galeria produsului inaintea og:image ca sa castige rezolutia mare din <a href>
        combined = html_urls + primary_urls
    else:
        html_urls = _extract_from_container(soup, clean_base_url)
        combined = primary_urls + html_urls

    unique_urls = _deduplicate_keep_order(combined)

    report = {
        "html_found": len(html_urls),
        "js_found": len(js_urls),
        "json_found": len(json_ld_urls),
        "unique_gallery": len(unique_urls),
    }
    return unique_urls, report


def extract_images(html: str, base_url: str) -> list[str]:
    urls, _ = extract_images_with_report(html, base_url)
    return urls