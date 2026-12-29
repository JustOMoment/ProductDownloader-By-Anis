import base64
import hashlib
import re
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from modules.scraper import DEFAULT_HEADERS

RETRYABLE_STATUS_CODES = {401, 403, 406, 429, 500, 502, 503}

JS_FETCH_IMAGE_B64 = """
async (url) => {
    try {
        const resp = await fetch(url, { credentials: 'include' });
        if (!resp.ok) {
            return { ok: false, status: resp.status, b64: '' };
        }
        const blob = await resp.blob();
        return await new Promise((resolve) => {
            const reader = new FileReader();
            reader.onloadend = () => {
                const res = String(reader.result || '');
                const idx = res.indexOf(',');
                resolve({ ok: true, status: resp.status, b64: idx >= 0 ? res.slice(idx + 1) : '' });
            };
            reader.onerror = () => resolve({ ok: false, status: resp.status, b64: '' });
            reader.readAsDataURL(blob);
        });
    } catch (e) {
        return { ok: false, status: 0, b64: '', err: String(e) };
    }
}
"""


def sanitize_filename(name: str, max_length: int = 60) -> str:
    if not name:
        return "Product"
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name)
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    return cleaned[:max_length].strip("_") or "Product"


def _save_image_bytes(
    content: bytes,
    dest: Path,
    counter: int,
    seen_hashes: set[str],
    min_dimension: int,
) -> tuple[Path | None, str]:
    if not content:
        return None, "empty"

    file_hash = hashlib.md5(content).hexdigest()
    if file_hash in seen_hashes:
        return None, "duplicate"

    try:
        with Image.open(BytesIO(content)) as img:
            width, height = img.size
            if width < min_dimension and height < min_dimension:
                return None, f"too_small:{width}x{height}"
            img_format = (img.format or "JPEG").lower()
    except Exception:
        return None, "invalid_image"

    ext = ".jpg" if img_format == "jpeg" else f".{img_format}"
    if ext not in (".jpg", ".png", ".webp", ".avif"):
        ext = ".jpg"

    file_path = dest / f"image_{counter:02d}{ext}"
    with open(file_path, "wb") as f:
        f.write(content)

    seen_hashes.add(file_hash)
    return file_path, f"saved:{width}x{height}"


def _download_failed_with_playwright(
    failed_urls: list[str],
    referer: str,
    dest: Path,
    start_counter: int,
    seen_hashes: set[str],
    min_dimension: int,
) -> list[Path]:
    saved: list[Path] = []
    counter = start_counter
    clean_referer = referer.split("#")[0]

    print(
        f"\n[INFO] Fallback Playwright pentru {len(failed_urls)} imagini blocate de server...",
        flush=True,
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=False,
            args=[
                "--disable-http2",
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
            ],
        )
        context = browser.new_context(
            user_agent=DEFAULT_HEADERS["User-Agent"],
            viewport={"width": 1366, "height": 900},
            locale="ro-RO",
        )
        page = context.new_page()
        try:
            page.goto(clean_referer, wait_until="domcontentloaded", timeout=30000)
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except PlaywrightTimeoutError:
                pass
            page.wait_for_timeout(1200)

            total = len(failed_urls)
            for idx, url in enumerate(failed_urls, start=1):
                print(f"  [PW {idx}/{total}] Fetching: {url[:80]}...", flush=True)
                content: bytes | None = None

                try:
                    res = page.evaluate(JS_FETCH_IMAGE_B64, url)
                    if res and res.get("ok") and res.get("b64"):
                        content = base64.b64decode(res["b64"])
                except Exception:
                    content = None

                if not content:
                    try:
                        api_resp = context.request.get(
                            url,
                            headers={
                                "Referer": clean_referer,
                                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                            },
                            timeout=15000,
                        )
                        if api_resp.ok:
                            content = api_resp.body()
                        else:
                            print(f"     -> Skip (PW HTTP {api_resp.status})", flush=True)
                            continue
                    except Exception as exc:
                        print(f"     -> Eroare PW: {exc}", flush=True)
                        continue

                path, status = _save_image_bytes(content, dest, counter, seen_hashes, min_dimension)
                if path:
                    print(f"     -> OK ({status.split(':', 1)[1]})", flush=True)
                    saved.append(path)
                    counter += 1
                else:
                    print(f"     -> Skip ({status})", flush=True)
        except Exception as exc:
            print(f"[AVERTISMENT] Fallback Playwright a eșuat: {exc}", flush=True)
        finally:
            context.close()
            browser.close()

    return saved


def download_images(
    image_urls: list[str],
    output_dir: str | Path,
    min_dimension: int = 200,
    timeout: int = 8,
    referer: str | None = None,
) -> list[Path]:
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    seen_hashes: set[str] = set()
    retry_urls: list[str] = []
    counter = 1
    total = len(image_urls)

    session = requests.Session()
    headers = dict(DEFAULT_HEADERS)
    headers["Accept"] = "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"
    if referer and referer.startswith("http"):
        headers["Referer"] = referer.split("#")[0]

    for idx, url in enumerate(image_urls, start=1):
        print(f"  [{idx}/{total}] Downloading: {url[:80]}...", flush=True)
        try:
            resp = session.get(url, headers=headers, timeout=timeout)
            if resp.status_code != 200 or not resp.content:
                print(f"     -> Skip (HTTP {resp.status_code})", flush=True)
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    retry_urls.append(url)
                continue

            path, status = _save_image_bytes(resp.content, dest, counter, seen_hashes, min_dimension)
            if path:
                print(f"     -> OK ({status.split(':', 1)[1]})", flush=True)
                saved_paths.append(path)
                counter += 1
            else:
                print(f"     -> Skip ({status})", flush=True)
        except Exception as exc:
            print(f"     -> Eroare: {exc}", flush=True)
            retry_urls.append(url)

    if retry_urls and referer and referer.startswith("http"):
        pw_saved = _download_failed_with_playwright(
            retry_urls,
            referer,
            dest,
            counter,
            seen_hashes,
            min_dimension,
        )
        saved_paths.extend(pw_saved)

    return saved_paths