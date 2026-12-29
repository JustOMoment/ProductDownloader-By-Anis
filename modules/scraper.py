import time
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "ro-RO,ro;q=0.9,en-US;q=0.8,en;q=0.7",
}

TRACKING_PARAMS = {
    "ref",
    "provider",
    "recid",
    "scenario_id",
    "meta_scenario_id",
    "aid",
    "fbclid",
    "gclid",
}

FORBIDDEN_CLICK_TEXT = (
    "produse",
    "brand",
    "recenzii",
    "review",
    "categorie",
    "cumpără",
    "cumpara",
    "adaugă",
    "adauga",
)


def clean_url(url: str) -> str:
    """Elimină ancora #... și parametrii de tracking (păstrând restul URL-ului intact)."""
    parsed = urlparse(url.strip())
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    return urlunparse(parsed._replace(query=urlencode(kept_params), fragment=""))


def _base_path(url: str) -> str:
    """Returnează URL-ul fără query string, ancoră și slash final (pentru compararea paginii)."""
    return url.split("#")[0].split("?")[0].rstrip("/")


def is_valid_url(url: str) -> bool:
    """Verifică dacă URL-ul are schemă http/https și un domeniu valid."""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def check_robots_txt(url: str, user_agent: str = "*") -> bool:
    """
    Verifică robots.txt pentru URL-ul dat.
    Returnează True dacă accesul este permis sau dacă robots.txt nu este disponibil.
    """
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        resp = requests.get(robots_url, headers=DEFAULT_HEADERS, timeout=5)
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
            return rp.can_fetch(user_agent, url)
    except Exception:
        pass
    return True


def fetch_with_requests(url: str, timeout: int = 15) -> str | None:
    """Metoda 1 (rapidă): Descarcă HTML-ul static folosind Requests."""
    try:
        response = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"
        if len(response.text) > 1000:
            return response.text
        return None
    except requests.RequestException:
        return None


def _is_safe_inpage_element(el, current_url: str) -> bool:
    """
    Permite click DOAR pe elemente care rămân pe aceeași pagină (extind secțiuni / tab-uri).
    Blochează linkurile care navighează către /brands/, categorii, header/footer etc.
    """
    try:
        info = el.evaluate(
            """e => {
                const tag = e.tagName.toLowerCase();
                const type = (e.getAttribute('type') || '').toLowerCase();
                const text = (e.innerText || e.textContent || '').trim().toLowerCase();
                const inChrome = !!e.closest('header, footer');
                const selfHref = e.getAttribute('href');
                const parentLink = e.closest('a[href]');
                const href = selfHref !== null ? selfHref : (parentLink ? parentLink.getAttribute('href') : null);
                return { tag, type, text, inChrome, href };
            }"""
        )

        if info.get("inChrome"):
            return False

        text = info.get("text", "")
        if any(bad in text for bad in FORBIDDEN_CLICK_TEXT):
            return False

        tag = info.get("tag", "")
        if tag == "button" and info.get("type") == "submit":
            return False

        href = info.get("href")
        if href is None:
            return tag == "button"

        href_str = href.strip()
        if not href_str or href_str.startswith("#") or href_str.lower().startswith("javascript:"):
            return True

        resolved = _base_path(urljoin(current_url, href_str))
        return resolved == _base_path(current_url)
    except Exception:
        return False


def _expand_common_spec_sections(page) -> None:
    """Încearcă să extindă secțiunile de specificații fără a părăsi pagina produsului."""
    keywords = [
        "Vezi toate specificațiile",
        "Vezi toate specificatiile",
        "Vezi mai multe specificații",
        "Vezi mai multe specificatii",
        "Toate specificațiile",
        "Toate specificatiile",
        "Specificații tehnice",
        "Specificatii tehnice",
        "Detalii tehnice",
        "Specificații",
        "Specificatii",
        "Caracteristici",
        "All specifications",
        "Full specifications",
        "Specifications",
        "Show more specs",
    ]
    initial_base = _base_path(page.url)

    for kw in keywords:
        try:
            locator = page.locator(f"button:has-text('{kw}'), a:has-text('{kw}')")
            count = min(locator.count(), 3)
            for i in range(count):
                btn = locator.nth(i)
                if not btn.is_visible():
                    continue
                if not _is_safe_inpage_element(btn, page.url):
                    continue

                btn.click(timeout=1500)
                page.wait_for_timeout(400)

                # Plasă de siguranță: dacă totuși s-a navigat pe altă pagină, revenim imediat
                if _base_path(page.url) != initial_base:
                    print(f"[INFO] Click pe '{kw}' a navigat către {page.url} — revin la produs...")
                    page.go_back(wait_until="domcontentloaded", timeout=15000)
                    page.wait_for_timeout(800)
                    return
        except Exception:
            continue


def _auto_scroll_page(page, max_steps: int = 6) -> None:
    """Face scroll treptat pentru a declanșa încărcarea imaginilor lazy-load."""
    try:
        for _ in range(max_steps):
            page.evaluate("window.scrollBy(0, window.innerHeight * 0.85)")
            page.wait_for_timeout(450)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(400)
    except Exception:
        pass


def fetch_with_playwright(url: str, timeout_ms: int = 30000) -> str | None:
    """
    Metoda 2 (dinamică): Lansează Chromium cu opțiuni compatibile HTTP/1.1
    (păstrând compatibilitatea confirmată cu Altex) și rămâne strict pe pagina produsului.
    """
    html_content = None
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
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=10000)
            except PlaywrightTimeoutError:
                pass

            time.sleep(1.5)
            after_goto_url = page.url
            print(f"[INFO] URL după încărcare: {after_goto_url}")

            if _base_path(after_goto_url) != _base_path(url):
                print(f"[AVERTISMENT] Site-ul a redirecționat pagina către: {after_goto_url}")

            _auto_scroll_page(page)
            _expand_common_spec_sections(page)

            final_url = page.url
            print(f"[INFO] URL final înainte de extragere: {final_url}")

            html_content = page.content()
        except Exception as exc:
            print(f"[AVERTISMENT] Playwright a întâmpinat o eroare: {exc}")
        finally:
            context.close()
            browser.close()

    return html_content


def fetch_page(url: str, force_playwright: bool = True) -> tuple[str | None, str]:
    """
    Funcția principală de accesare a paginii produsului.
    Returnează tuple: (html_content, metoda_folosita).
    """
    if not is_valid_url(url):
        raise ValueError("URL invalid. Asigură-te că începe cu http:// sau https://")

    target_url = clean_url(url)
    if not check_robots_txt(target_url):
        print("[AVERTISMENT] robots.txt restricționează accesul automat pe acest URL.")

    html = None
    method = "none"

    if force_playwright:
        print("Launching Chromium...")
        html = fetch_with_playwright(target_url)
        if html:
            method = "playwright"

    if not html:
        print("Analyzing static HTML (Requests fallback)...")
        html = fetch_with_requests(target_url)
        if html:
            method = "requests"

    return html, method