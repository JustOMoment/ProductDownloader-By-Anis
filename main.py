import json
import re
from pathlib import Path
from typing import Any

from modules.downloader import download_images, sanitize_filename
from modules.excel_exporter import export_specifications_to_excel
from modules.image_extractor import extract_images_with_report
from modules.image_processor import is_ffmpeg_available, process_batch
from modules.ml.confidence_scorer import score_and_merge_specifications
from modules.ml.feedback_manager import (
    IRRELEVANT_IMAGE_LABELS,
    RELEVANT_IMAGE_LABELS,
    get_feedback_stats,
    record_image_feedback,
    record_spec_feedback,
)
from modules.ml.model_trainer import get_training_status, train_relevance_model
from modules.ml.ocr_processor import configure_tesseract, process_images_ocr
from modules.ml.specification_extractor import (
    extract_specs_from_description,
    extract_specs_from_ocr_results,
)
from modules.product_specs import extract_specifications_with_report
from modules.scraper import fetch_page, is_valid_url

BASE_DIR = Path(__file__).resolve().parent
DOWNLOADS_DIR = BASE_DIR / "downloads" / "Original"
OUTPUT_DIR = BASE_DIR / "output"


def print_banner() -> None:
    print("=" * 60)
    print("              PRODUCT DOWNLOADER v2.0 (ML + OCR)")
    print("=" * 60)
    ffmpeg_status = "OK" if is_ffmpeg_available() else "LIPSEȘTE (se va folosi Pillow)"
    ocr_ok, _, ocr_info = configure_tesseract()
    ocr_status = f"OK ({ocr_info})" if ocr_ok else "INDISPONIBIL"

    status = get_training_status()
    fb = status["feedback"]
    model_info = status["model"]
    if model_info["exists"] and model_info["compatible"]:
        ml_model_status = "Model local antrenat (ACTIV)"
    elif model_info["exists"]:
        ml_model_status = "Model local incompatibil (se folosește zero-shot)"
    else:
        ml_model_status = "Zero-shot OpenCLIP (ViT-B-32)"

    print(f"Status FFmpeg:      {ffmpeg_status}")
    print(f"Status Tesseract:   {ocr_status}")
    print(f"Clasificator ML:    {ml_model_status}")
    print(
        f"Feedback salvat:    {fb['images_total']} imagini "
        f"({fb['images_relevant']} rel / {fb['images_irrelevant']} irel), "
        f"{fb['specs_total']} specificații"
    )
    print("Acceptă URL-uri web, fișiere .html locale, 'status', 'train' sau 'exit'.")
    print("=" * 60)
    print()


def _detect_base_url_from_html(html: str, fallback: str) -> str:
    """Extrage URL-ul real al paginii din canonical sau og:url pentru un HTML salvat local."""
    patterns = [
        r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\'](https?://[^"\']+)["\']',
        r'<meta[^>]+property=["\']og:url["\'][^>]+content=["\'](https?://[^"\']+)["\']',
    ]
    for pat in patterns:
        m = re.search(pat, html, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return fallback


def load_source(user_input: str) -> tuple[str | None, str, str]:
    """
    Încarcă sursa fie dintr-un URL web, fie dintr-un fișier .html local.
    Returnează: (html_content, base_url, metoda_folosita).
    """
    cleaned = user_input.strip().strip('"').strip("'")

    local_path = Path(cleaned)
    if local_path.exists() and local_path.is_file():
        print(f"\nReading local HTML file: {local_path}")
        try:
            html = local_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            print(f"[EROARE] Nu s-a putut citi fișierul local: {exc}")
            return None, cleaned, "local-error"

        base_url = _detect_base_url_from_html(html, f"file:///{local_path.as_posix()}")
        return html, base_url, "local-html"

    if not is_valid_url(cleaned):
        print("\n[EROARE] Input invalid. Introdu un URL (http/https), o cale .html, 'status', 'train' sau 'exit'.")
        return None, cleaned, "invalid"

    print("\nAccessing website...")
    try:
        html, method = fetch_page(cleaned, force_playwright=True)
        return html, cleaned, method
    except Exception as exc:
        print(f"[EROARE] Nu s-a putut accesa site-ul: {exc}")
        return None, cleaned, "error"


def _find_spec_value(specs: list[dict[str, Any]], names: tuple[str, ...]) -> str:
    targets = {n.lower() for n in names}
    for sp in specs:
        if str(sp.get("name", "")).strip().lower() in targets:
            val = str(sp.get("value", "")).strip()
            if val:
                return val
    return ""


def process_single_product(user_input: str) -> dict[str, Any] | None:
    html, base_url, method = load_source(user_input)
    if not html:
        if method not in ("invalid", "local-error", "error"):
            print("[EROARE] Site-ul nu a returnat conținut HTML sau este inaccesibil.")
        return None

    print(f"Page loaded via: {method}")
    print(f"Detected base URL: {base_url}")

    product_name, raw_specs, spec_report = extract_specifications_with_report(html)
    folder_name = sanitize_filename(product_name)
    image_urls, img_extract_report = extract_images_with_report(html, base_url)

    product_download_dir = DOWNLOADS_DIR / folder_name
    product_output_dir = OUTPUT_DIR / folder_name
    product_output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_paths = (
        download_images(image_urls, product_download_dir, referer=base_url)
        if image_urls
        else []
    )
    failed_downloads = len(image_urls) - len(downloaded_paths)

    # ---------------------------------------------------------
    # Etapa ML 1: Clasificare imagini cu OpenCLIP (+ model local dacă există)
    # ---------------------------------------------------------
    ml_image_results: list[dict[str, Any]] = []
    paths_to_process = list(downloaded_paths)
    rejected_count = 0

    if downloaded_paths:
        try:
            from modules.ml.image_classifier import classify_images

            ml_image_results = classify_images(
                downloaded_paths,
                product_title=product_name,
            )
            relevant_paths = [
                Path(r["image_path"])
                for r in ml_image_results
                if r.get("is_relevant") and not r.get("error")
            ]
            rejected_count = len(downloaded_paths) - len(relevant_paths)

            if relevant_paths:
                paths_to_process = relevant_paths
            else:
                print(
                    "[AVERTISMENT ML] Toate imaginile au fost marcate ca irelevante; "
                    "păstrez toate pozele descărcate ca măsură de siguranță."
                )
                paths_to_process = list(downloaded_paths)
                rejected_count = 0
        except Exception as exc:
            print(f"[AVERTISMENT ML] Clasificarea imaginilor a eșuat ({exc}). Continui fără filtrare ML.")
            ml_image_results = []
            paths_to_process = list(downloaded_paths)

    # Procesare imagine (FFmpeg / Pillow + padding alb)
    img_results = {"converted": 0, "count_1000": 0, "count_2000": 0, "failed": 0, "details": []}
    if paths_to_process:
        img_results = process_batch(paths_to_process, product_output_dir)

    # ---------------------------------------------------------
    # Etapa ML 2: OCR pe imaginile marcate cu needs_ocr=True
    # ---------------------------------------------------------
    ocr_results: list[dict[str, Any]] = []
    if ml_image_results and any(r.get("needs_ocr") for r in ml_image_results):
        try:
            ocr_results = process_images_ocr(ml_image_results, only_needs_ocr=True)
        except Exception as exc:
            print(f"[AVERTISMENT OCR] Procesarea OCR a eșuat ({exc}).")
            ocr_results = []

    # ---------------------------------------------------------
    # Etapa ML 3: Extragere specificații din OCR și descriere
    # ---------------------------------------------------------
    known_brand = _find_spec_value(raw_specs, ("Brand", "Producător", "Producator", "Manufacturer"))
    description_text = _find_spec_value(raw_specs, ("Descriere", "Description"))

    ocr_specs: list[dict[str, Any]] = []
    unlabeled_by_file: dict[str, list[str]] = {}
    if ocr_results:
        try:
            ocr_extracted = extract_specs_from_ocr_results(
                ocr_results,
                product_title=product_name,
                known_brand=known_brand,
            )
            ocr_specs = ocr_extracted["specs"]
            unlabeled_by_file = ocr_extracted["unlabeled_by_file"]
        except Exception as exc:
            print(f"[AVERTISMENT ML] Extragerea specificațiilor din OCR a eșuat ({exc}).")

    desc_specs: list[dict[str, Any]] = []
    if len(description_text) > 20:
        try:
            desc_specs = extract_specs_from_description(
                description_text,
                product_title=product_name,
                known_brand=known_brand,
            )
        except Exception as exc:
            print(f"[AVERTISMENT ML] Extragerea specificațiilor din descriere a eșuat ({exc}).")

    # ---------------------------------------------------------
    # Etapa ML 4: Reconciliere surse și scor de încredere
    # ---------------------------------------------------------
    final_specs: list[dict[str, Any]] = list(raw_specs)
    ml_summary: dict[str, Any] | None = None
    try:
        reconciled = score_and_merge_specifications(raw_specs, ocr_specs + desc_specs)
        final_specs = reconciled["specs"]
        ml_summary = reconciled["summary"]
    except Exception as exc:
        print(f"[AVERTISMENT ML] Reconcilierea specificațiilor a eșuat ({exc}). Folosesc lista brută.")

    # ---------------------------------------------------------
    # Export Excel (.xlsx)
    # ---------------------------------------------------------
    excel_ok = False
    excel_path = product_output_dir / "Product_Specifications.xlsx"
    if final_specs:
        excel_ok, excel_msg = export_specifications_to_excel(
            specs=final_specs,
            output_path=excel_path,
            source_url=base_url,
            product_name=product_name,
            image_results=ml_image_results or None,
            ocr_results=ocr_results or None,
            unlabeled_by_file=unlabeled_by_file or None,
            ml_summary=ml_summary,
        )
        if not excel_ok:
            print(f"[EROARE EXCEL] {excel_msg}")

    # ---------------------------------------------------------
    # Rapoarte în consolă
    # ---------------------------------------------------------
    print("\nIMAGE EXTRACTION REPORT")
    print(f"- HTML images found: {img_extract_report['html_found']}")
    print(f"- JavaScript images found: {img_extract_report['js_found']}")
    print(f"- JSON images found: {img_extract_report['json_found']}")
    print(f"- Unique product gallery images: {img_extract_report['unique_gallery']}")
    print(f"- Successfully downloaded images: {len(downloaded_paths)}")
    print(f"- Failed downloads: {failed_downloads}")

    if ml_image_results:
        print("\nML IMAGE CLASSIFICATION REPORT")
        print(f"- Kept (relevant): {len(paths_to_process)} | Filtered out (irrelevant): {rejected_count}")
        for r in ml_image_results:
            tag = "PĂSTRAT" if r.get("is_relevant") else "ELIMINAT"
            ocr_tag = " | OCR" if r.get("needs_ocr") else ""
            print(
                f"  - {r['filename']} -> {r['label']} | rel={r['relevance_score']:.2f} "
                f"| {tag}{ocr_tag} | src={r.get('decision_source', 'zero_shot')}"
            )

    if ocr_results:
        print("\nOCR REPORT")
        for o in ocr_results:
            if o.get("error"):
                print(f"  - {o['filename']} | [EROARE] {o['error']}")
            else:
                print(
                    f"  - {o['filename']} | lang={o.get('language')} | psm={o.get('psm_used')} "
                    f"| conf={o.get('mean_confidence')}% | words={o.get('word_count')}"
                )
        if unlabeled_by_file:
            for fname, nums in unlabeled_by_file.items():
                print(f"  - {fname} | numere fără unitate (diagrame): {', '.join(nums)}")

    print("\nPRODUCT SPECIFICATIONS REPORT")
    print(f"- HTML specifications found: {spec_report['html_found']}")
    print(f"- JSON specifications found: {spec_report['json_found']}")
    print(f"- Skipped non-spec tables (ex. bănci/rate): {spec_report.get('skipped_tables', 0)}")
    print(f"- OCR specifications extracted: {len(ocr_specs)}")
    print(f"- Description (NLP) specifications extracted: {len(desc_specs)}")
    if ml_summary:
        print(f"- Unique reconciled specifications: {ml_summary['unique_total']}")
        print(f"- Confirmed multi-source: {ml_summary['confirmed_multi_source']}")
        print(f"- OCR discrepancies: {ml_summary['ocr_discrepancies']}")
        print(f"- Conflicts flagged: {ml_summary['conflicts']}")
        print(f"- Average confidence score: {ml_summary['average_confidence_score']}/100")
    else:
        print(f"- Total unique specifications: {spec_report['total_unique']}")
    print(f"- Specifications exported to Excel: {len(final_specs) if excel_ok else 0}")

    print("\nIMAGE PROCESSING REPORT")
    for d in img_results["details"]:
        print(
            f"- {d['file']} | Original resolution: {d['original_resolution']} | "
            f"Target resolution: {d['target_resolution']} | "
            f"Final resolution: {d['final_resolution']} | "
            f"Export format: {d['format']} | Padding applied: {d['padding_applied']}"
        )

    print(f"\nExcel generated: {'YES' if excel_ok else 'NO'}")
    print(f"Output folder: {product_output_dir}")

    return {
        "product_name": product_name,
        "source_url": base_url,
        "image_results": ml_image_results,
        "specs": final_specs,
    }


def _choose_label(labels: tuple[str, ...], default_label: str) -> str:
    print("Alege categoria:")
    for i, lbl in enumerate(labels, start=1):
        print(f"  {i}. {lbl}")
    raw = input(f"Număr categorie (Enter = {default_label}): ").strip()
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(labels):
            return labels[idx]
    return default_label


def _run_feedback_session(context: dict[str, Any]) -> None:
    """Colectează corecții manuale pentru imagini și specificații (nu declanșează antrenare automată)."""
    product_name = context["product_name"]
    source_url = context["source_url"]
    image_results: list[dict[str, Any]] = context["image_results"]
    specs: list[dict[str, Any]] = context["specs"]

    while True:
        print("\n--- FEEDBACK MANUAL ML ---")
        print("1. Etichetează / corectează imagini")
        print("2. Verifică / corectează specificații (contradicțiile apar primele)")
        print("0. Înapoi")
        opt = input("Alege opțiunea: ").strip()

        if opt in ("", "0"):
            break

        if opt == "1":
            if not image_results:
                print("Nu există imagini clasificate pentru acest produs.")
                continue
            for idx, r in enumerate(image_results, start=1):
                tag = "REL" if r.get("is_relevant") else "IREL"
                print(f"  {idx}. {r['filename']} [{tag} | {r['label']} | rel={r['relevance_score']:.2f}]")
            sel = input("Număr imagine de etichetat (Enter = înapoi): ").strip()
            if not sel.isdigit() or not (1 <= int(sel) <= len(image_results)):
                continue
            chosen = image_results[int(sel) - 1]
            rel_input = input("Este imaginea relevantă? (r = Da / i = Nu): ").strip().lower()
            if rel_input not in ("r", "i"):
                print("Anulat.")
                continue
            is_rel = rel_input == "r"
            labels = RELEVANT_IMAGE_LABELS if is_rel else IRRELEVANT_IMAGE_LABELS
            default_lbl = chosen["label"] if chosen["label"] in labels else labels[0]
            final_lbl = _choose_label(labels, default_lbl)
            note = input("Notă opțională (Enter = fără): ").strip()
            try:
                record_image_feedback(
                    chosen["image_path"],
                    is_relevant=is_rel,
                    label=final_lbl,
                    product_name=product_name,
                    source_url=source_url,
                    predicted_label=chosen.get("label", ""),
                    predicted_score=chosen.get("relevance_score"),
                    note=note,
                )
                stats = get_feedback_stats()
                print(
                    f"[SALVAT] {chosen['filename']} -> {'Relevantă' if is_rel else 'Irelevantă'} ({final_lbl}) | "
                    f"Total: {stats['images_relevant']} rel / {stats['images_irrelevant']} irel "
                    f"(gata de antrenare: {'DA' if stats['ready_for_training'] else 'NU'})"
                )
            except Exception as exc:
                print(f"[EROARE FEEDBACK] {exc}")

        elif opt == "2":
            if not specs:
                print("Nu există specificații pentru acest produs.")
                continue
            # Afișăm mai întâi conflictele și discrepanțele OCR
            ordered_specs = sorted(
                specs,
                key=lambda s: (
                    0
                    if "contradic" in str(s.get("status", "")).lower()
                    else (1 if "ocr" in str(s.get("status", "")).lower() else 2)
                ),
            )
            limit = min(40, len(ordered_specs))
            for idx, sp in enumerate(ordered_specs[:limit], start=1):
                val_short = str(sp.get("value", ""))[:65]
                print(f"  {idx}. {sp.get('name')}: {val_short} [{sp.get('status', 'OK')} | {sp.get('source', '')}]")
            if len(ordered_specs) > limit:
                print(f"  ... ({len(ordered_specs) - limit} specificații suplimentare ascunse)")

            sel = input("Număr specificație de verificat (Enter = înapoi): ").strip()
            if not sel.isdigit() or not (1 <= int(sel) <= limit):
                continue
            sp = ordered_specs[int(sel) - 1]
            chk = input("Este valoarea corectă? (c = Da / g = Nu): ").strip().lower()
            if chk not in ("c", "g"):
                print("Anulat.")
                continue
            is_correct = chk == "c"
            corrected_val = ""
            if not is_correct:
                corrected_val = input("Valoare corectă (Enter = lasă gol): ").strip()
            note = input("Notă opțională (Enter = fără): ").strip()
            try:
                record_spec_feedback(
                    name=str(sp.get("name", "")),
                    value=str(sp.get("value", "")),
                    is_correct=is_correct,
                    category=str(sp.get("category", "General")),
                    source=str(sp.get("source", "HTML")),
                    confidence=str(sp.get("confidence", "")),
                    corrected_value=corrected_val,
                    product_name=product_name,
                    source_url=source_url,
                    note=note,
                )
                print(f"[SALVAT] Specificație '{sp.get('name')}' marcată ca {'corectă' if is_correct else 'greșită'}.")
            except Exception as exc:
                print(f"[EROARE FEEDBACK] {exc}")


def _handle_status_command() -> None:
    print("\n--- STATUS ML & FEEDBACK ---")
    print(json.dumps(get_training_status(), indent=2, ensure_ascii=False))


def _handle_train_command() -> None:
    print("\n--- ANTRENARE CLASIFICATOR LOCAL ---")
    res = train_relevance_model()
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    print_banner()
    while True:
        try:
            user_input = input(
                "Paste product URL, trage .html, sau comandă ('status' / 'train' / 'exit'): "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("exit", "quit", "q"):
            break
        if cmd == "status":
            _handle_status_command()
            continue
        if cmd == "train":
            _handle_train_command()
            continue

        context = None
        try:
            context = process_single_product(user_input)
        except Exception as exc:
            print(f"\n[EROARE NEASTEPTATA] {exc}")

        if context:
            choice = input(
                "\nCe vrei să faci? (Enter = Alt produs / F = Feedback ML / N = Ieșire): "
            ).strip().lower()
            if choice == "f":
                _run_feedback_session(context)
                again = input("\nVrei să procesezi alt produs? (Enter = Da / N = Nu): ").strip().lower()
                if again == "n":
                    break
            elif choice == "n":
                break
        else:
            again = input("\nVrei să procesezi alt produs? (Enter = Da / N = Nu): ").strip().lower()
            if again == "n":
                break


if __name__ == "__main__":
    main()