from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def _safe_excel_value(val: Any) -> Any:
    """Previne interpretarea accidentală ca formulă Excel pentru text OCR ce începe cu '='."""
    if isinstance(val, str) and val.startswith("="):
        return "'" + val
    return val


def _style_header_row(ws: Any, headers: list[str], fill: PatternFill, font: Font, border: Border) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 24


def _apply_col_widths(ws: Any, widths: dict[int, int]) -> None:
    for col_idx, width in widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _format_notes(item: dict[str, Any]) -> str:
    parts: list[str] = []
    if item.get("conflict_details"):
        parts.append(str(item["conflict_details"]))
    if item.get("note"):
        parts.append(str(item["note"]))
    if item.get("origin_file"):
        parts.append(f"Fișier: {item['origin_file']}")
    return " | ".join(parts)


def export_specifications_to_excel(
    specs: list[dict[str, Any]],
    output_path: str | Path,
    source_url: str,
    product_name: str = "Product",
    image_results: list[dict[str, Any]] | None = None,
    ocr_results: list[dict[str, Any]] | None = None,
    unlabeled_by_file: dict[str, list[str]] | None = None,
    ml_summary: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """
    Generează un fișier Excel (.xlsx) formatat profesional cu specificațiile reconciliate,
    plus foile 'Analiza Imagini ML' și 'Text OCR' când sunt furnizate rezultate ML.
    Returnează: (succes, mesaj_sau_cale).
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Specificatii Produs"

    # Stiluri comune
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    meta_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
    body_font = Font(name="Calibri", size=10, color="000000")
    alt_fill = PatternFill(start_color="F9FBFD", end_color="F9FBFD", fill_type="solid")
    confirmed_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    ocr_warn_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    verify_fill = PatternFill(start_color="FFF9E6", end_color="FFF9E6", fill_type="solid")
    conflict_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    ocr_info_fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    # ---------------------------------------------------------
    # Foaia 1: Specificatii Produs
    # ---------------------------------------------------------
    headers = [
        "Categorie",
        "Specificație",
        "Valoare",
        "Sursă",
        "Încredere",
        "Scor (0-100)",
        "Status",
        "Note / Alternative",
    ]
    _style_header_row(ws, headers, header_fill, header_font, thin_border)

    row_idx = 2
    for item in specs:
        status_text = str(item.get("status", "OK"))
        score_val = item.get("confidence_score", "")
        notes_text = _format_notes(item)

        values = [
            _safe_excel_value(item.get("category", "General")),
            _safe_excel_value(item.get("name", "")),
            _safe_excel_value(item.get("value", "")),
            _safe_excel_value(item.get("source", "HTML")),
            _safe_excel_value(item.get("confidence", "Ridicată")),
            score_val if score_val != "" else "-",
            _safe_excel_value(status_text),
            _safe_excel_value(notes_text),
        ]
        ws.append(values)

        status_low = status_text.lower()
        if "contradic" in status_low:
            row_fill = conflict_fill
        elif "posibilă eroare ocr" in status_low or "posibila eroare ocr" in status_low:
            row_fill = ocr_warn_fill
        elif "confirmat" in status_low:
            row_fill = confirmed_fill
        elif "necesită verificare" in status_low or "necesita verificare" in status_low:
            row_fill = verify_fill
        else:
            row_fill = alt_fill if row_idx % 2 == 0 else None

        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            horiz = "center" if col_idx == 6 else "left"
            cell.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
            cell.border = thin_border
            if row_fill:
                cell.fill = row_fill
        row_idx += 1

    # Bloc metadate la final
    extracted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_rows = [
        ["Meta", "Produs", _safe_excel_value(product_name), "Sistem", "-", "-", "Info", ""],
        ["Meta", "URL sursă", _safe_excel_value(source_url), "Sistem", "-", "-", "Info", ""],
        ["Meta", "Data extragerii", extracted_at, "Sistem", "-", "-", "Info", ""],
    ]
    if ml_summary:
        meta_rows.extend([
            [
                "Meta ML",
                "Scor mediu încredere",
                ml_summary.get("average_confidence_score", "-"),
                "ML",
                "-",
                ml_summary.get("average_confidence_score", "-"),
                "Info",
                f"Confirmate multi-sursă: {ml_summary.get('confirmed_multi_source', 0)} | "
                f"Discrepanțe OCR: {ml_summary.get('ocr_discrepancies', 0)} | "
                f"Contradicții: {ml_summary.get('conflicts', 0)}",
            ],
        ])

    for m_row in meta_rows:
        ws.append(m_row)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = Font(name="Calibri", size=10, italic=True, color="333333")
            cell.fill = meta_fill
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            cell.border = thin_border
        row_idx += 1

    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{row_idx - 1}"
    ws.freeze_panes = "A2"
    _apply_col_widths(
        ws,
        {
            1: 22,  # Categorie
            2: 28,  # Specificație
            3: 48,  # Valoare
            4: 22,  # Sursă
            5: 13,  # Încredere
            6: 13,  # Scor
            7: 26,  # Status
            8: 52,  # Note / Alternative
        },
    )

    # ---------------------------------------------------------
    # Foaia 2: Analiza Imagini ML
    # ---------------------------------------------------------
    if image_results:
        ws_img = wb.create_sheet(title="Analiza Imagini ML")
        img_headers = [
            "Fișier",
            "Etichetă ML",
            "Relevantă",
            "Scor relevanță",
            "Încredere etichetă",
            "Necesită OCR",
            "Rezoluție",
            "Sursă decizie",
            "Top 3 scoruri",
            "Cale fișier",
        ]
        _style_header_row(ws_img, img_headers, header_fill, header_font, thin_border)

        img_row_idx = 2
        for r in image_results:
            top_str = ", ".join(
                f"{t['label']} ({t['score']:.2f})" for t in r.get("top_scores", [])
            )
            res_str = f"{r.get('width', 0)}x{r.get('height', 0)}"
            is_rel = bool(r.get("is_relevant", False))
            needs_ocr = bool(r.get("needs_ocr", False))

            ws_img.append([
                _safe_excel_value(r.get("filename", "")),
                _safe_excel_value(r.get("label", "")),
                "Da" if is_rel else "Nu",
                round(float(r.get("relevance_score", 0.0)), 4),
                round(float(r.get("confidence", 0.0)), 4),
                "Da" if needs_ocr else "Nu",
                res_str,
                _safe_excel_value(r.get("decision_source", "")),
                _safe_excel_value(top_str),
                _safe_excel_value(r.get("image_path", "")),
            ])

            if not is_rel:
                r_fill = conflict_fill
            elif needs_ocr:
                r_fill = ocr_info_fill
            else:
                r_fill = alt_fill if img_row_idx % 2 == 0 else None

            for col_idx in range(1, len(img_headers) + 1):
                cell = ws_img.cell(row=img_row_idx, column=col_idx)
                cell.font = body_font
                horiz = "center" if col_idx in (3, 4, 5, 6, 7) else "left"
                cell.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
                cell.border = thin_border
                if r_fill:
                    cell.fill = r_fill
            img_row_idx += 1

        ws_img.auto_filter.ref = f"A1:{get_column_letter(len(img_headers))}{img_row_idx - 1}"
        ws_img.freeze_panes = "A2"
        _apply_col_widths(
            ws_img,
            {
                1: 18,
                2: 22,
                3: 11,
                4: 14,
                5: 16,
                6: 13,
                7: 13,
                8: 16,
                9: 42,
                10: 50,
            },
        )

    # ---------------------------------------------------------
    # Foaia 3: Text OCR
    # ---------------------------------------------------------
    unlabeled_map = unlabeled_by_file or {}
    if ocr_results or unlabeled_map:
        ws_ocr = wb.create_sheet(title="Text OCR")
        ocr_headers = [
            "Fișier",
            "Tip imagine",
            "Limbă",
            "PSM",
            "Încredere OCR (%)",
            "Nr. cuvinte",
            "Text extras",
            "Numere fără unitate (diagrame)",
            "Eroare",
        ]
        _style_header_row(ws_ocr, ocr_headers, header_fill, header_font, thin_border)

        seen_files: set[str] = set()
        ocr_row_idx = 2
        for o in (ocr_results or []):
            fname = str(o.get("filename", ""))
            seen_files.add(fname)
            unlabeled_list = unlabeled_map.get(fname, [])
            ws_ocr.append([
                _safe_excel_value(fname),
                _safe_excel_value(o.get("image_label", "")),
                _safe_excel_value(o.get("language") or "-"),
                o.get("psm_used") if o.get("psm_used") is not None else "-",
                o.get("mean_confidence", 0.0),
                o.get("word_count", 0),
                _safe_excel_value(o.get("raw_text", "")),
                ", ".join(unlabeled_list),
                _safe_excel_value(o.get("error") or ""),
            ])

            r_fill = conflict_fill if o.get("error") else (alt_fill if ocr_row_idx % 2 == 0 else None)
            for col_idx in range(1, len(ocr_headers) + 1):
                cell = ws_ocr.cell(row=ocr_row_idx, column=col_idx)
                cell.font = body_font
                horiz = "center" if col_idx in (3, 4, 5, 6) else "left"
                cell.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
                cell.border = thin_border
                if r_fill:
                    cell.fill = r_fill
            ocr_row_idx += 1

        for fname, nums in unlabeled_map.items():
            if fname in seen_files:
                continue
            ws_ocr.append([
                _safe_excel_value(fname),
                "Dimensions",
                "-",
                "-",
                "-",
                "-",
                "",
                ", ".join(nums),
                "",
            ])
            for col_idx in range(1, len(ocr_headers) + 1):
                cell = ws_ocr.cell(row=ocr_row_idx, column=col_idx)
                cell.font = body_font
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                cell.border = thin_border
            ocr_row_idx += 1

        ws_ocr.auto_filter.ref = f"A1:{get_column_letter(len(ocr_headers))}{ocr_row_idx - 1}"
        ws_ocr.freeze_panes = "A2"
        _apply_col_widths(
            ws_ocr,
            {
                1: 18,
                2: 18,
                3: 10,
                4: 8,
                5: 17,
                6: 12,
                7: 55,
                8: 30,
                9: 28,
            },
        )

    try:
        wb.save(dest)
        return True, str(dest)
    except PermissionError:
        return False, f"Fișierul '{dest}' este deschis în Excel. Închide-l și încearcă din nou."
    except Exception as exc:
        return False, f"Nu s-a putut salva Excel-ul: {exc}"