"""Macro-free Excel (.xlsx) and Word (.docx) exporters for RoB 2.0 and ROBINS-I V2.

Replicates all practical workbook and printable outputs of ``ROB2_IRPG_beta_v9.xlsm``
(``Summary``, ``Signalling_Questions``, ``Preliminary_Considerations``, ``Confounders``,
``Print (ITT)``, ``Print (PP)``, and dual-reviewer ``Conflicts`` sheets) and produces
submission-ready supplementary Word appendices with repeating headers (``w:tblHeader``)
on every table. No VBA macros or verbatim third-party cribsheet prose are included.

Attribution: Implements scoring layouts based on Higgins et al. (2019), Sterne et al.
(2025), and ``riskofbias.info``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import openpyxl
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from meddraft_ai.appraisal.common import (
    CONFLICT_HIGHLIGHT_HEX,
    AppraisalComparisonReport,
)
from meddraft_ai.appraisal.inspect_sr import (
    INSPECT_SR_CHECKS_21,
    INSPECT_SR_DOMAIN_TITLES,
    INSPECT_SR_DOMAINS,
    InspectSRStudyResult,
    partition_inspect_sr_studies,
    resolve_inspect_sr_judgement,
)
from meddraft_ai.appraisal.rob2 import (
    ROB2_DOMAIN_LABELS,
    ROB2_DOMAINS,
    ROB2_QUESTIONS,
    ROB2_QUESTIONS_PP,
    RoB2Result,
    compute_rob2_weighted_summary,
)
from meddraft_ai.appraisal.robins_i import (
    ROBINS_I_QUESTIONS,
    ROBINS_I_V2_DOMAIN_LABELS,
    ROBINS_I_V2_DOMAINS,
    ROBINS_I_V2_LOW_CONFOUNDING,
    ROBINS_I_V2_QUESTIONS_A,
    ROBINS_I_V2_QUESTIONS_B,
    ROBINS_I_V2_SKIPPED,
    RobinsIResult,
    compute_robins_i_weighted_summary,
)


_HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
_HEADER_FONT = Font(bold=True, color="FFFFFF")
_SUBHEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
_SUBHEADER_FONT = Font(bold=True, color="1F4E78")
_THIN_SIDE = Side(style="thin", color="BFBFBF")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)

_TRAFFIC_STYLES: dict[str, tuple[str, Font]] = {
    "Low": ("00FF00", Font(bold=True, color="000000")),
    ROBINS_I_V2_LOW_CONFOUNDING: ("00FF00", Font(bold=True, color="000000")),
    "No concerns": ("00FF00", Font(bold=True, color="000000")),
    "PASS": ("00FF00", Font(bold=True, color="000000")),
    "Some concerns": ("FFFF00", Font(bold=True, color="000000")),
    "Moderate": ("FFFF00", Font(bold=True, color="000000")),
    "CONCERN": ("FFFF00", Font(bold=True, color="000000")),
    "High": ("FF0000", Font(bold=True, color="FFFFFF")),
    "Serious": ("FF0000", Font(bold=True, color="FFFFFF")),
    "Serious concerns": ("FF0000", Font(bold=True, color="FFFFFF")),
    "QUARANTINE": ("FF0000", Font(bold=True, color="FFFFFF")),
    "Critical": ("7F0000", Font(bold=True, color="FFFFFF")),
    ROBINS_I_V2_SKIPPED: ("D9D9D9", Font(italic=True, color="333333")),
    "Not assessed (early termination)": ("D9D9D9", Font(italic=True, color="333333")),
    "No information": ("BFBFBF", Font(bold=True, color="000000")),
}


def _apply_judgement_style(cell: Any, rating: str) -> None:
    text = str(rating or "").strip()
    if text in _TRAFFIC_STYLES:
        fg_hex, fnt = _TRAFFIC_STYLES[text]
        cell.fill = PatternFill("solid", fgColor=fg_hex)
        cell.font = fnt
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _style_header_row(ws: Any, row_idx: int, col_count: int) -> None:
    for col_idx in range(1, col_count + 1):
        cell = ws.cell(row_idx, col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.border = _CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _auto_size_columns(ws: Any, min_w: int = 12, max_w: int = 44) -> None:
    for col in ws.columns:
        max_len = min_w
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            longest_line = max((len(line) for line in val_str.splitlines()), default=0)
            if longest_line + 3 > max_len:
                max_len = min(max_w, longest_line + 3)
        ws.column_dimensions[col_letter].width = max_len


def _write_conflicts_sheet(
    wb: openpyxl.Workbook,
    conflicts_report: AppraisalComparisonReport,
) -> None:
    ws = wb.create_sheet("Conflicts")
    headers = [
        "Unique ID",
        "Study ID",
        "Outcome",
        "Tool",
        "Field Type",
        "Field Name",
        "Reviewer 1",
        "Reviewer 2",
        "Consensus",
        "Resolved By",
        "Resolution Notes",
    ]
    ws.append(headers)
    _style_header_row(ws, 1, len(headers))
    ws.freeze_panes = "A2"

    conflict_fill = PatternFill("solid", fgColor=CONFLICT_HIGHLIGHT_HEX)
    if not conflicts_report.conflicts:
        ws.append(
            [
                "ALL_MATCHED",
                "-",
                "-",
                conflicts_report.tool,
                "-",
                "-",
                "No conflicts detected",
                f"Matched records: {conflicts_report.matched_records}",
                "",
                "",
                "",
            ]
        )
        ws.cell(2, 7).fill = PatternFill("solid", fgColor="E2EFDA")
    else:
        for c in conflicts_report.conflicts:
            ws.append(
                [
                    c.unique_id,
                    c.study_id,
                    c.outcome,
                    c.tool,
                    c.field_type,
                    c.field_name,
                    c.reviewer_1_value,
                    c.reviewer_2_value,
                    c.consensus_value,
                    c.resolved_by,
                    c.resolution_notes,
                ]
            )
            r_idx = ws.max_row
            for ci in range(1, len(headers) + 1):
                ws.cell(r_idx, ci).border = _CELL_BORDER
            ws.cell(r_idx, 7).fill = conflict_fill
            ws.cell(r_idx, 8).fill = conflict_fill
            ws.cell(r_idx, 7).font = Font(bold=True, color="000000")
            ws.cell(r_idx, 8).font = Font(bold=True, color="000000")

    ws.append([])
    ws.append(
        [
            "RECONCILIATION_METRICS",
            f"Matched: {conflicts_report.matched_records}",
            f"Conflicts: {conflicts_report.conflict_count}",
            f"Unresolved: {conflicts_report.unresolved_conflict_count}",
            f"Agreement (%): {conflicts_report.exact_agreement_pct if conflicts_report.exact_agreement_pct is not None else 'N/A'}",
            f"Weighted Kappa: {conflicts_report.weighted_kappa if conflicts_report.weighted_kappa is not None else 'N/A'}",
            ", ".join(conflicts_report.kappa_scale) if conflicts_report.kappa_scale else "",
        ]
    )
    m_row = ws.max_row
    for ci in range(1, 8):
        ws.cell(m_row, ci).fill = _SUBHEADER_FILL
        ws.cell(m_row, ci).font = _SUBHEADER_FONT

    _auto_size_columns(ws)


# ---------------------------------------------------------------------------
# RoB 2.0 Macro-Free Excel Exporter
# ---------------------------------------------------------------------------


def export_rob2_workbook(
    results: Sequence[RoB2Result],
    out_path: Path | str,
    *,
    conflicts_report: Optional[AppraisalComparisonReport] = None,
) -> Path:
    """Export complete macro-free RoB 2.0 ``.xlsx`` workbook mirroring ``ROB2_IRPG_beta_v9.xlsm``."""
    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"

    sum_headers = [
        "Unique ID",
        "Assessor",
        "Study ID",
        "Reference",
        "Study Design",
        "Experimental",
        "Comparator",
        "Outcome",
        "Result",
        "Aim",
        "Weight",
        "D1",
        "D1 Note",
        "D2",
        "D2 Note",
        "D3",
        "D3 Note",
        "D4",
        "D4 Note",
        "D5",
        "D5 Note",
        "Overall",
        "Overall Note",
        "Predicted Direction",
        "Override Justification",
    ]
    ws_sum.append(sum_headers)
    _style_header_row(ws_sum, 1, len(sum_headers))
    ws_sum.freeze_panes = "D2"

    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        d_vals: dict[str, tuple[str, str]] = {}
        justs: list[str] = []
        for dom in ROB2_DOMAINS:
            d_obj = rec.domains.get(dom)
            if d_obj is not None:
                eff_r = str(d_obj.assessor_judgement or d_obj.rating)
                d_vals[dom] = (eff_r, d_obj.domain_note or d_obj.override_justification)
                if d_obj.override_justification:
                    justs.append(f"{dom}: {d_obj.override_justification}")
            else:
                d_vals[dom] = ("", "")
        if rec.override_justification:
            justs.append(f"Overall: {rec.override_justification}")

        ov_eff = str(rec.assessor_overall or rec.overall_rating)
        row_vals = [
            uid,
            rec.assessor,
            rec.study_id,
            rec.reference,
            rec.study_design,
            rec.experimental,
            rec.comparator,
            rec.outcome,
            rec.results_text,
            rec.aim,
            float(rec.weight),
            d_vals["D1_randomization"][0],
            d_vals["D1_randomization"][1],
            d_vals["D2_deviations"][0],
            d_vals["D2_deviations"][1],
            d_vals["D3_missing_data"][0],
            d_vals["D3_missing_data"][1],
            d_vals["D4_measurement"][0],
            d_vals["D4_measurement"][1],
            d_vals["D5_reported_result"][0],
            d_vals["D5_reported_result"][1],
            ov_eff,
            rec.overall_note,
            rec.predicted_direction_of_bias,
            "; ".join(justs),
        ]
        ws_sum.append(row_vals)
        r_idx = ws_sum.max_row
        for c_idx in range(1, len(sum_headers) + 1):
            ws_sum.cell(r_idx, c_idx).border = _CELL_BORDER
        for j_col in (12, 14, 16, 18, 20, 22):
            _apply_judgement_style(ws_sum.cell(r_idx, j_col), str(ws_sum.cell(r_idx, j_col).value or ""))

    # Weighted 1-decimal percentage summary tables for ITT & PP separately
    for title_lbl, eff_key in [
        ("Weighted Percentage Summary — Intention-to-Treat (ITT)", "assignment"),
        ("Weighted Percentage Summary — Per-Protocol (PP)", "adhering"),
    ]:
        stats = compute_rob2_weighted_summary(results, effect_of_interest=eff_key)
        r_start = ws_sum.max_row + 2
        ws_sum.cell(r_start, 1, title_lbl).font = _SUBHEADER_FONT
        ws_sum.cell(r_start, 1).fill = _SUBHEADER_FILL
        t_headers = ["Domain", "n", "Total Weight", "Low (%)", "Some concerns (%)", "High (%)"]
        for c_i, h in enumerate(t_headers, start=1):
            ws_sum.cell(r_start + 1, c_i, h)
        _style_header_row(ws_sum, r_start + 1, len(t_headers))
        for dom_key in [*ROB2_DOMAINS, "Overall"]:
            s_row = stats[dom_key]
            ws_sum.append(
                [
                    ROB2_DOMAIN_LABELS.get(dom_key, "Overall risk of bias"),
                    int(s_row["n"]),
                    s_row["total_weight"],
                    s_row["Low"],
                    s_row["Some concerns"],
                    s_row["High"],
                ]
            )
            cur_r = ws_sum.max_row
            for c_i in range(1, len(t_headers) + 1):
                ws_sum.cell(cur_r, c_i).border = _CELL_BORDER

    _auto_size_columns(ws_sum)

    # Sheet 2: Signalling_Questions + DataValidation dropdowns
    ws_sig = wb.create_sheet("Signalling_Questions")
    sig_headers = [
        "Unique ID",
        "Study ID",
        "Outcome",
        "Effect of Interest",
        "Domain",
        "Question ID",
        "Question Text",
        "Response",
        "Verbatim Quote",
        "Page",
        "Rationale",
        "Algorithm Judgement",
        "Assessor Judgement",
        "Override Justification",
        "Predicted Direction",
        "Human Verified",
        "Human Override",
    ]
    ws_sig.append(sig_headers)
    _style_header_row(ws_sig, 1, len(sig_headers))
    ws_sig.freeze_panes = "D2"

    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        catalog = ROB2_QUESTIONS_PP if rec.effect_of_interest == "adhering" else ROB2_QUESTIONS
        ans_lookup: dict[str, Any] = {}
        for dom_obj in rec.domains.values():
            for sa in dom_obj.signaling_answers:
                ans_lookup[sa.question_id] = sa
        for qid, dom, qtext in catalog:
            sa = ans_lookup.get(qid)
            dom_obj = rec.domains.get(dom)
            algo_j = dom_obj.algorithm_judgement if dom_obj else ""
            ass_j = (dom_obj.assessor_judgement or dom_obj.rating) if dom_obj else ""
            ws_sig.append(
                [
                    uid,
                    rec.study_id,
                    rec.outcome,
                    "PP" if rec.effect_of_interest == "adhering" else "ITT",
                    dom,
                    qid,
                    qtext,
                    sa.answer if sa else "",
                    sa.verbatim_quote if sa else "",
                    sa.page if (sa and sa.page is not None) else "",
                    sa.rationale if sa else "",
                    algo_j,
                    ass_j,
                    dom_obj.override_justification if dom_obj else "",
                    dom_obj.predicted_direction_of_bias if dom_obj else "",
                    "true" if rec.human_verified else "false",
                    rec.human_override,
                ]
            )
            r_idx = ws_sig.max_row
            for c_i in range(1, len(sig_headers) + 1):
                ws_sig.cell(r_idx, c_i).border = _CELL_BORDER
            _apply_judgement_style(ws_sig.cell(r_idx, 12), algo_j)
            _apply_judgement_style(ws_sig.cell(r_idx, 13), ass_j)

    max_sig_row = max(2, ws_sig.max_row)
    dv_resp = DataValidation(type="list", formula1='"Y,PY,PN,N,NI,NA"', allow_blank=True)
    dv_judge = DataValidation(type="list", formula1='"Low,Some concerns,High"', allow_blank=True)
    ws_sig.add_data_validation(dv_resp)
    ws_sig.add_data_validation(dv_judge)
    dv_resp.add(f"H2:H{max_sig_row}")
    dv_judge.add(f"M2:M{max_sig_row}")
    _auto_size_columns(ws_sig)

    # Sheets 3 & 4: Print (ITT) and Print (PP) stacked per-study tables
    for tab_name, eff_key, catalog in [
        ("Print (ITT)", "assignment", ROB2_QUESTIONS),
        ("Print (PP)", "adhering", ROB2_QUESTIONS_PP),
    ]:
        ws_p = wb.create_sheet(tab_name)
        subset = [r for r in results if r.effect_of_interest == eff_key]
        if not subset:
            ws_p.cell(1, 1, f"No RoB 2 assessments for {tab_name}.").font = _SUBHEADER_FONT
        else:
            r_cur = 1
            for rec in subset:
                uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
                ws_p.cell(
                    r_cur,
                    1,
                    f"Study: {rec.study_id} | Unique ID: {uid} | Assessor: {rec.assessor} | Design: {rec.study_design}",
                ).font = Font(bold=True, size=11)
                ws_p.cell(
                    r_cur + 1,
                    1,
                    f"Outcome: {rec.outcome} | Experimental: {rec.experimental} vs Comparator: {rec.comparator} | Weight: {rec.weight}",
                )
                r_cur += 2
                p_headers = ["Domain", "Signalling Question", "Response", "Quote / Page / Rationale"]
                for ci, h in enumerate(p_headers, start=1):
                    ws_p.cell(r_cur, ci, h)
                _style_header_row(ws_p, r_cur, len(p_headers))
                r_cur += 1

                ans_map: dict[str, Any] = {}
                for dom_obj in rec.domains.values():
                    for sa in dom_obj.signaling_answers:
                        ans_map[sa.question_id] = sa

                for dom in ROB2_DOMAINS:
                    dom_qs = [(qid, qt) for qid, d, qt in catalog if d == dom]
                    for qid, qt in dom_qs:
                        sa = ans_map.get(qid)
                        comment_parts = []
                        if sa and sa.verbatim_quote:
                            pg = f" (p. {sa.page})" if sa.page is not None else ""
                            comment_parts.append(f'"{sa.verbatim_quote}"{pg}')
                        if sa and sa.rationale:
                            comment_parts.append(sa.rationale)
                        ws_p.cell(r_cur, 1, dom)
                        ws_p.cell(r_cur, 2, f"{qid} {qt}")
                        ws_p.cell(r_cur, 3, sa.answer if sa else "")
                        ws_p.cell(r_cur, 4, " | ".join(comment_parts))
                        for ci in range(1, 5):
                            ws_p.cell(r_cur, ci).border = _CELL_BORDER
                        r_cur += 1

                    d_obj = rec.domains.get(dom)
                    j_val = str(d_obj.assessor_judgement or d_obj.rating) if d_obj else ""
                    ws_p.cell(r_cur, 1, dom)
                    ws_p.cell(r_cur, 2, "Risk-of-bias judgement").font = Font(bold=True)
                    jc = ws_p.cell(r_cur, 3, j_val)
                    _apply_judgement_style(jc, j_val)
                    ws_p.cell(r_cur, 4, d_obj.domain_note if d_obj else "")
                    for ci in range(1, 5):
                        ws_p.cell(r_cur, ci).border = _CELL_BORDER
                    r_cur += 1

                ov_j = str(rec.assessor_overall or rec.overall_rating)
                ws_p.cell(r_cur, 1, "Overall")
                ws_p.cell(r_cur, 2, "Overall risk-of-bias judgement").font = Font(bold=True)
                ov_cell = ws_p.cell(r_cur, 3, ov_j)
                _apply_judgement_style(ov_cell, ov_j)
                ws_p.cell(r_cur, 4, rec.predicted_direction_of_bias or rec.overall_note)
                for ci in range(1, 5):
                    ws_p.cell(r_cur, ci).border = _CELL_BORDER
                r_cur += 3
        _auto_size_columns(ws_p)

    if conflicts_report is not None:
        _write_conflicts_sheet(wb, conflicts_report)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


# ---------------------------------------------------------------------------
# ROBINS-I V2 Macro-Free Excel Exporter
# ---------------------------------------------------------------------------


def export_robins_i_workbook(
    results: Sequence[RobinsIResult],
    out_path: Path | str,
    *,
    conflicts_report: Optional[AppraisalComparisonReport] = None,
) -> Path:
    """Export complete macro-free ROBINS-I V2 ``.xlsx`` workbook."""
    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"

    sum_headers = [
        "Unique ID",
        "Assessor",
        "Study ID",
        "Reference",
        "Outcome",
        "Numerical Result",
        "Variant",
        "Weight",
        "Early Critical Stop",
        "D1",
        "D1 Note",
        "D2",
        "D2 Note",
        "D3",
        "D3 Note",
        "D4",
        "D4 Note",
        "D5",
        "D5 Note",
        "D6",
        "D6 Note",
        "Overall",
        "Override Justification",
        "Predicted Direction",
    ]
    ws_sum.append(sum_headers)
    _style_header_row(ws_sum, 1, len(sum_headers))
    ws_sum.freeze_panes = "D2"

    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        dom_vals: dict[str, tuple[str, str]] = {}
        justs: list[str] = []
        for dom in ROBINS_I_V2_DOMAINS:
            d_obj = rec.domains.get(dom)
            if d_obj is not None:
                eff_r = str(d_obj.assessor_judgement or d_obj.rating)
                dom_vals[dom] = (eff_r, d_obj.domain_note or d_obj.override_justification)
                if d_obj.override_justification:
                    justs.append(f"{dom}: {d_obj.override_justification}")
            else:
                dom_vals[dom] = ("", "")
        if rec.override_justification:
            justs.append(f"Overall: {rec.override_justification}")

        ov_eff = str(rec.assessor_overall or rec.overall_rating)
        ws_sum.append(
            [
                uid,
                rec.assessor,
                rec.study_id,
                rec.reference,
                rec.outcome,
                rec.preliminary.numerical_result,
                f"Variant {rec.variant}",
                float(rec.weight),
                "YES" if rec.early_critical_stop else "NO",
                dom_vals["D1_confounding"][0],
                dom_vals["D1_confounding"][1],
                dom_vals["D2_classification"][0],
                dom_vals["D2_classification"][1],
                dom_vals["D3_selection"][0],
                dom_vals["D3_selection"][1],
                dom_vals["D4_missing_data"][0],
                dom_vals["D4_missing_data"][1],
                dom_vals["D5_measurement"][0],
                dom_vals["D5_measurement"][1],
                dom_vals["D6_reported_result"][0],
                dom_vals["D6_reported_result"][1],
                ov_eff,
                "; ".join(justs),
                rec.predicted_direction_of_bias,
            ]
        )
        r_idx = ws_sum.max_row
        for c_i in range(1, len(sum_headers) + 1):
            ws_sum.cell(r_idx, c_i).border = _CELL_BORDER
        for j_col in (10, 12, 14, 16, 18, 20, 22):
            _apply_judgement_style(ws_sum.cell(r_idx, j_col), str(ws_sum.cell(r_idx, j_col).value or ""))

    for title_lbl, var_filter in [
        ("Weighted Percentage Summary — Variant A (Intention-to-Treat)", "A"),
        ("Weighted Percentage Summary — Variant B (Per-Protocol)", "B"),
    ]:
        stats = compute_robins_i_weighted_summary(results, variant_filter=var_filter)  # type: ignore[arg-type]
        r_start = ws_sum.max_row + 2
        ws_sum.cell(r_start, 1, title_lbl).font = _SUBHEADER_FONT
        ws_sum.cell(r_start, 1).fill = _SUBHEADER_FILL
        t_headers = [
            "Domain",
            "n",
            "Total Weight",
            "Low (%)",
            "Moderate (%)",
            "Serious (%)",
            "Critical (%)",
            "No information (%)",
        ]
        for ci, h in enumerate(t_headers, start=1):
            ws_sum.cell(r_start + 1, ci, h)
        _style_header_row(ws_sum, r_start + 1, len(t_headers))
        for dom_key in [*ROBINS_I_V2_DOMAINS, "Overall"]:
            sr = stats[dom_key]
            ws_sum.append(
                [
                    ROBINS_I_V2_DOMAIN_LABELS.get(dom_key, "Overall risk of bias"),
                    int(sr["n"]),
                    sr["total_weight"],
                    sr["Low"],
                    sr["Moderate"],
                    sr["Serious"],
                    sr["Critical"],
                    sr["No information"],
                ]
            )
            cur_r = ws_sum.max_row
            for ci in range(1, len(t_headers) + 1):
                ws_sum.cell(cur_r, ci).border = _CELL_BORDER

    _auto_size_columns(ws_sum)

    # Sheet 2: Signalling_Questions
    ws_sig = wb.create_sheet("Signalling_Questions")
    sig_headers = [
        "Unique ID",
        "Study ID",
        "Outcome",
        "Variant",
        "Domain",
        "Question ID",
        "Question Text",
        "Response",
        "Verbatim Quote",
        "Page",
        "Rationale",
        "Algorithm Judgement",
        "Assessor Judgement",
        "Override Justification",
        "Predicted Direction",
        "Human Verified",
        "Human Override",
    ]
    ws_sig.append(sig_headers)
    _style_header_row(ws_sig, 1, len(sig_headers))
    ws_sig.freeze_panes = "D2"

    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        catalog = (
            ROBINS_I_QUESTIONS
            if rec.version == "v1"
            else (ROBINS_I_V2_QUESTIONS_B if rec.variant == "B" else ROBINS_I_V2_QUESTIONS_A)
        )
        ans_lookup: dict[str, Any] = {}
        for dom_obj in rec.domains.values():
            for sa in dom_obj.signaling_answers:
                ans_lookup[sa.question_id] = sa
        for qid, dom, qt in catalog:
            sa = ans_lookup.get(qid)
            dom_obj = rec.domains.get(dom)
            algo_j = dom_obj.algorithm_judgement if dom_obj else ""
            ass_j = (dom_obj.assessor_judgement or dom_obj.rating) if dom_obj else ""
            ws_sig.append(
                [
                    uid,
                    rec.study_id,
                    rec.outcome,
                    f"Variant_{rec.variant}",
                    dom,
                    qid,
                    qt,
                    sa.answer if sa else "",
                    sa.verbatim_quote if sa else "",
                    sa.page if (sa and sa.page is not None) else "",
                    sa.rationale if sa else "",
                    algo_j,
                    ass_j,
                    dom_obj.override_justification if dom_obj else "",
                    dom_obj.predicted_direction_of_bias if dom_obj else "",
                    "true" if rec.human_verified else "false",
                    rec.human_override,
                ]
            )
            r_idx = ws_sig.max_row
            for ci in range(1, len(sig_headers) + 1):
                ws_sig.cell(r_idx, ci).border = _CELL_BORDER
            _apply_judgement_style(ws_sig.cell(r_idx, 12), algo_j)
            _apply_judgement_style(ws_sig.cell(r_idx, 13), ass_j)

    max_sig_row = max(2, ws_sig.max_row)
    dv_resp = DataValidation(type="list", formula1='"Y,PY,PN,N,NI,NA,WN,SN,WY,SY"', allow_blank=True)
    dv_judge = DataValidation(
        type="list",
        formula1=f'"Low,{ROBINS_I_V2_LOW_CONFOUNDING},Moderate,Serious,Critical,{ROBINS_I_V2_SKIPPED}"',
        allow_blank=True,
    )
    ws_sig.add_data_validation(dv_resp)
    ws_sig.add_data_validation(dv_judge)
    dv_resp.add(f"H2:H{max_sig_row}")
    dv_judge.add(f"M2:M{max_sig_row}")
    _auto_size_columns(ws_sig)

    # Sheet 3: Preliminary_Considerations
    ws_pre = wb.create_sheet("Preliminary_Considerations")
    pre_headers = [
        "Unique ID",
        "Study ID",
        "Outcome",
        "P1 Pre-specified Confounders",
        "A1 Numerical Result",
        "A2 Result Details",
        "B1 Confounding Control Attempted",
        "B2 Sufficient Potential Concern",
        "B3 Inappropriate Measurement",
        "Early Critical Stop",
        "Early Critical Reason",
        "C1 Participants Eligibility",
        "C2 Intervention Strategy",
        "C3 Comparator Strategy",
        "C4 Variant",
        "D Information Sources",
    ]
    ws_pre.append(pre_headers)
    _style_header_row(ws_pre, 1, len(pre_headers))
    ws_pre.freeze_panes = "D2"
    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        p = rec.preliminary
        ws_pre.append(
            [
                uid,
                rec.study_id,
                rec.outcome,
                "; ".join(p.pre_specified_confounders or rec.pre_specified_confounders),
                p.numerical_result,
                p.result_details,
                p.b1_attempted_confounding_control,
                p.b2_sufficient_confounding_concern,
                p.b3_inappropriate_outcome_measurement,
                "YES" if rec.early_critical_stop else "NO",
                rec.early_critical_reason,
                p.c1_participants_eligibility,
                p.c2_intervention_strategy,
                p.c3_comparator_strategy,
                f"Variant {rec.variant} ({'PP' if rec.variant == 'B' else 'ITT'})",
                "; ".join(p.information_sources),
            ]
        )
        r_idx = ws_pre.max_row
        for ci in range(1, len(pre_headers) + 1):
            ws_pre.cell(r_idx, ci).border = _CELL_BORDER
    _auto_size_columns(ws_pre)

    # Sheet 4: Confounders
    ws_cf = wb.create_sheet("Confounders")
    cf_headers = [
        "Unique ID",
        "Study ID",
        "Outcome",
        "Category",
        "Confounding Factor",
        "Measured Variable(s)",
        "Controlled (Y/N)",
        "Measured Validly & Reliably",
        "Evidence Unnecessary",
        "Bias Direction",
        "Verbatim Quote",
        "Page",
        "Comments",
    ]
    ws_cf.append(cf_headers)
    _style_header_row(ws_cf, 1, len(cf_headers))
    ws_cf.freeze_panes = "D2"
    for rec in results:
        uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
        for cf in rec.confounding_factors:
            ws_cf.append(
                [
                    uid,
                    rec.study_id,
                    rec.outcome,
                    cf.category,
                    cf.confounding_factor,
                    cf.measured_variables,
                    cf.controlled,
                    cf.measured_validly_reliably,
                    cf.evidence_unnecessary,
                    cf.optional_bias_direction,
                    cf.verbatim_quote,
                    cf.page if cf.page is not None else "",
                    cf.comments,
                ]
            )
            r_idx = ws_cf.max_row
            for ci in range(1, len(cf_headers) + 1):
                ws_cf.cell(r_idx, ci).border = _CELL_BORDER
    _auto_size_columns(ws_cf)

    # Sheets 5 & 6: Print (ITT) = Variant A, Print (PP) = Variant B
    for tab_name, var_key, catalog in [
        ("Print (ITT)", "A", ROBINS_I_V2_QUESTIONS_A),
        ("Print (PP)", "B", ROBINS_I_V2_QUESTIONS_B),
    ]:
        ws_p = wb.create_sheet(tab_name)
        subset = [r for r in results if r.variant == var_key]
        if not subset:
            ws_p.cell(1, 1, f"No ROBINS-I V2 assessments for {tab_name} (Variant {var_key}).").font = _SUBHEADER_FONT
        else:
            r_cur = 1
            for rec in subset:
                uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
                ws_p.cell(
                    r_cur,
                    1,
                    f"Study: {rec.study_id} | Unique ID: {uid} | Assessor: {rec.assessor} | Variant {rec.variant}",
                ).font = Font(bold=True, size=11)
                ws_p.cell(
                    r_cur + 1,
                    1,
                    f"Outcome: {rec.outcome} | Numerical Result: {rec.preliminary.numerical_result} | Weight: {rec.weight}",
                )
                r_cur += 2
                p_headers = ["Domain", "Signalling Question", "Response", "Quote / Page / Rationale"]
                for ci, h in enumerate(p_headers, start=1):
                    ws_p.cell(r_cur, ci, h)
                _style_header_row(ws_p, r_cur, len(p_headers))
                r_cur += 1

                ans_map: dict[str, Any] = {}
                for dom_obj in rec.domains.values():
                    for sa in dom_obj.signaling_answers:
                        ans_map[sa.question_id] = sa

                for dom in ROBINS_I_V2_DOMAINS:
                    dom_qs = [(qid, qt) for qid, d, qt in catalog if d == dom]
                    for qid, qt in dom_qs:
                        sa = ans_map.get(qid)
                        comment_parts = []
                        if sa and sa.verbatim_quote:
                            pg = f" (p. {sa.page})" if sa.page is not None else ""
                            comment_parts.append(f'"{sa.verbatim_quote}"{pg}')
                        if sa and sa.rationale:
                            comment_parts.append(sa.rationale)
                        ws_p.cell(r_cur, 1, dom)
                        ws_p.cell(r_cur, 2, f"{qid} {qt}")
                        ws_p.cell(r_cur, 3, sa.answer if sa else "")
                        ws_p.cell(r_cur, 4, " | ".join(comment_parts))
                        for ci in range(1, 5):
                            ws_p.cell(r_cur, ci).border = _CELL_BORDER
                        r_cur += 1

                    d_obj = rec.domains.get(dom)
                    j_val = str(d_obj.assessor_judgement or d_obj.rating) if d_obj else ""
                    ws_p.cell(r_cur, 1, dom)
                    ws_p.cell(r_cur, 2, "Risk-of-bias judgement").font = Font(bold=True)
                    _apply_judgement_style(ws_p.cell(r_cur, 3, j_val), j_val)
                    ws_p.cell(r_cur, 4, d_obj.domain_note if d_obj else "")
                    for ci in range(1, 5):
                        ws_p.cell(r_cur, ci).border = _CELL_BORDER
                    r_cur += 1

                ov_j = str(rec.assessor_overall or rec.overall_rating)
                ws_p.cell(r_cur, 1, "Overall")
                ws_p.cell(r_cur, 2, "Overall risk-of-bias judgement").font = Font(bold=True)
                _apply_judgement_style(ws_p.cell(r_cur, 3, ov_j), ov_j)
                ws_p.cell(r_cur, 4, rec.predicted_direction_of_bias or rec.override_justification)
                for ci in range(1, 5):
                    ws_p.cell(r_cur, ci).border = _CELL_BORDER
                r_cur += 3
        _auto_size_columns(ws_p)

    if conflicts_report is not None:
        _write_conflicts_sheet(wb, conflicts_report)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def export_inspect_sr_workbook(
    results: Sequence[InspectSRStudyResult],
    out_path: Path | str,
    *,
    conflicts_report: Optional[AppraisalComparisonReport] = None,
    sensitivity_mode: Literal["strict_primary", "inclusive_primary"] = "strict_primary",
) -> Path:
    """Export 6-tab INSPECT-SR v1.1.2 workbook (``Summary``, ``Check_Matrix_21``, ``Forensic_Math_Audit``, ``PostPub_Recheck_Log``, ``Conflicts``, ``Author_IPD_Log``)."""
    wb = openpyxl.Workbook()
    part = partition_inspect_sr_studies(results, mode=sensitivity_mode)
    prim_set = set(part.primary_analysis_ids)

    # Sheet 1: Summary
    ws_sum = wb.active
    ws_sum.title = "Summary"
    sum_headers = [
        "Unique ID",
        "Study ID",
        "Assessor",
        "Reference",
        "D1 Post-Pub",
        "D2 Conduct/Gov",
        "D3 Text/Figures",
        "D4 Results",
        "Overall Judgement",
        "Legacy Status",
        "Early Terminated",
        "Early Stop Check",
        "Primary Analysis",
        "Sensitivity Partition",
        "Human Verified",
        "Overall Justification",
    ]
    ws_sum.append(sum_headers)
    _style_header_row(ws_sum, 1, len(sum_headers))
    ws_sum.freeze_panes = "A2"

    for res in results:
        uid = res.unique_id or f"{res.study_id}__inspect_sr"
        ov_j = resolve_inspect_sr_judgement(res)
        d_vals = [
            str(res.domains[d].judgement) if d in res.domains else "Unclear"
            for d in INSPECT_SR_DOMAINS
        ]
        in_prim = "Include" if res.study_id in prim_set else "Exclude"
        sens_lbl = "Excluded (Serious concerns)" if ov_j == "Serious concerns" else ("Sensitivity toggle (Some concerns)" if ov_j == "Some concerns" else "Core (No concerns)")
        ws_sum.append(
            [
                uid,
                res.study_id,
                res.assessor,
                res.reference,
                *d_vals,
                ov_j,
                res.status,
                "true" if res.early_terminated else "false",
                res.early_termination_check,
                in_prim,
                sens_lbl,
                "true" if res.human_verified else "false",
                res.overall_justification,
            ]
        )
        rr = ws_sum.max_row
        for c in range(1, len(sum_headers) + 1):
            ws_sum.cell(rr, c).border = _CELL_BORDER
        for c_idx in (5, 6, 7, 8, 9, 10):
            _apply_judgement_style(ws_sum.cell(rr, c_idx), str(ws_sum.cell(rr, c_idx).value or ""))
    _auto_size_columns(ws_sum)

    # Sheet 2: Check_Matrix_21 (with Excel DataValidation dropdowns)
    ws_chk = wb.create_sheet("Check_Matrix_21")
    chk_headers = [
        "Unique ID",
        "Study ID",
        "Domain",
        "Domain Title",
        "Check ID",
        "Official Question",
        "Response",
        "Domain Judgement",
        "Overall Judgement",
        "Reviewer Comments",
        "Verbatim Quote",
        "Page",
        "Human Verified",
    ]
    ws_chk.append(chk_headers)
    _style_header_row(ws_chk, 1, len(chk_headers))
    ws_chk.freeze_panes = "A2"

    dv_resp = DataValidation(
        type="list",
        formula1='"Yes,No,Unclear,Not applicable,Not assessed (early termination)"',
        allow_blank=True,
    )
    dv_judg = DataValidation(
        type="list",
        formula1='"No concerns,Some concerns,Serious concerns,Not assessed (early termination)"',
        allow_blank=True,
    )
    ws_chk.add_data_validation(dv_resp)
    ws_chk.add_data_validation(dv_judg)

    for res in results:
        uid = res.unique_id or f"{res.study_id}__inspect_sr"
        ov_j = resolve_inspect_sr_judgement(res)
        chk_lookup: dict[str, Any] = {}
        for dom_obj in res.domains.values():
            for ch in dom_obj.checks:
                chk_lookup[ch.check_id] = ch
        for cid, dom_k, qtxt in INSPECT_SR_CHECKS_21:
            ch_obj = chk_lookup.get(cid)
            d_obj = res.domains.get(dom_k)
            ws_chk.append(
                [
                    uid,
                    res.study_id,
                    dom_k,
                    INSPECT_SR_DOMAIN_TITLES.get(dom_k, dom_k),
                    cid,
                    qtxt,
                    ch_obj.response if ch_obj else "Unclear",
                    d_obj.judgement if d_obj else "",
                    ov_j,
                    ch_obj.reviewer_comments if ch_obj else "",
                    ch_obj.verbatim_quote if ch_obj else "",
                    ch_obj.page if (ch_obj and ch_obj.page is not None) else "",
                    "true" if res.human_verified else "false",
                ]
            )
            rr = ws_chk.max_row
            dv_resp.add(ws_chk.cell(rr, 7))
            dv_judg.add(ws_chk.cell(rr, 8))
            dv_judg.add(ws_chk.cell(rr, 9))
            _apply_judgement_style(ws_chk.cell(rr, 8), str(ws_chk.cell(rr, 8).value or ""))
            _apply_judgement_style(ws_chk.cell(rr, 9), ov_j)
    _auto_size_columns(ws_chk)

    # Sheet 3: Forensic_Math_Audit
    ws_for = wb.create_sheet("Forensic_Math_Audit")
    for_headers = ["Unique ID", "Study ID", "Check / Code", "Severity / Status", "Summary", "Forensic Payload JSON"]
    ws_for.append(for_headers)
    _style_header_row(ws_for, 1, len(for_headers))
    ws_for.freeze_panes = "A2"
    for res in results:
        uid = res.unique_id or f"{res.study_id}__inspect_sr"
        for flg in res.flags:
            ws_for.append([uid, res.study_id, flg.code, flg.severity, flg.message, flg.evidence])
        for fk, fval in (res.forensic_audit or {}).items():
            ws_for.append([uid, res.study_id, fk, "AUDIT", "", json.dumps(fval, ensure_ascii=False, default=str)])
    _auto_size_columns(ws_for)

    # Sheet 4: PostPub_Recheck_Log
    ws_rec = wb.create_sheet("PostPub_Recheck_Log")
    rec_headers = [
        "Unique ID",
        "Study ID",
        "Retraction Status",
        "Registration Timing",
        "Initial Check Date",
        "Pre-Sub 1.1 Recheck",
        "Pre-Sub 1.2 Recheck",
        "Post-MA 4.7 Recheck",
        "Recheck Notes",
    ]
    ws_rec.append(rec_headers)
    _style_header_row(ws_rec, 1, len(rec_headers))
    ws_rec.freeze_panes = "A2"
    for res in results:
        uid = res.unique_id or f"{res.study_id}__inspect_sr"
        lg = res.recheck_log
        ws_rec.append(
            [
                uid,
                res.study_id,
                res.retraction_status,
                res.registration_timing,
                lg.initial_check_date,
                lg.presubmission_recheck_1_1_date,
                lg.presubmission_recheck_1_2_date,
                lg.post_meta_analysis_recheck_4_7_date,
                lg.recheck_notes,
            ]
        )
    _auto_size_columns(ws_rec)

    # Sheet 5: Conflicts (always included if supplied, else summary stub)
    if conflicts_report is not None:
        _write_conflicts_sheet(wb, conflicts_report)
    else:
        _write_conflicts_sheet(
            wb,
            AppraisalComparisonReport(tool="inspect_sr", matched_records=len(results), conflict_count=0),
        )

    # Sheet 6: Author_IPD_Log
    ws_ipd = wb.create_sheet("Author_IPD_Log")
    ipd_headers = [
        "Unique ID",
        "Study ID",
        "Authors Contacted",
        "Contact Date",
        "Author Response Summary",
        "IPD Requested",
        "IPD Received",
        "Cochrane Journal Report Status",
        "Journal Report Date",
    ]
    ws_ipd.append(ipd_headers)
    _style_header_row(ws_ipd, 1, len(ipd_headers))
    ws_ipd.freeze_panes = "A2"
    for res in results:
        uid = res.unique_id or f"{res.study_id}__inspect_sr"
        corr = res.correspondence
        ws_ipd.append(
            [
                uid,
                res.study_id,
                "Yes" if corr.authors_contacted else "No",
                corr.contact_date,
                corr.author_response_summary,
                "Yes" if corr.ipd_requested else "No",
                "Yes" if corr.ipd_received else "No",
                corr.cochrane_journal_report_status,
                corr.journal_report_date,
            ]
        )
    _auto_size_columns(ws_ipd)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def export_appraisal_workbook(
    results: Sequence[Any],
    *,
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"],
    out_path: Path | str,
    conflicts_report: Optional[AppraisalComparisonReport] = None,
) -> Path:
    """Dispatch workbook generation for RoB 2.0, ROBINS-I V2, or INSPECT-SR v1.1.2."""
    if tool == "rob2":
        typed_r2 = [
            r if isinstance(r, RoB2Result) else RoB2Result.model_validate(r)
            for r in results
        ]
        return export_rob2_workbook(typed_r2, out_path, conflicts_report=conflicts_report)
    if tool in {"inspect-sr", "inspect_sr"}:
        typed_insp = [
            r if isinstance(r, InspectSRStudyResult) else InspectSRStudyResult.model_validate(r)
            for r in results
        ]
        return export_inspect_sr_workbook(typed_insp, out_path, conflicts_report=conflicts_report)
    typed_ri = [
        r if isinstance(r, RobinsIResult) else RobinsIResult.model_validate(r)
        for r in results
    ]
    return export_robins_i_workbook(typed_ri, out_path, conflicts_report=conflicts_report)


# ---------------------------------------------------------------------------
# Word (.docx) Supplementary Appendix Exporter with w:tblHeader on Every Table
# ---------------------------------------------------------------------------


def _set_repeat_table_header(row: Any) -> Any:
    """Mark a python-docx table row with ``w:tblHeader`` so Word repeats headers across pages."""
    trPr = row._tr.get_or_add_trPr()
    tblHeader = parse_xml(f'<w:tblHeader {nsdecls("w")}/>')
    trPr.append(tblHeader)
    return row


def _shade_docx_cell(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


_DOCX_JUDGEMENT_HEX: dict[str, tuple[str, RGBColor]] = {
    "Low": ("C6EFCE", RGBColor(0x00, 0x61, 0x00)),
    ROBINS_I_V2_LOW_CONFOUNDING: ("C6EFCE", RGBColor(0x00, 0x61, 0x00)),
    "No concerns": ("C6EFCE", RGBColor(0x00, 0x61, 0x00)),
    "PASS": ("C6EFCE", RGBColor(0x00, 0x61, 0x00)),
    "Some concerns": ("FFEB9C", RGBColor(0x9C, 0x65, 0x00)),
    "Moderate": ("FFEB9C", RGBColor(0x9C, 0x65, 0x00)),
    "CONCERN": ("FFEB9C", RGBColor(0x9C, 0x65, 0x00)),
    "High": ("FFC7CE", RGBColor(0x9C, 0x00, 0x06)),
    "Serious": ("FFC7CE", RGBColor(0x9C, 0x00, 0x06)),
    "Serious concerns": ("FFC7CE", RGBColor(0x9C, 0x00, 0x06)),
    "QUARANTINE": ("FFC7CE", RGBColor(0x9C, 0x00, 0x06)),
    "Critical": ("7F0000", RGBColor(0xFF, 0xFF, 0xFF)),
    ROBINS_I_V2_SKIPPED: ("E7E6E6", RGBColor(0x33, 0x33, 0x33)),
    "Not assessed (early termination)": ("E7E6E6", RGBColor(0x33, 0x33, 0x33)),
    "No information": ("D9D9D9", RGBColor(0x33, 0x33, 0x33)),
}


def _populate_header_row(table: Any, headers: Sequence[str]) -> None:
    hdr_row = table.rows[0]
    _set_repeat_table_header(hdr_row)
    for idx, text in enumerate(headers):
        cell = hdr_row.cells[idx]
        _shade_docx_cell(cell, "1F4E78")
        p = cell.paragraphs[0]
        run = p.add_run(str(text))
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def _write_docx_cell(cell: Any, text: str, *, rating: Optional[str] = None, bold: bool = False) -> None:
    p = cell.paragraphs[0]
    run = p.add_run(str(text or ""))
    run.font.size = Pt(9)
    run.bold = bold
    if rating and rating in _DOCX_JUDGEMENT_HEX:
        fill_hex, rgb_col = _DOCX_JUDGEMENT_HEX[rating]
        _shade_docx_cell(cell, fill_hex)
        run.font.color.rgb = rgb_col
        run.bold = True


def export_inspect_sr_docx(
    results: Sequence[InspectSRStudyResult],
    out_path: Path | str,
    *,
    title: Optional[str] = None,
    sensitivity_mode: Literal["strict_primary", "inclusive_primary"] = "strict_primary",
) -> Path:
    """Export official Editable Template for INSPECT-SR Word tables, Characteristics of Studies, and Cochrane journal-reporting letter stubs."""
    typed = [r if isinstance(r, InspectSRStudyResult) else InspectSRStudyResult.model_validate(r) for r in results]
    part = partition_inspect_sr_studies(typed, mode=sensitivity_mode)

    doc = Document()
    for sec in doc.sections:
        sec.left_margin = Inches(0.6)
        sec.right_margin = Inches(0.6)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading(title or "Supplementary Appendix: INSPECT-SR v1.1.2 Trustworthiness Assessments", level=1)
    attr_p = doc.add_paragraph(
        "Trustworthiness evaluation conducted following Wilkinson et al. (BMJ 2026;394:e100611; v1.1.2) "
        "and RAISE responsible AI principles. Assessments reflect methodological trustworthiness for synthesis inclusion, not misconduct determinations."
    )
    attr_p.runs[0].italic = True

    doc.add_heading("1. Study-Level INSPECT-SR Overview Matrix", level=2)
    ov_headers = ["Study ID", "D1 Post-Pub", "D2 Conduct", "D3 Text/Figs", "D4 Results", "Overall Judgement", "Early Term", "Synthesis Routing"]
    ov_tbl = doc.add_table(rows=1, cols=len(ov_headers))
    ov_tbl.style = "Table Grid"
    _populate_header_row(ov_tbl, ov_headers)
    prim_set = set(part.primary_analysis_ids)
    for res in typed:
        ov_j = resolve_inspect_sr_judgement(res)
        rc = ov_tbl.add_row().cells
        _write_docx_cell(rc[0], res.study_id)
        for ci, dk in enumerate(INSPECT_SR_DOMAINS, start=1):
            d_val = str(res.domains[dk].judgement) if dk in res.domains else "Unclear"
            _write_docx_cell(rc[ci], d_val, rating=d_val)
        _write_docx_cell(rc[5], ov_j, rating=ov_j)
        _write_docx_cell(rc[6], f"Yes ({res.early_termination_check})" if res.early_terminated else "No")
        routing = "Excluded (Serious concerns)" if ov_j == "Serious concerns" else ("Primary" if res.study_id in prim_set else "Sensitivity only")
        _write_docx_cell(rc[7], routing)

    doc.add_heading("2. Per-Study Official INSPECT-SR Editable Templates (21 Checks)", level=2)
    for s_idx, res in enumerate(typed, start=1):
        ov_j = resolve_inspect_sr_judgement(res)
        doc.add_heading(f"2.{s_idx} {res.study_id} ({ov_j})", level=3)

        chk_lookup: dict[str, Any] = {}
        for dom_obj in res.domains.values():
            for ch in dom_obj.checks:
                chk_lookup[ch.check_id] = ch

        # Table A: Domains 1-3 (matching Editable template for INSPECT-SR.docx Table 0)
        tbl_1_3 = doc.add_table(rows=1, cols=4)
        tbl_1_3.style = "Table Grid"
        _populate_header_row(tbl_1_3, ["Domain", "Check", "Reviewer comments", "Response"])
        for dk in ("D1_post_publication", "D2_conduct_governance", "D3_text_figures"):
            d_title = INSPECT_SR_DOMAIN_TITLES[dk].replace("Domain 1: ", "").replace("Domain 2: ", "").replace("Domain 3: ", "")
            d_obj = res.domains.get(dk)
            for cid, d_key, qtxt in INSPECT_SR_CHECKS_21:
                if d_key != dk:
                    continue
                ch = chk_lookup.get(cid)
                rc = tbl_1_3.add_row().cells
                _write_docx_cell(rc[0], d_title)
                _write_docx_cell(rc[1], qtxt)
                _write_docx_cell(rc[2], ch.reviewer_comments if ch else "")
                _write_docx_cell(rc[3], ch.response if ch else "Unclear")
            rc_j = tbl_1_3.add_row().cells
            dj_val = str(d_obj.judgement) if d_obj else "Unclear"
            _write_docx_cell(rc_j[0], "")
            _write_docx_cell(rc_j[1], "Overall domain judgement", bold=True)
            _write_docx_cell(rc_j[2], d_obj.rationale if d_obj else "")
            _write_docx_cell(rc_j[3], dj_val, rating=dj_val)

        # Table B: Domain 4 + Overall Study Judgement (matching Editable template Table 1)
        tbl_4 = doc.add_table(rows=1, cols=4)
        tbl_4.style = "Table Grid"
        _populate_header_row(tbl_4, ["Domain", "Check", "Reviewer comments", "Response"])
        d4_title = "Inspecting results in the study"
        d4_obj = res.domains.get("D4_results")
        for cid, d_key, qtxt in INSPECT_SR_CHECKS_21:
            if d_key != "D4_results":
                continue
            ch = chk_lookup.get(cid)
            rc = tbl_4.add_row().cells
            _write_docx_cell(rc[0], d4_title)
            _write_docx_cell(rc[1], qtxt)
            _write_docx_cell(rc[2], ch.reviewer_comments if ch else "")
            _write_docx_cell(rc[3], ch.response if ch else "Unclear")
        rc_d4 = tbl_4.add_row().cells
        d4_j = str(d4_obj.judgement) if d4_obj else "Unclear"
        _write_docx_cell(rc_d4[0], "")
        _write_docx_cell(rc_d4[1], "Overall domain judgement", bold=True)
        _write_docx_cell(rc_d4[2], d4_obj.rationale if d4_obj else "")
        _write_docx_cell(rc_d4[3], d4_j, rating=d4_j)

        rc_ov = tbl_4.add_row().cells
        _write_docx_cell(rc_ov[0], "")
        _write_docx_cell(rc_ov[1], "Overall study judgement", bold=True)
        _write_docx_cell(rc_ov[2], res.overall_justification)
        _write_docx_cell(rc_ov[3], ov_j, rating=ov_j)

    doc.add_heading("3. Characteristics of Included & Excluded Studies Trustworthiness Summary", level=2)
    char_tbl = doc.add_table(rows=1, cols=4)
    char_tbl.style = "Table Grid"
    _populate_header_row(char_tbl, ["Study ID", "Status", "Routing", "Summary Basis & Author Correspondence"])
    for res in typed:
        ov_j = resolve_inspect_sr_judgement(res)
        rc = char_tbl.add_row().cells
        section = "Excluded Studies" if ov_j == "Serious concerns" else "Included Studies"
        _write_docx_cell(rc[0], res.study_id)
        _write_docx_cell(rc[1], ov_j, rating=ov_j)
        _write_docx_cell(rc[2], section)
        corr_txt = f" Authors contacted: {'Yes' if res.correspondence.authors_contacted else 'No'}."
        _write_docx_cell(rc[3], f"{res.overall_justification}{corr_txt}".strip())

    serious_trials = [r for r in typed if resolve_inspect_sr_judgement(r) == "Serious concerns"]
    if serious_trials:
        doc.add_heading("4. Cochrane Journal-Concern Communication Stub (Serious Concerns Trials)", level=2)
        for sr in serious_trials:
            doc.add_paragraph(
                f"To the Editor-in-Chief: During preparation of an evidence synthesis using INSPECT-SR v1.1.2, "
                f"our review team identified potential methodological/data integrity concerns warranting editorial verification "
                f"for '{sr.study_id}' ({sr.reference or 'reference unrecorded'}). Basis: {sr.overall_justification}. "
                "No attribution of misconduct or intent is made; we respectfully request editorial clarification or raw data verification."
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


def export_appraisal_docx(
    results: Sequence[Any],
    *,
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"],
    out_path: Path | str,
    title: Optional[str] = None,
) -> Path:
    """Generate submission-ready supplementary ``.docx`` appendix with repeating ``w:tblHeader``."""
    if tool in {"inspect-sr", "inspect_sr"}:
        typed_insp = [
            r if isinstance(r, InspectSRStudyResult) else InspectSRStudyResult.model_validate(r)
            for r in results
        ]
        return export_inspect_sr_docx(typed_insp, out_path, title=title)

    doc = Document()
    for sec in doc.sections:
        sec.left_margin = Inches(0.6)
        sec.right_margin = Inches(0.6)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10)

    is_rob2 = tool == "rob2"
    heading_title = title or (
        "Supplementary Appendix: Cochrane RoB 2.0 Assessments"
        if is_rob2
        else "Supplementary Appendix: ROBINS-I V2 (Nov 2025) Assessments"
    )
    doc.add_heading(heading_title, level=1)
    attribution = (
        "Structured assessment summary generated from Higgins et al. (2019), "
        "Sterne et al. (2019), and riskofbias.info."
        if is_rob2
        else "Structured assessment summary generated from Sterne et al. (2025), "
        "Higgins et al., and riskofbias.info (ROBINS-I V2, 20 November 2025)."
    )
    attr_p = doc.add_paragraph(attribution)
    attr_p.runs[0].italic = True

    if not results:
        doc.add_paragraph("No assessments recorded.")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out))
        return out

    # Master Overview Table
    doc.add_heading("1. Summary Matrix of Judgements", level=2)
    if is_rob2:
        typed_r2 = [r if isinstance(r, RoB2Result) else RoB2Result.model_validate(r) for r in results]
        ov_headers = ["Study ID (Unique ID)", "Outcome", "Aim", "Weight", "D1", "D2", "D3", "D4", "D5", "Overall"]
        tbl = doc.add_table(rows=1, cols=len(ov_headers))
        tbl.style = "Table Grid"
        _populate_header_row(tbl, ov_headers)
        for rec in typed_r2:
            row_cells = tbl.add_row().cells
            uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
            _write_docx_cell(row_cells[0], f"{rec.study_id}\n[{uid}]")
            _write_docx_cell(row_cells[1], rec.outcome)
            _write_docx_cell(row_cells[2], "PP" if rec.effect_of_interest == "adhering" else "ITT")
            _write_docx_cell(row_cells[3], f"{rec.weight:g}")
            for i, dom in enumerate(ROB2_DOMAINS, start=4):
                d_obj = rec.domains.get(dom)
                r_val = str(d_obj.assessor_judgement or d_obj.rating) if d_obj else ""
                _write_docx_cell(row_cells[i], r_val, rating=r_val)
            ov_val = str(rec.assessor_overall or rec.overall_rating)
            _write_docx_cell(row_cells[9], ov_val, rating=ov_val)

        doc.add_heading("2. Per-Study Detailed Assessment Forms", level=2)
        for idx, rec in enumerate(typed_r2, start=1):
            uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
            doc.add_heading(f"2.{idx} {rec.study_id} — {rec.outcome}", level=3)

            # Metadata Table (with header row)
            meta_tbl = doc.add_table(rows=1, cols=2)
            meta_tbl.style = "Table Grid"
            _populate_header_row(meta_tbl, ["Field", "Recorded Study Detail"])
            meta_items = [
                ("Unique ID / Assessor", f"{uid} | {rec.assessor or 'Unspecified'}"),
                ("Reference / Design", f"{rec.reference or 'Unspecified'} | {rec.study_design}"),
                ("Experimental vs Comparator", f"{rec.experimental or '-'} vs {rec.comparator or '-'}"),
                ("Numerical Result / Aim", f"{rec.results_text or '-'} | {rec.aim}"),
                ("Analysis Weight / Sources", f"{rec.weight:g} | {', '.join(rec.sources) or 'Journal article'}"),
            ]
            for fk, fv in meta_items:
                rc = meta_tbl.add_row().cells
                _write_docx_cell(rc[0], fk, bold=True)
                _write_docx_cell(rc[1], fv)

            catalog = ROB2_QUESTIONS_PP if rec.effect_of_interest == "adhering" else ROB2_QUESTIONS
            ans_lookup: dict[str, Any] = {}
            for dom_obj in rec.domains.values():
                for sa in dom_obj.signaling_answers:
                    ans_lookup[sa.question_id] = sa

            sig_tbl = doc.add_table(rows=1, cols=5)
            sig_tbl.style = "Table Grid"
            _populate_header_row(sig_tbl, ["Domain / Item", "Prompt / Criterion", "Response", "Verbatim Quote & Page", "Notes / Judgement"])
            for dom in ROB2_DOMAINS:
                for qid, d_key, qtxt in catalog:
                    if d_key != dom:
                        continue
                    sa = ans_lookup.get(qid)
                    rc = sig_tbl.add_row().cells
                    _write_docx_cell(rc[0], f"{dom} [{qid}]")
                    _write_docx_cell(rc[1], qtxt)
                    _write_docx_cell(rc[2], sa.answer if sa else "")
                    q_loc = f'"{sa.verbatim_quote}" (p. {sa.page})' if (sa and sa.verbatim_quote) else ""
                    _write_docx_cell(rc[3], q_loc)
                    _write_docx_cell(rc[4], sa.rationale if sa else "")

                d_obj = rec.domains.get(dom)
                if d_obj is not None:
                    rc = sig_tbl.add_row().cells
                    eff_r = str(d_obj.assessor_judgement or d_obj.rating)
                    _write_docx_cell(rc[0], f"{dom} Judgement", bold=True)
                    _write_docx_cell(rc[1], ROB2_DOMAIN_LABELS.get(dom, dom), bold=True)
                    _write_docx_cell(rc[2], eff_r, rating=eff_r)
                    _write_docx_cell(rc[3], f"Algo: {d_obj.algorithm_judgement} | Dir: {d_obj.predicted_direction_of_bias or 'Unassigned'}")
                    _write_docx_cell(rc[4], d_obj.override_justification or d_obj.domain_note)

            ov_row = sig_tbl.add_row().cells
            ov_r = str(rec.assessor_overall or rec.overall_rating)
            _write_docx_cell(ov_row[0], "Overall Bias", bold=True)
            _write_docx_cell(ov_row[1], "Overall RoB 2 Judgement", bold=True)
            _write_docx_cell(ov_row[2], ov_r, rating=ov_r)
            _write_docx_cell(ov_row[3], f"Algo: {rec.algorithm_overall} | Dir: {rec.predicted_direction_of_bias or 'Unassigned'}")
            _write_docx_cell(ov_row[4], rec.override_justification or rec.overall_note)

    else:
        typed_ri = [r if isinstance(r, RobinsIResult) else RobinsIResult.model_validate(r) for r in results]
        ov_headers = ["Study ID (Unique ID)", "Outcome", "Variant", "Weight", "D1", "D2", "D3", "D4", "D5", "D6", "Overall"]
        tbl = doc.add_table(rows=1, cols=len(ov_headers))
        tbl.style = "Table Grid"
        _populate_header_row(tbl, ov_headers)
        for rec in typed_ri:
            row_cells = tbl.add_row().cells
            uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
            _write_docx_cell(row_cells[0], f"{rec.study_id}\n[{uid}]")
            _write_docx_cell(row_cells[1], rec.outcome)
            _write_docx_cell(row_cells[2], f"Var {rec.variant}")
            _write_docx_cell(row_cells[3], f"{rec.weight:g}")
            for i, dom in enumerate(ROBINS_I_V2_DOMAINS, start=4):
                d_obj = rec.domains.get(dom)
                r_val = str(d_obj.assessor_judgement or d_obj.rating) if d_obj else ""
                short_lbl = "Low (unconf.)" if r_val == ROBINS_I_V2_LOW_CONFOUNDING else r_val
                _write_docx_cell(row_cells[i], short_lbl, rating=r_val)
            ov_val = str(rec.assessor_overall or rec.overall_rating)
            short_ov = "Low (unconf.)" if ov_val == ROBINS_I_V2_LOW_CONFOUNDING else ov_val
            _write_docx_cell(row_cells[10], short_ov, rating=ov_val)

        doc.add_heading("2. Per-Study Detailed ROBINS-I V2 Forms", level=2)
        for idx, rec in enumerate(typed_ri, start=1):
            uid = rec.unique_id or f"{rec.study_id}__{rec.outcome}"
            doc.add_heading(f"2.{idx} {rec.study_id} — {rec.outcome}", level=3)

            pre_tbl = doc.add_table(rows=1, cols=2)
            pre_tbl.style = "Table Grid"
            _populate_header_row(pre_tbl, ["Preliminary Item", "Recorded Detail"])
            p = rec.preliminary
            pre_items = [
                ("Unique ID / Assessor", f"{uid} | {rec.assessor or 'Unspecified'}"),
                ("A1–A3 Target Result", f"{p.numerical_result or '-'} | {rec.outcome} | {p.result_details or ''}"),
                ("B1–B3 Screening Gate", f"B1={p.b1_attempted_confounding_control}, B2={p.b2_sufficient_confounding_concern}, B3={p.b3_inappropriate_outcome_measurement} (Stop={rec.early_critical_stop})"),
                ("C1–C4 Target Trial", f"C1={p.c1_participants_eligibility or '-'} | C2={p.c2_intervention_strategy or '-'} vs C3={p.c3_comparator_strategy or '-'} | Variant {rec.variant}"),
                ("P1 Confounders / D Sources", f"{', '.join(p.pre_specified_confounders or rec.pre_specified_confounders) or 'None'} | {', '.join(p.information_sources) or 'Journal article'}"),
            ]
            for fk, fv in pre_items:
                rc = pre_tbl.add_row().cells
                _write_docx_cell(rc[0], fk, bold=True)
                _write_docx_cell(rc[1], fv)

            if rec.confounding_factors:
                doc.add_paragraph("Confounding Factors Evaluation Table").runs[0].bold = True
                cf_tbl = doc.add_table(rows=1, cols=7)
                cf_tbl.style = "Table Grid"
                _populate_header_row(
                    cf_tbl,
                    ["Category", "Factor", "Variables", "Controlled", "Valid/Reliable", "Unnecessary", "Quote & Bias Dir."],
                )
                for cf in rec.confounding_factors:
                    rc = cf_tbl.add_row().cells
                    _write_docx_cell(rc[0], cf.category)
                    _write_docx_cell(rc[1], cf.confounding_factor)
                    _write_docx_cell(rc[2], cf.measured_variables)
                    _write_docx_cell(rc[3], cf.controlled)
                    _write_docx_cell(rc[4], cf.measured_validly_reliably)
                    _write_docx_cell(rc[5], cf.evidence_unnecessary)
                    qtxt = f'"{cf.verbatim_quote}" (p.{cf.page}) ' if cf.verbatim_quote else ""
                    _write_docx_cell(rc[6], f"{qtxt}{cf.optional_bias_direction}".strip())

            catalog = ROBINS_I_V2_QUESTIONS_B if rec.variant == "B" else ROBINS_I_V2_QUESTIONS_A
            ans_lookup = {}
            for dom_obj in rec.domains.values():
                for sa in dom_obj.signaling_answers:
                    ans_lookup[sa.question_id] = sa

            sig_tbl = doc.add_table(rows=1, cols=5)
            sig_tbl.style = "Table Grid"
            _populate_header_row(sig_tbl, ["Domain / Item", "Signalling Question", "Response", "Verbatim Quote & Page", "Notes / Judgement"])
            for dom in ROBINS_I_V2_DOMAINS:
                if not rec.early_critical_stop:
                    for qid, d_key, qtxt in catalog:
                        if d_key != dom:
                            continue
                        sa = ans_lookup.get(qid)
                        rc = sig_tbl.add_row().cells
                        _write_docx_cell(rc[0], f"{dom} [{qid}]")
                        _write_docx_cell(rc[1], qtxt)
                        _write_docx_cell(rc[2], sa.answer if sa else "")
                        q_loc = f'"{sa.verbatim_quote}" (p. {sa.page})' if (sa and sa.verbatim_quote) else ""
                        _write_docx_cell(rc[3], q_loc)
                        _write_docx_cell(rc[4], sa.rationale if sa else "")

                d_obj = rec.domains.get(dom)
                if d_obj is not None:
                    rc = sig_tbl.add_row().cells
                    eff_r = str(d_obj.assessor_judgement or d_obj.rating)
                    _write_docx_cell(rc[0], f"{dom} Judgement", bold=True)
                    _write_docx_cell(rc[1], ROBINS_I_V2_DOMAIN_LABELS.get(dom, dom), bold=True)
                    _write_docx_cell(rc[2], eff_r, rating=eff_r)
                    _write_docx_cell(rc[3], f"Algo: {d_obj.algorithm_judgement} | Dir: {d_obj.predicted_direction_of_bias or 'Unassigned'}")
                    _write_docx_cell(rc[4], d_obj.override_justification or d_obj.domain_note)

            ov_row = sig_tbl.add_row().cells
            ov_r = str(rec.assessor_overall or rec.overall_rating)
            _write_docx_cell(ov_row[0], "Overall Bias", bold=True)
            _write_docx_cell(ov_row[1], "Overall ROBINS-I V2 Judgement", bold=True)
            _write_docx_cell(ov_row[2], ov_r, rating=ov_r)
            _write_docx_cell(ov_row[3], f"Algo: {rec.algorithm_overall} | Dir: {rec.predicted_direction_of_bias or 'Unassigned'}")
            _write_docx_cell(ov_row[4], rec.override_justification or rec.early_critical_reason or rec.additive_escalation_note)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out
