"""GRADE Summary of Findings (SoF), Evidence Profile, and iSoF Exporters (.xlsx / .docx / .html).

Produces Cochrane Handbook Ch. 14/15 publication deliverables:
- Excel (.xlsx): Summary_of_Findings (Cochrane Fig. 14.1.b preferred & Fig. 14.1.a classic toggles,
  #002D64 header navy, certainty symbols, deduplicated EXPLANATIONS), Evidence_Profile,
  Indirectness_Matrix, Decision_Thresholds, Conflicts (#FF9696 + kappa), Informative_Statements.
- Word (.docx): Formatted SoF + Evidence Profile + deduplicated footnotes + auto-drafted
  Results & Plain Language Summary narrative with repeating w:tblHeader on EVERY table.
- Interactive SoF (iSoF .html): Standalone offline HTML with baseline-risk stratum toggles,
  expandable domain rationale drawers, threshold badges, and zero external dependencies.
"""

from __future__ import annotations

import html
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

from meddraft_ai.appraisal.common import CONFLICT_HIGHLIGHT_HEX, AppraisalComparisonReport
from meddraft_ai.synthesis.grade_engine import (
    GRADEOutcomeProfile,
    GRADEPicoHeader,
    GRADESummaryOfFindingsTable,
    compile_sof_footnotes,
    generate_santesso_statement,
    lint_grade_footnotes,
)
from meddraft_ai.synthesis.grade_stats import MANDATORY_ACR_FOOTNOTE


_COCHRANE_NAVY = "002D64"
_NAVY_FILL = PatternFill("solid", fgColor=_COCHRANE_NAVY)
_NAVY_FONT = Font(bold=True, color="FFFFFF")
_ALT_FILL = PatternFill("solid", fgColor="EDF2F8")
_SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
_SUB_FONT = Font(bold=True, color=_COCHRANE_NAVY)
_THIN = Side(style="thin", color="BFBFBF")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)

_CERTAINTY_FILLS: dict[str, tuple[str, str]] = {
    "High": ("C6EFCE", "006100"),
    "Moderate": ("E2EFDA", "2E6B1E"),
    "Low": ("FFEB9C", "9C6500"),
    "Very Low": ("FFC7CE", "9C0006"),
}


def _coerce_sof(
    sof_or_profiles: GRADESummaryOfFindingsTable | Sequence[GRADEOutcomeProfile],
    *,
    pico: Optional[GRADEPicoHeader] = None,
) -> GRADESummaryOfFindingsTable:
    if isinstance(sof_or_profiles, GRADESummaryOfFindingsTable):
        sof = sof_or_profiles.model_copy(deep=True)
    else:
        profs = list(sof_or_profiles)
        sof = GRADESummaryOfFindingsTable(
            mode="systematic_review",
            pico=pico or GRADEPicoHeader(),
            outcomes=profs,
        )

    profs_copy = list(sof.outcomes)
    if not sof.compiled_footnotes:
        sof.compiled_footnotes = compile_sof_footnotes(profs_copy)
    for idx, p in enumerate(profs_copy):
        if not p.informative_statement or not p.plain_language_summary:
            sof_c, pls = generate_santesso_statement(
                p,
                intervention=sof.pico.intervention,
                comparator=sof.pico.comparator,
            )
            profs_copy[idx] = p.model_copy(
                update={
                    "informative_statement": p.informative_statement or sof_c,
                    "plain_language_summary": p.plain_language_summary or pls,
                }
            )
    sof.outcomes = profs_copy
    if not sof.footnote_lint_issues:
        sof.footnote_lint_issues = lint_grade_footnotes(sof.outcomes, sof.compiled_footnotes)
    return sof


def _style_header(ws: Any, row_idx: int, col_count: int) -> None:
    for c in range(1, col_count + 1):
        cell = ws.cell(row_idx, c)
        cell.fill = _NAVY_FILL
        cell.font = _NAVY_FONT
        cell.border = _BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _auto_size(ws: Any, min_w: int = 12, max_w: int = 46) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = min_w
        for cell in col:
            txt = str(cell.value or "")
            longest = max((len(line) for line in txt.splitlines()), default=0)
            if longest + 3 > max_len:
                max_len = min(max_w, longest + 3)
        ws.column_dimensions[col_letter].width = max_len


def _certainty_display(prof: GRADEOutcomeProfile) -> str:
    if prof.zero_event:
        return "See comment"
    if prof.no_data_available:
        return "No studies"
    sup = f" ({','.join(prof.footnote_letters)})" if prof.footnote_letters else ""
    return f"{prof.certainty_symbol} {prof.certainty}{sup}"


def _format_outcome_rows_for_sof(prof: GRADEOutcomeProfile) -> list[dict[str, str]]:
    """Build 1 row per outcome (or up to 3 stratified ACR sub-rows)."""
    k_n = f"{prof.total_participants} ({prof.num_studies} {'study' if prof.num_studies == 1 else 'studies'})"
    cert_disp = _certainty_display(prof)
    base_title = f"{prof.outcome}" + (f" [{prof.timeframe}]" if prof.timeframe else "")

    if prof.zero_event:
        return [
            {
                "outcome": base_title,
                "study_info": k_n,
                "assumed": "See comment",
                "corresponding": "See comment",
                "difference": "See comment",
                "relative": "Not estimable",
                "certainty": "See comment",
                "statement": prof.informative_statement or "No events occurred.",
                "certainty_raw": prof.certainty,
            }
        ]

    if prof.no_data_available:
        return [
            {
                "outcome": base_title,
                "study_info": "0 (0 studies)",
                "assumed": "No data",
                "corresponding": "No data",
                "difference": "No data",
                "relative": "-",
                "certainty": "No studies (research gap)",
                "statement": prof.informative_statement,
                "certainty_raw": "",
            }
        ]

    if prof.absolute_effects:
        rows: list[dict[str, str]] = []
        for idx, ae in enumerate(prof.absolute_effects):
            stratum = str(ae.get("stratum_label") or "")
            out_lbl = base_title if idx == 0 else f"  — {stratum}"
            if len(prof.absolute_effects) > 1 and idx == 0 and stratum:
                out_lbl = f"{base_title} ({stratum})"
            rows.append(
                {
                    "outcome": out_lbl,
                    "study_info": k_n if idx == 0 else stratum,
                    "assumed": str(ae.get("assumed_risk_display") or "-"),
                    "corresponding": str(ae.get("corresponding_risk_display") or "-"),
                    "difference": str(ae.get("difference_display") or "-"),
                    "relative": str(ae.get("relative_effect_display") or prof.effect_summary) if idx == 0 else "",
                    "certainty": cert_disp if idx == 0 else "",
                    "statement": prof.informative_statement if idx == 0 else "",
                    "certainty_raw": prof.certainty if idx == 0 else "",
                }
            )
        return rows

    if prof.time_to_event_summary:
        tte = prof.time_to_event_summary
        if tte.get("efs_per_1000") is not None:
            ass_d = f"{round(float(tte['acr_efs']) * 1000):.0f} per 1000 (EFS)"
            cor_d = f"{round(float(tte['efs_per_1000'])):.0f} per 1000"
            diff_d = f"{round((float(tte['efs_intervention']) - float(tte['acr_efs'])) * 1000):+.0f} per 1000"
        elif tte.get("event_risk_per_1000") is not None:
            ass_d = f"{round(float(tte['acr_event']) * 1000):.0f} per 1000"
            cor_d = f"{round(float(tte['event_risk_per_1000'])):.0f} per 1000"
            diff_d = f"{round((float(tte['event_risk_intervention']) - float(tte['acr_event'])) * 1000):+.0f} per 1000"
        else:
            ass_d = f"{tte.get('median_control')} mo (median)"
            cor_d = f"{round(float(tte.get('median_intervention') or 0), 1)} mo"
            diff_d = f"HR {tte['hr']:.2f}"
        return [
            {
                "outcome": base_title,
                "study_info": k_n,
                "assumed": ass_d,
                "corresponding": cor_d,
                "difference": diff_d,
                "relative": prof.effect_summary,
                "certainty": cert_disp,
                "statement": prof.informative_statement,
                "certainty_raw": prof.certainty,
            }
        ]

    # Continuous / Narrative
    scale_note = ""
    if prof.continuous_backtransform:
        bt = prof.continuous_backtransform
        if bt.get("md") is not None:
            scale_note = f"MD {bt['md']:.2f}" + (f" ({bt['mid_units']:.2f} MID units)" if bt.get("mid_units") is not None else "")
    return [
        {
            "outcome": base_title,
            "study_info": k_n,
            "assumed": "Continuous / narrative comparator baseline",
            "corresponding": scale_note or prof.effect_summary,
            "difference": scale_note or prof.effect_summary,
            "relative": "-" if prof.effect_measure in {"MD", "SMD"} else prof.effect_summary,
            "certainty": cert_disp,
            "statement": prof.informative_statement,
            "certainty_raw": prof.certainty,
        }
    ]


def export_grade_workbook(
    sof_or_profiles: GRADESummaryOfFindingsTable | Sequence[GRADEOutcomeProfile],
    out_path: Path | str,
    *,
    pico: Optional[GRADEPicoHeader] = None,
    format_style: Literal["preferred", "classic"] = "preferred",
    conflicts_report: Optional[AppraisalComparisonReport] = None,
) -> Path:
    """Export 6-tab Cochrane GRADE Summary of Findings & Evidence Profile ``.xlsx`` workbook."""
    sof = _coerce_sof(sof_or_profiles, pico=pico)
    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # Sheet 1: Summary_of_Findings (Preferred Fig. 14.1.b or Classic Fig. 14.1.a)
    # ------------------------------------------------------------------
    ws_sof = wb.active
    ws_sof.title = "Summary_of_Findings"
    ws_sof.append([f"{sof.pico.comparison_title}"])
    ws_sof.cell(1, 1).font = Font(bold=True, size=12, color=_COCHRANE_NAVY)
    ws_sof.append([
        f"Patient or population: {sof.pico.population or '-'} | Setting: {sof.pico.setting or '-'} | "
        f"Intervention: {sof.pico.intervention} | Comparison: {sof.pico.comparator}"
        + (f" | Timeframe: {sof.pico.timeframe}" if sof.pico.timeframe else "")
    ])
    ws_sof.append([])

    if format_style == "preferred":
        headers = [
            "Outcomes",
            "Study results & measurements",
            f"Assumed risk: {sof.pico.comparator}*",
            f"Corresponding risk: {sof.pico.intervention}*",
            "Absolute Difference",
            "Certainty of the evidence (GRADE)",
            "Plain language summary / What happens",
        ]
    else:
        headers = [
            "Outcomes",
            f"Assumed risk ({sof.pico.comparator})*",
            f"Corresponding risk ({sof.pico.intervention})* (95% CI)",
            "Relative effect (95% CI)",
            "No. of participants (studies)",
            "Certainty of the evidence (GRADE)",
            "Comments",
        ]

    hdr_row = ws_sof.max_row + 1
    ws_sof.append(headers)
    _style_header(ws_sof, hdr_row, len(headers))
    ws_sof.freeze_panes = f"A{hdr_row + 1}"

    for prof in sof.outcomes:
        for rdict in _format_outcome_rows_for_sof(prof):
            if format_style == "preferred":
                row_vals = [
                    rdict["outcome"],
                    f"{rdict['relative']}\nBased on data from {rdict['study_info']}".strip(),
                    rdict["assumed"],
                    rdict["corresponding"],
                    rdict["difference"],
                    rdict["certainty"],
                    rdict["statement"],
                ]
            else:
                row_vals = [
                    rdict["outcome"],
                    rdict["assumed"],
                    rdict["corresponding"],
                    rdict["relative"],
                    rdict["study_info"],
                    rdict["certainty"],
                    rdict["statement"],
                ]
            ws_sof.append(row_vals)
            rr = ws_sof.max_row
            for c in range(1, len(headers) + 1):
                cell = ws_sof.cell(rr, c)
                cell.border = _BORDER
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            cert_raw = rdict.get("certainty_raw") or ""
            if cert_raw in _CERTAINTY_FILLS:
                bg, fg = _CERTAINTY_FILLS[cert_raw]
                ws_sof.cell(rr, 6).fill = PatternFill("solid", fgColor=bg)
                ws_sof.cell(rr, 6).font = Font(bold=True, color=fg)

    ws_sof.append([])
    ws_sof.append([MANDATORY_ACR_FOOTNOTE])
    ws_sof.append(["EXPLANATIONS"])
    ws_sof.cell(ws_sof.max_row, 1).font = Font(bold=True, color=_COCHRANE_NAVY)
    for ltr, txt in sof.compiled_footnotes.items():
        ws_sof.append([f"{ltr}: {txt}"])
    if not sof.compiled_footnotes:
        ws_sof.append(["No domain downgrades or upgrades requiring footnote explanations."])

    if sof.mode == "guideline":
        ws_sof.append([])
        ws_sof.append(["Guideline Mode Overall Certainty Across Critical Outcomes", sof.overall_certainty_across_outcomes or "None"])
        if sof.good_practice_statements:
            ws_sof.append(["Good Practice Statements (Ungraded per GRADE Book 2026):", f"{len(sof.good_practice_statements)} statement(s)"])
    _auto_size(ws_sof)

    # ------------------------------------------------------------------
    # Sheet 2: Evidence_Profile
    # ------------------------------------------------------------------
    ws_ep = wb.create_sheet("Evidence_Profile")
    ep_headers = [
        "Outcome",
        "Importance (1-9)",
        "Category",
        "Design",
        "Pathway",
        "Studies (k)",
        "Participants (N)",
        "RoB",
        "Inconsistency",
        "Indirectness",
        "Imprecision",
        "Pub Bias",
        "Upgrading",
        "Effect Summary",
        "Certainty (GRADE)",
        "Human Verified",
        "Double-Counting Warnings",
        "Explanations",
    ]
    ws_ep.append(ep_headers)
    _style_header(ws_ep, 1, len(ep_headers))
    ws_ep.freeze_panes = "A2"
    for prof in sof.outcomes:
        up_sum = sum(u.adjustment for u in prof.upgrades.values())
        ws_ep.append(
            [
                prof.outcome,
                f"{prof.importance_score} ({prof.importance_class})",
                prof.outcome_category,
                prof.study_design,
                prof.nrsi_pathway,
                prof.num_studies,
                prof.total_participants,
                f"{prof.downgrades['risk_of_bias'].rating} ({prof.downgrades['risk_of_bias'].adjustment:+d})",
                f"{prof.downgrades['inconsistency'].rating} ({prof.downgrades['inconsistency'].adjustment:+d})",
                f"{prof.downgrades['indirectness'].rating} ({prof.downgrades['indirectness'].adjustment:+d})",
                f"{prof.downgrades['imprecision'].rating} ({prof.downgrades['imprecision'].adjustment:+d})",
                f"{prof.downgrades['publication_bias'].rating} ({prof.downgrades['publication_bias'].adjustment:+d})",
                f"+{up_sum}" if up_sum else "None",
                prof.effect_summary,
                f"{prof.certainty_symbol} {prof.certainty}",
                "true" if prof.human_verified else "false",
                " | ".join(prof.double_counting_warnings),
                prof.sof_footnote or "; ".join(prof.domain_justifications.values()),
            ]
        )
        rr = ws_ep.max_row
        for c in range(1, len(ep_headers) + 1):
            ws_ep.cell(rr, c).border = _BORDER
            ws_ep.cell(rr, c).alignment = Alignment(vertical="center", wrap_text=True)
        if prof.certainty in _CERTAINTY_FILLS:
            bg, fg = _CERTAINTY_FILLS[prof.certainty]
            ws_ep.cell(rr, 15).fill = PatternFill("solid", fgColor=bg)
            ws_ep.cell(rr, 15).font = Font(bold=True, color=fg)
    _auto_size(ws_ep)

    # ------------------------------------------------------------------
    # Sheet 3: Indirectness_Matrix (Cochrane Table 14.2.b)
    # ------------------------------------------------------------------
    ws_ind = wb.create_sheet("Indirectness_Matrix")
    ind_headers = [
        "Outcome",
        "Population",
        "Intervention",
        "Comparator",
        "Direct comparison",
        "Outcome / Timeframe",
        "Baseline Risk Uncertainty",
        "NMA Transitivity Concerns",
        "NMA Incoherence P",
        "Overall Indirectness",
        "Notes",
    ]
    ws_ind.append(ind_headers)
    _style_header(ws_ind, 1, len(ind_headers))
    ws_ind.freeze_panes = "A2"
    for prof in sof.outcomes:
        m = prof.indirectness_matrix
        dj = prof.downgrades["indirectness"]
        ws_ind.append(
            [
                prof.outcome,
                m.population if m else "Not structured",
                m.intervention if m else "Not structured",
                m.comparator if m else "Not structured",
                m.direct_comparison if m else "Not structured",
                m.outcome_surrogate_timeframe if m else "Not structured",
                m.baseline_risk_uncertainty if m else "Low",
                "Yes" if (m and m.nma_transitivity_concerns) else "No",
                m.nma_incoherence_p if (m and m.nma_incoherence_p is not None) else "",
                f"{dj.rating} ({dj.adjustment:+d})",
                (m.notes if m else "") or dj.reason,
            ]
        )
    _auto_size(ws_ind)

    # ------------------------------------------------------------------
    # Sheet 4: Decision_Thresholds (GRADE Book 2026 / Guidance 42)
    # ------------------------------------------------------------------
    ws_th = wb.create_sheet("Decision_Thresholds")
    th_headers = [
        "Outcome",
        "Approach",
        "Threshold Count",
        "Utility Change (u)",
        "Trivial / Small",
        "Small / Moderate",
        "Moderate / Large",
        "Timeframe",
        "Target of Certainty Range",
        "Calibration Warnings",
        "Alternative Threshold Sets JSON",
    ]
    ws_th.append(th_headers)
    _style_header(ws_th, 1, len(th_headers))
    ws_th.freeze_panes = "A2"
    for prof in sof.outcomes:
        t = prof.decision_thresholds
        ws_th.append(
            [
                prof.outcome,
                t.approach if t else "None specified",
                t.threshold_count if t else "",
                t.utility_change if (t and t.utility_change is not None) else "",
                t.trivial_small if t else "",
                t.small_moderate if t else "",
                t.moderate_large if t else "",
                t.timeframe if t else prof.timeframe,
                prof.target_of_certainty_range,
                " | ".join(t.calibration_warnings) if t else "",
                json.dumps([a.model_dump(mode="json") for a in t.alternative_sets]) if (t and t.alternative_sets) else "",
            ]
        )
    _auto_size(ws_th)

    # ------------------------------------------------------------------
    # Sheet 5: Conflicts (#FF9696 + Cohen's kappa)
    # ------------------------------------------------------------------
    ws_cf = wb.create_sheet("Conflicts")
    cf_headers = [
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
    ws_cf.append(cf_headers)
    _style_header(ws_cf, 1, len(cf_headers))
    ws_cf.freeze_panes = "A2"
    if conflicts_report is None:
        ws_cf.append(["NO_COMPARISON_RUN", "-", "-", "grade", "-", "-", "Single-reviewer export", "", "", "", ""])
    elif not conflicts_report.conflicts:
        ws_cf.append(["ALL_MATCHED", "-", "-", "grade", "-", "-", "No conflicts detected", f"Matched: {conflicts_report.matched_records}", "", "", ""])
    else:
        cfill = PatternFill("solid", fgColor=CONFLICT_HIGHLIGHT_HEX)
        for c in conflicts_report.conflicts:
            ws_cf.append([
                c.unique_id, c.study_id, c.outcome, c.tool, c.field_type, c.field_name,
                c.reviewer_1_value, c.reviewer_2_value, c.consensus_value, c.resolved_by, c.resolution_notes,
            ])
            rr = ws_cf.max_row
            ws_cf.cell(rr, 7).fill = cfill
            ws_cf.cell(rr, 8).fill = cfill
            ws_cf.cell(rr, 7).font = Font(bold=True, color="000000")
            ws_cf.cell(rr, 8).font = Font(bold=True, color="000000")
        ws_cf.append([])
        ws_cf.append([
            "RECONCILIATION_METRICS",
            f"Matched: {conflicts_report.matched_records}",
            f"Conflicts: {conflicts_report.conflict_count}",
            f"Unresolved: {conflicts_report.unresolved_conflict_count}",
            f"Agreement (%): {conflicts_report.exact_agreement_pct}",
            f"Weighted Kappa: {conflicts_report.weighted_kappa}",
            ", ".join(conflicts_report.kappa_scale),
        ])
    _auto_size(ws_cf)

    # ------------------------------------------------------------------
    # Sheet 6: Informative_Statements (Santesso / Ch. 15.6)
    # ------------------------------------------------------------------
    ws_st = wb.create_sheet("Informative_Statements")
    st_headers = [
        "Outcome",
        "Certainty (GRADE)",
        "Target / Magnitude Range",
        "SoF Comment Statement",
        "Plain Language Summary (PLS) Statement",
    ]
    ws_st.append(st_headers)
    _style_header(ws_st, 1, len(st_headers))
    ws_st.freeze_panes = "A2"
    for prof in sof.outcomes:
        ws_st.append([
            prof.outcome,
            f"{prof.certainty_symbol} {prof.certainty}",
            prof.target_of_certainty_range or prof.effect_summary,
            prof.informative_statement,
            prof.plain_language_summary,
        ])
    _auto_size(ws_st)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def _set_tbl_header(row: Any) -> Any:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    return row


def _shade_docx(cell: Any, hex_col: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_col}"/>'))


def _docx_header_row(table: Any, headers: Sequence[str], hex_col: str = _COCHRANE_NAVY) -> None:
    hdr_row = table.rows[0]
    _set_tbl_header(hdr_row)
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        _shade_docx(cell, hex_col)
        r = cell.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def export_grade_docx(
    sof_or_profiles: GRADESummaryOfFindingsTable | Sequence[GRADEOutcomeProfile],
    out_path: Path | str,
    *,
    pico: Optional[GRADEPicoHeader] = None,
    format_style: Literal["preferred", "classic"] = "preferred",
) -> Path:
    """Export publication-ready GRADE SoF + Evidence Profile Word ``.docx`` with repeating ``w:tblHeader``."""
    sof = _coerce_sof(sof_or_profiles, pico=pico)
    doc = Document()
    for sec in doc.sections:
        sec.left_margin = Inches(0.55)
        sec.right_margin = Inches(0.55)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading(f"Summary of Findings: {sof.pico.comparison_title}", level=1)
    pico_p = doc.add_paragraph(
        f"Population: {sof.pico.population or '-'} | Setting: {sof.pico.setting or '-'} | "
        f"Intervention: {sof.pico.intervention} | Comparison: {sof.pico.comparator}"
        + (f" | Timeframe: {sof.pico.timeframe}" if sof.pico.timeframe else "")
    )
    pico_p.runs[0].italic = True

    doc.add_heading("1. Summary of Findings Table", level=2)
    sof_headers = (
        [
            "Outcomes",
            "Study results (95% CI)",
            sof.pico.comparator,
            sof.pico.intervention,
            "Absolute Difference",
            "Certainty (GRADE)",
            "What happens",
        ]
        if format_style == "preferred"
        else [
            "Outcomes",
            f"Assumed risk ({sof.pico.comparator})",
            f"Corresponding risk ({sof.pico.intervention})",
            "Relative effect (95% CI)",
            "Participants (studies)",
            "Certainty (GRADE)",
            "Comments",
        ]
    )
    sof_tbl = doc.add_table(rows=1, cols=len(sof_headers))
    sof_tbl.style = "Table Grid"
    _docx_header_row(sof_tbl, sof_headers)

    for prof in sof.outcomes:
        for rdict in _format_outcome_rows_for_sof(prof):
            rc = sof_tbl.add_row().cells
            vals = (
                [
                    rdict["outcome"],
                    f"{rdict['relative']} ({rdict['study_info']})",
                    rdict["assumed"],
                    rdict["corresponding"],
                    rdict["difference"],
                    rdict["certainty"],
                    rdict["statement"],
                ]
                if format_style == "preferred"
                else [
                    rdict["outcome"],
                    rdict["assumed"],
                    rdict["corresponding"],
                    rdict["relative"],
                    rdict["study_info"],
                    rdict["certainty"],
                    rdict["statement"],
                ]
            )
            for ci, v in enumerate(vals):
                run = rc[ci].paragraphs[0].add_run(str(v))
                run.font.size = Pt(8.5)
            craw = rdict.get("certainty_raw") or ""
            if craw in _CERTAINTY_FILLS:
                _shade_docx(rc[5], _CERTAINTY_FILLS[craw][0])

    doc.add_paragraph(MANDATORY_ACR_FOOTNOTE).runs[0].font.size = Pt(8.5)
    if sof.compiled_footnotes:
        doc.add_heading("Explanations", level=3)
        for ltr, txt in sof.compiled_footnotes.items():
            p_fn = doc.add_paragraph(f"{ltr}: {txt}")
            p_fn.runs[0].font.size = Pt(8.5)

    doc.add_heading("2. GRADE Evidence Profile", level=2)
    ep_headers = ["Outcome", "Importance", "k (N)", "RoB", "Incons.", "Indir.", "Imprec.", "Pub Bias", "Upgrade", "Certainty"]
    ep_tbl = doc.add_table(rows=1, cols=len(ep_headers))
    ep_tbl.style = "Table Grid"
    _docx_header_row(ep_tbl, ep_headers)
    for prof in sof.outcomes:
        rc = ep_tbl.add_row().cells
        up_sum = sum(u.adjustment for u in prof.upgrades.values())
        vals = [
            prof.outcome,
            f"{prof.importance_score} ({prof.importance_class})",
            f"{prof.num_studies} ({prof.total_participants})",
            str(prof.downgrades["risk_of_bias"].adjustment),
            f"{prof.downgrades['inconsistency'].rating} ({prof.downgrades['inconsistency'].adjustment})",
            str(prof.downgrades["indirectness"].adjustment),
            str(prof.downgrades["imprecision"].adjustment),
            str(prof.downgrades["publication_bias"].adjustment),
            f"+{up_sum}" if up_sum else "0",
            f"{prof.certainty_symbol} {prof.certainty}",
        ]
        for ci, v in enumerate(vals):
            run = rc[ci].paragraphs[0].add_run(str(v))
            run.font.size = Pt(8.5)
        if prof.certainty in _CERTAINTY_FILLS:
            _shade_docx(rc[9], _CERTAINTY_FILLS[prof.certainty][0])

    doc.add_heading("3. Auto-Drafted Results & Plain Language Summary Statements", level=2)
    for prof in sof.outcomes:
        doc.add_paragraph(f"• {prof.outcome} ({prof.certainty_symbol} {prof.certainty}): {prof.plain_language_summary}")

    if sof.mode == "guideline":
        doc.add_heading("4. Guideline Overall Certainty & Good Practice Statements", level=2)
        doc.add_paragraph(f"Overall Certainty Across Critical Outcomes: {sof.overall_certainty_across_outcomes or 'Not rated'}")
        for gps in sof.good_practice_statements:
            doc.add_paragraph(
                f"Good Practice Statement ({gps.statement_id}, Ungraded per GRADE Book 2026): {gps.statement_text} "
                f"— Rationale [{gps.rationale_category}]: {gps.rationale_text}"
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


def export_grade_isof_html(
    sof_or_profiles: GRADESummaryOfFindingsTable | Sequence[GRADEOutcomeProfile],
    out_path: Path | str,
    *,
    pico: Optional[GRADEPicoHeader] = None,
) -> Path:
    """Export standalone interactive Summary of Findings (iSoF) ``.html`` with stratum switcher."""
    sof = _coerce_sof(sof_or_profiles, pico=pico)

    stratum_names: list[str] = []
    for p in sof.outcomes:
        for ae in p.absolute_effects:
            lbl = str(ae.get("stratum_label") or "").strip()
            if lbl and lbl not in stratum_names:
                stratum_names.append(lbl)
    if not stratum_names:
        stratum_names = ["Default baseline risk"]

    rows_html: list[str] = []
    for idx, prof in enumerate(sof.outcomes):
        effects_json = html.escape(json.dumps(prof.absolute_effects), quote=True)
        default_row = _format_outcome_rows_for_sof(prof)[0]
        dom_details = "".join(
            f"<li><strong>{html.escape(dk)}:</strong> {html.escape(dv.rating)} ({dv.adjustment:+d}) — {html.escape(dv.reason)}</li>"
            for dk, dv in {**prof.downgrades, **prof.upgrades}.items()
        )
        thresh_badge = ""
        if prof.decision_thresholds:
            t = prof.decision_thresholds
            thresh_badge = (
                f"<div class='badge'>Thresholds ({html.escape(t.approach)}, {t.threshold_count}, {html.escape(t.timeframe)}): "
                f"trivial&lt;{t.trivial_small:g} | mod&ge;{t.small_moderate:g} | large&ge;{t.moderate_large:g}</div>"
            )
        cert_cls = prof.certainty.lower().replace(" ", "-")
        rows_html.append(
            f"""
            <tr data-outcome-idx="{idx}" data-effects="{effects_json}">
              <td>
                <strong>{html.escape(prof.outcome)}</strong>
                <div class="meta">Importance {prof.importance_score}/9 ({html.escape(prof.importance_class)}) | k={prof.num_studies}, N={prof.total_participants}</div>
                {thresh_badge}
              </td>
              <td class="cell-rel">{html.escape(default_row['relative'])}</td>
              <td class="cell-acr">{html.escape(default_row['assumed'])}</td>
              <td class="cell-cir">{html.escape(default_row['corresponding'])}</td>
              <td class="cell-ard">{html.escape(default_row['difference'])}</td>
              <td>
                <span class="cert-pill cert-{cert_cls}">{html.escape(prof.certainty_symbol)} {html.escape(prof.certainty)}</span>
                <details><summary>Domain rationale ({','.join(prof.footnote_letters) or 'details'})</summary><ul>{dom_details}</ul></details>
              </td>
              <td>{html.escape(prof.informative_statement)}</td>
            </tr>
            """
        )

    options_html = "".join(
        f'<option value="{i}">{html.escape(lbl)}</option>' for i, lbl in enumerate(stratum_names)
    )
    footnotes_html = "".join(
        f"<li><strong>{html.escape(ltr)}:</strong> {html.escape(txt)}</li>"
        for ltr, txt in sof.compiled_footnotes.items()
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Interactive Summary of Findings — {html.escape(sof.pico.comparison_title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1b2430; background: #f8fafc; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 20px; max-width: 1200px; margin: 0 auto; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }}
  h1 {{ color: #002D64; margin-top: 0; font-size: 22px; }}
  .pico {{ background: #edf2f8; border-left: 4px solid #002D64; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; }}
  .controls {{ margin-bottom: 14px; display: flex; align-items: center; gap: 10px; font-size: 13px; }}
  select {{ padding: 6px 10px; border-radius: 4px; border: 1px solid #94a3b8; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #002D64; color: #ffffff; padding: 10px; text-align: left; border: 1px solid #002D64; }}
  td {{ padding: 10px; border: 1px solid #cbd5e1; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .meta {{ color: #475569; font-size: 11px; margin-top: 4px; }}
  .badge {{ display: inline-block; margin-top: 6px; padding: 2px 6px; font-size: 11px; background: #e0f2fe; color: #0369a1; border-radius: 4px; }}
  .cert-pill {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .cert-high {{ background: #c6efce; color: #006100; }}
  .cert-moderate {{ background: #e2efda; color: #2e6b1e; }}
  .cert-low {{ background: #ffeb9c; color: #9c6500; }}
  .cert-very-low {{ background: #ffc7ce; color: #9c0006; }}
  details {{ margin-top: 6px; font-size: 12px; }}
  summary {{ cursor: pointer; color: #002D64; font-weight: 600; }}
  .footnotes {{ margin-top: 16px; font-size: 12px; color: #334155; }}
</style>
</head>
<body>
<div class="card">
  <h1>Interactive Summary of Findings: {html.escape(sof.pico.comparison_title)}</h1>
  <div class="pico">
    <strong>Population:</strong> {html.escape(sof.pico.population or '-')} &nbsp;|&nbsp;
    <strong>Setting:</strong> {html.escape(sof.pico.setting or '-')} &nbsp;|&nbsp;
    <strong>Intervention:</strong> {html.escape(sof.pico.intervention)} &nbsp;|&nbsp;
    <strong>Comparator:</strong> {html.escape(sof.pico.comparator)}
  </div>
  <div class="controls">
    <label for="stratumSelect"><strong>Assumed Baseline Risk Stratum:</strong></label>
    <select id="stratumSelect">{options_html}</select>
  </div>
  <table>
    <thead>
      <tr>
        <th>Outcome</th>
        <th>Relative effect (95% CI)</th>
        <th>Assumed risk ({html.escape(sof.pico.comparator)})*</th>
        <th>Corresponding risk ({html.escape(sof.pico.intervention)})*</th>
        <th>Difference</th>
        <th>Certainty (GRADE)</th>
        <th>Informative Statement</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  <div class="footnotes">
    <p>{html.escape(MANDATORY_ACR_FOOTNOTE)}</p>
    <ul>{footnotes_html}</ul>
  </div>
</div>
<script>
(function() {{
  const sel = document.getElementById('stratumSelect');
  if (!sel) return;
  sel.addEventListener('change', function() {{
    const idx = parseInt(sel.value, 10) || 0;
    document.querySelectorAll('tr[data-effects]').forEach(function(row) {{
      try {{
        const arr = JSON.parse(row.getAttribute('data-effects') || '[]');
        if (!arr.length) return;
        const item = arr[Math.min(idx, arr.length - 1)];
        row.querySelector('.cell-acr').textContent = item.assumed_risk_display || '-';
        row.querySelector('.cell-cir').textContent = item.corresponding_risk_display || '-';
        row.querySelector('.cell-ard').textContent = item.difference_display || '-';
      }} catch (e) {{}}
    }});
  }});
}})();
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
