"""Structured EQUATOR Reporting Checklist Auditor & Exporter (Core 6 Study Formats).

Generates publication-ready EQUATOR submission checklists (JSON, CSV, and DOCX)
using verified manuscript ``Section '<Heading>', paragraph N`` locators and never
inventing page numbers when a compiled PDF page map is not supplied.

Supports ClinSynth-Suite's 6 core study designs:
``PRISMA_2020``, ``PRIOR``, ``PRISMA_SCR``, ``SANRA``, ``STROBE``, ``STROBE_CHERRIES``.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from docx import Document
from docx.shared import Pt, RGBColor

from meddraft_ai.core.safe_ops import normalize_scientific_text

EQUATOR_GUIDELINE_SPECS: dict[str, dict[str, Any]] = {
    "PRISMA_2020": {
        "title": "PRISMA 2020 Checklist for Systematic Reviews",
        "citation": "Page MJ et al., BMJ 2021;372:n71",
        "items": [
            ("1", "Title", "Identify the report as a systematic review.", ("systematic review", "meta-analysis")),
            ("2", "Abstract", "Provide a structured abstract.", ("abstract", "background", "methods", "results", "conclusion")),
            ("3", "Introduction", "Describe rationale in context of existing knowledge.", ("rationale", "introduction", "background")),
            ("4", "Introduction", "Provide explicit objectives or questions (PICO/PECO).", ("objective", "aim", "pico", "research question")),
            ("5", "Methods", "Specify inclusion and exclusion criteria and groupings.", ("eligibility", "inclusion", "exclusion")),
            ("6", "Methods", "Specify databases, registers, websites, and dates searched.", ("pubmed", "scopus", "database", "search")),
            ("7", "Methods", "Present full search strategies for databases/registers.", ("search strategy", "boolean", "mesh", "query")),
            ("8", "Methods", "Specify selection process (reviewers, screening, automation).", ("screening", "title", "abstract", "full-text")),
            ("9", "Methods", "Specify data collection methods and verification.", ("extraction", "data collection", "duplicate")),
            ("10a", "Methods", "List and define outcome domains sought.", ("outcome", "endpoint", "measure")),
            ("11", "Methods", "Specify risk of bias / trustworthiness tools used.", ("rob 2", "robins-i", "inspect-sr", "risk of bias")),
            ("12", "Methods", "Specify effect measures used in synthesis.", ("odds ratio", "risk ratio", "hazard ratio", "mean difference", "smd")),
            ("13", "Methods", "Describe synthesis, heterogeneity, and sensitivity methods.", ("random-effects", "heterogeneity", "reml", "hksj", "i2")),
            ("14", "Methods", "Describe methods to assess reporting bias.", ("egger", "funnel", "publication bias")),
            ("15", "Methods", "Describe methods to assess certainty of evidence.", ("grade", "certainty", "summary of findings")),
            ("16a", "Results", "Describe search and selection flow with PRISMA counts.", ("prisma", "records identified", "included")),
            ("17", "Results", "Cite and present characteristics of each included study.", ("characteristics", "included studies")),
            ("18", "Results", "Present risk of bias / trustworthiness assessments.", ("risk of bias", "domain", "quarantine")),
            ("19", "Results", "Present summary statistics and effect estimates per study.", ("95% ci", "confidence interval", "forest")),
            ("20", "Results", "Present synthesis, heterogeneity, subgroup, and sensitivity results.", ("pooled", "subgroup", "sensitivity", "i2")),
            ("21", "Results", "Present reporting bias assessments.", ("funnel", "egger", "small-study")),
            ("22", "Results", "Present certainty of evidence per outcome.", ("certainty", "moderate", "low", "high", "very low")),
            ("23", "Discussion", "Interpret results, limitations, and implications.", ("limitation", "implication", "discussion", "conclusion")),
            ("24", "Other", "Provide protocol registration name and number.", ("prospero", "osf", "registration", "protocol")),
            ("25", "Other", "Describe funding and role of funders.", ("funding", "support", "grant")),
            ("26", "Other", "Declare competing interests of authors.", ("competing interest", "conflict of interest", "disclosure")),
            ("27", "Other", "Report availability of data, code, and materials.", ("data availability", "code availability", "repository")),
        ],
    },
    "PRIOR": {
        "title": "PRIOR Checklist for Overviews of Reviews (Umbrella Reviews)",
        "citation": "Gates M et al., BMJ 2022;378:e070849",
        "items": [
            ("1", "Title", "Identify report as an overview of systematic reviews / umbrella review.", ("umbrella", "overview of reviews")),
            ("2", "Abstract", "Structured summary following PRIOR for Abstracts.", ("abstract", "overview", "results")),
            ("3", "Introduction", "Rationale and objectives for overviewing prior reviews.", ("rationale", "objective", "overview")),
            ("4", "Methods", "Eligibility criteria for systematic reviews and primary studies.", ("eligibility", "systematic reviews", "inclusion")),
            ("5", "Methods", "Sources, dates, and search strategy.", ("database", "search", "date")),
            ("6", "Methods", "Selection, data extraction, and primary-study overlap handling.", ("overlap", "cca", "corrected covered area", "duplication")),
            ("7", "Methods", "Quality/risk-of-bias appraisal of included reviews (AMSTAR 2 / ROBIS).", ("amstar", "robis", "quality")),
            ("8", "Methods", "Synthesis and certainty-of-evidence methods.", ("synthesis", "grade", "certainty")),
            ("9", "Results", "PRISMA/PRIOR selection flow and overlap matrix.", ("selection", "prisma", "overlap", "included")),
            ("10", "Results", "Characteristics, methodological quality, and synthesis findings.", ("amstar", "robis", "pooled", "95% ci")),
            ("11", "Discussion", "Interpret overall evidence strength and review-level limitations.", ("limitation", "discussion", "conclusion")),
            ("12", "Other", "Registration, funding, conflicts, and data availability.", ("registration", "funding", "conflict", "data availability")),
        ],
    },
    "PRISMA_SCR": {
        "title": "PRISMA-ScR Checklist for Scoping Reviews",
        "citation": "Tricco AC et al., Ann Intern Med 2018;169:467-473",
        "items": [
            ("1", "Title", "Identify report as a scoping review.", ("scoping review",)),
            ("2", "Abstract", "Provide a structured summary.", ("abstract", "objective", "results")),
            ("3", "Introduction", "Rationale and explicit PCC objectives.", ("rationale", "objective", "population", "concept", "context")),
            ("4", "Methods", "Protocol/registration, eligibility criteria, and sources.", ("protocol", "eligibility", "database")),
            ("5", "Methods", "Search strategy, selection of evidence, and data charting.", ("search", "selection", "charting")),
            ("6", "Methods", "Synthesis/mapping of charted results.", ("mapping", "thematic", "synthesis")),
            ("7", "Results", "Selection of sources of evidence with flow counts.", ("identified", "screened", "included")),
            ("8", "Results", "Characteristics and charted results of evidence sources.", ("characteristics", "charted", "evidence")),
            ("9", "Discussion", "Summary of evidence gaps, limitations, and conclusions.", ("gap", "limitation", "conclusion")),
            ("10", "Other", "Funding, competing interests, and data availability.", ("funding", "conflict", "data availability")),
        ],
    },
    "SANRA": {
        "title": "SANRA Checklist for Narrative Review Articles",
        "citation": "Baethge C et al., Res Integr Peer Rev 2019;4:5",
        "items": [
            ("1", "Justification", "Explain importance of the topic for the readership.", ("importance", "burden", "introduction", "rationale")),
            ("2", "Aims", "Formulate concrete aims or questions.", ("aim", "objective", "purpose", "question")),
            ("3", "Literature Search", "Describe search terms, databases, and selection criteria briefly.", ("pubmed", "search", "database", "literature")),
            ("4", "Referencing", "Back key statements with authoritative primary/guideline references.", ("references", "doi", "guideline")),
            ("5", "Scientific Reasoning", "Present balanced argument contrasting agreeing and conflicting studies.", ("mechanism", "however", "contrast", "limitation")),
            ("6", "Presentation of Data", "Report relevant study data clearly in prose or summary tables.", ("table", "cohort", "%", "95% ci")),
        ],
    },
    "STROBE": {
        "title": "STROBE Statement Checklist for Observational Studies",
        "citation": "von Elm E et al., Ann Intern Med 2007;147:573-577",
        "items": [
            ("1", "Title & Abstract", "Indicate study design and provide balanced summary.", ("cross-sectional", "cohort", "observational", "abstract")),
            ("2", "Introduction", "Scientific background, rationale, and specific objectives.", ("background", "rationale", "objective")),
            ("3", "Methods", "Study design, setting, locations, and relevant dates.", ("setting", "study design", "period", "dates")),
            ("4", "Methods", "Eligibility criteria, participant selection, and sample size.", ("eligibility", "inclusion", "sample size", "power")),
            ("5", "Methods", "Define all outcomes, exposures, predictors, and confounders.", ("outcome", "predictor", "confounder", "variable")),
            ("6", "Methods", "Describe statistical methods, missing data, and sensitivity checks.", ("regression", "missing", "sensitivity", "confidence interval")),
            ("7", "Results", "Report participant numbers at each stage and descriptive Table 1.", ("participants", "excluded", "table 1", "baseline")),
            ("8", "Results", "Report unadjusted and confounder-adjusted estimates with 95% CIs.", ("adjusted", "unadjusted", "aor", "ci", "p =")),
            ("9", "Discussion", "Key results, limitations/bias, interpretation, and generalizability.", ("limitation", "bias", "generalizability", "conclusion")),
            ("10", "Other", "Ethics/IRB approval, funding, conflicts, and data availability.", ("ethics", "irb", "funding", "conflict", "data availability")),
        ],
    },
    "STROBE_CHERRIES": {
        "title": "Combined STROBE + CHERRIES Checklist for Web/E-Survey Observational Studies",
        "citation": "von Elm E (2007) & Eysenbach G, J Med Internet Res 2004;6:e34",
        "items": [
            ("1", "Design & IRB", "Indicate survey design, target population, and IRB/informed consent.", ("cross-sectional", "survey", "irb", "ethics", "consent")),
            ("2", "Development", "Describe questionnaire development, pre-testing, and psychometric reliability.", ("questionnaire", "cronbach", "pilot", "pre-test", "scale")),
            ("3", "Recruitment", "Open vs closed survey, sampling frame, contact mode, and incentives.", ("recruitment", "sampling", "convenience", "voluntary", "response rate")),
            ("4", "Survey Administration", "Platform, dates, bot/duplicate prevention, and completeness checks.", ("google forms", "duplicate", "missing", "dates", "administration")),
            ("5", "Statistical Analysis", "Variable definitions, weighting, missing-data handling, and regression models.", ("regression", "logistic", "poisson", "vif", "hc3")),
            ("6", "Results", "Participation/completion metrics, baseline characteristics, and adjusted estimates.", ("response", "table 1", "95% ci", "aor", "prevalence")),
            ("7", "Discussion", "Key findings, non-response/selection bias, and limitations.", ("selection bias", "non-response", "limitation", "generalizability")),
            ("8", "Disclosures", "Funding, competing interests, and de-identified data availability.", ("funding", "conflict", "data availability")),
        ],
    },
}

_HEADING_LINE_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")


@dataclass
class EquatorChecklistRow:
    item_id: str
    section_topic: str
    requirement: str
    status: str
    manuscript_location: str
    page: str
    evidence_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _index_manuscript_paragraphs(markdown_text: str) -> list[dict[str, Any]]:
    """Parse Markdown into ``(section, paragraph_index, text)`` entries deterministically."""
    norm = normalize_scientific_text(markdown_text or "")
    lines = norm.splitlines()
    blocks: list[dict[str, Any]] = []
    cur_section = "Title / Front Matter"
    para_counter = 0
    buf: list[str] = []

    def _flush() -> None:
        nonlocal para_counter
        joined = " ".join(x.strip() for x in buf if x.strip()).strip()
        buf.clear()
        if joined:
            para_counter += 1
            blocks.append(
                {
                    "section": cur_section,
                    "paragraph_index": para_counter,
                    "locator": f"Section '{cur_section}', ¶{para_counter}",
                    "text": joined,
                }
            )

    for ln in lines:
        hm = _HEADING_LINE_RE.match(ln)
        if hm:
            _flush()
            cur_section = hm.group(2).strip()
            para_counter = 0
        elif not ln.strip():
            _flush()
        else:
            buf.append(ln)
    _flush()
    return blocks


def audit_and_export_equator_checklist(
    manuscript_text_or_path: str | Path,
    guideline: str = "PRISMA_2020",
    *,
    output_dir: Path | str,
    final_pdf_pages: Optional[Mapping[str, Any]] = None,
    custom_item_mappings: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Verify manuscript section coverage against ``guideline`` and export JSON/CSV/DOCX.

    Pages are populated ONLY from ``final_pdf_pages`` when compiled PDF pagination is supplied;
    otherwise page cells stay ``"PDF_PENDING"`` so locators use verified section + paragraph tags.
    """
    g_key = guideline.strip().upper().replace("-", "_")
    if g_key not in EQUATOR_GUIDELINE_SPECS:
        raise ValueError(
            f"Unsupported EQUATOR guideline {guideline!r}. Expected one of {sorted(EQUATOR_GUIDELINE_SPECS)}."
        )
    spec = EQUATOR_GUIDELINE_SPECS[g_key]

    if isinstance(manuscript_text_or_path, Path) or (
        isinstance(manuscript_text_or_path, str)
        and "\n" not in manuscript_text_or_path
        and Path(manuscript_text_or_path).is_file()
    ):
        manuscript_text = Path(manuscript_text_or_path).read_text(encoding="utf-8-sig")
    else:
        manuscript_text = str(manuscript_text_or_path or "")

    blocks = _index_manuscript_paragraphs(manuscript_text)
    pages_map = dict(final_pdf_pages or {})
    custom_map = dict(custom_item_mappings or {})

    rows: list[EquatorChecklistRow] = []
    for item_id, sec_topic, req_desc, keywords in spec["items"]:
        override = custom_map.get(item_id) or {}
        if override:
            loc = str(override.get("location") or override.get("manuscript_location") or "Specified")
            status = str(override.get("status") or "REPORTED")
            excerpt = str(override.get("excerpt") or "")[:140]
            page_val = str(pages_map.get(item_id, pages_map.get(loc, override.get("page", "PDF_PENDING"))))
            rows.append(
                EquatorChecklistRow(
                    item_id=item_id,
                    section_topic=sec_topic,
                    requirement=req_desc,
                    status=status,
                    manuscript_location=loc,
                    page=page_val,
                    evidence_excerpt=excerpt,
                )
            )
            continue

        # Score paragraphs deterministically by keyword hits + section header match
        best_score = 0
        best_block: Optional[dict[str, Any]] = None
        topic_words = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", sec_topic)]
        for blk in blocks:
            txt_low = blk["text"].lower()
            sec_low = blk["section"].lower()
            kw_hits = sum(1 for kw in keywords if kw.lower() in txt_low or kw.lower() in sec_low)
            sec_bonus = 1 if any(tw in sec_low for tw in topic_words) else 0
            score = kw_hits * 2 + sec_bonus
            if score > best_score and kw_hits > 0:
                best_score = score
                best_block = blk

        if best_block is not None:
            status = "REPORTED" if best_score >= 3 else "PARTIAL"
            loc = best_block["locator"]
            excerpt = best_block["text"][:140] + ("..." if len(best_block["text"]) > 140 else "")
            page_val = str(
                pages_map.get(item_id)
                or pages_map.get(best_block["section"])
                or "PDF_PENDING"
            )
        else:
            status = "NOT_REPORTED"
            loc = "NOT_FOUND"
            excerpt = ""
            page_val = str(pages_map.get(item_id) or "N/A")

        rows.append(
            EquatorChecklistRow(
                item_id=item_id,
                section_topic=sec_topic,
                requirement=req_desc,
                status=status,
                manuscript_location=loc,
                page=page_val,
                evidence_excerpt=excerpt,
            )
        )

    reported_n = sum(1 for r in rows if r.status == "REPORTED")
    partial_n = sum(1 for r in rows if r.status == "PARTIAL")
    missing_n = sum(1 for r in rows if r.status == "NOT_REPORTED")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"equator_checklist_{g_key}"

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    docx_path = out_dir / f"{stem}.docx"

    payload = {
        "schema_version": "1.0",
        "guideline": g_key,
        "title": spec["title"],
        "citation": spec["citation"],
        "total_items": len(rows),
        "reported_count": reported_n,
        "partial_count": partial_n,
        "not_reported_count": missing_n,
        "pages_verified": bool(pages_map),
        "rows": [r.to_dict() for r in rows],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "item_id",
            "section_topic",
            "requirement",
            "status",
            "manuscript_location",
            "page",
            "evidence_excerpt",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r.to_dict())

    doc = Document()
    h = doc.add_heading(spec["title"], level=1)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    meta_p = doc.add_paragraph(
        f"Reference: {spec['citation']} | Coverage: {reported_n} reported, {partial_n} partial, {missing_n} missing "
        f"(Pages source: {'Verified compiled PDF' if pages_map else 'Pending PDF compilation; paragraph locators used'})"
    )
    for run in meta_p.runs:
        run.font.size = Pt(9.5)

    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    headers = ["Item", "Section / Topic", "Checklist Requirement", "Status", "Manuscript Location", "Page"]
    for idx, hdr_txt in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = hdr_txt
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)

    for r in rows:
        trow = table.add_row().cells
        vals = [r.item_id, r.section_topic, r.requirement, r.status, r.manuscript_location, r.page]
        for idx, v in enumerate(vals):
            trow[idx].text = v
            for p in trow[idx].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)
    doc.save(docx_path)

    return {
        **payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "docx_path": str(docx_path),
    }


__all__ = [
    "EQUATOR_GUIDELINE_SPECS",
    "EquatorChecklistRow",
    "audit_and_export_equator_checklist",
]
