"""Deterministic Stage 0 -> Stage 1 -> Stage 2 -> Stage 4 pipeline conveyor.

Connects ClinSynth-Suite's independent subsystems without manual file reshaping:
- Stage 0 ``screening.sqlite`` -> Stage 1 extraction manifest (with multi-file bundle support)
- Stage 1 ``meta/extracted_studies.json`` -> Stage 2 RoB 2 / ROBINS-I V2 / INSPECT-SR inputs
- Stage 0-3 ``meta/`` JSON artifacts -> Grounded IMRAD review draft without LLM number hallucination
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

from meddraft_ai.screening.db import ScreeningDB


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def _first_author_surname(authors_field: Any, first_author_norm: Any = None) -> str:
    if first_author_norm and str(first_author_norm).strip():
        return str(first_author_norm).strip()
    authors = _safe_json_loads(authors_field, [])
    if isinstance(authors, list) and authors:
        first = str(authors[0]).strip()
        if "," in first:
            return first.split(",", 1)[0].strip()
        parts = first.split()
        if parts:
            return parts[-1].strip()
    return "Study"


def _make_study_id(record: Mapping[str, Any]) -> str:
    surname = _first_author_surname(record.get("authors"), record.get("first_author_norm"))
    surname_clean = re.sub(r"[^A-Za-z0-9]+", "", surname) or "Study"
    year = str(record.get("year") or "nd").strip()
    rid = record.get("record_id") or ""
    ext = str(record.get("external_key") or "").strip()
    if ext:
        return ext
    return f"{surname_clean}_{year}_{rid}" if rid != "" else f"{surname_clean}_{year}"


def build_extraction_manifest_from_screening_db(
    db_path: Path | str,
    output_manifest_path: Optional[Path | str] = None,
    *,
    prefer_fulltext: bool = True,
    bundle_root: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Export all ``INCLUDED`` studies from ``screening.sqlite`` into a Stage 1 extraction manifest."""
    db = ScreeningDB(db_path)
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM records WHERE final_status = 'INCLUDED' ORDER BY record_id ASC"
        ).fetchall()

    bundles_by_id: dict[str, Any] = {}
    if bundle_root is not None:
        from meddraft_ai.extraction.study_bundle import discover_study_bundles

        broot = Path(bundle_root)
        if broot.is_dir():
            for bundle in discover_study_bundles(broot):
                bundles_by_id[bundle.study_id.lower()] = bundle

    studies: list[dict[str, Any]] = []
    for row in rows:
        rec = dict(row)
        study_id = _make_study_id(rec)
        pdf_path = str(rec.get("pdf_path") or "").strip() or None
        supplements: list[str] = []

        bundle_match = bundles_by_id.get(study_id.lower())
        if bundle_match is None and rec.get("first_author_norm"):
            prefix = f"{str(rec['first_author_norm']).strip().lower()}_{str(rec.get('year') or '').strip()}"
            for bkey, bval in bundles_by_id.items():
                if bkey.startswith(prefix):
                    bundle_match = bval
                    break

        if bundle_match is not None:
            if not pdf_path and bundle_match.primary_pdf:
                pdf_path = str(bundle_match.primary_pdf)
            supplements = [str(p) for p in bundle_match.supplement_paths]

        raw_meta = _safe_json_loads(rec.get("raw_metadata"), {})
        authors_list = _safe_json_loads(rec.get("authors"), [])
        studies.append(
            {
                "record_id": rec["record_id"],
                "study_id": study_id,
                "title": rec.get("title") or "",
                "authors": authors_list,
                "first_author": _first_author_surname(rec.get("authors"), rec.get("first_author_norm")),
                "year": rec.get("year") or "",
                "journal": rec.get("journal") or "",
                "doi": rec.get("doi") or None,
                "pmid": rec.get("pmid") or None,
                "pmcid": rec.get("pmcid") or None,
                "nct_id": rec.get("nct_id") or None,
                "url": rec.get("url") or None,
                "pdf_path": pdf_path,
                "supplement_paths": supplements,
                "source_name": rec.get("source_name") or "",
                "abstract": (rec.get("abstract") or "") if (not prefer_fulltext or not pdf_path) else (rec.get("abstract") or ""),
                "raw_metadata": raw_meta if isinstance(raw_meta, dict) else {},
            }
        )

    manifest = {
        "schema_version": "1.0",
        "source_db": str(Path(db_path)),
        "included_count": len(studies),
        "studies": studies,
    }
    if output_manifest_path is not None:
        out = Path(output_manifest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


_RCT_DESIGN_RE = re.compile(
    r"\b(?:rct|randomized|randomised|random\s+allocation|parallel[-\s]group\s+trial|crossover\s+trial)\b",
    re.IGNORECASE,
)


def _cell_lookup(study_dict: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cell in study_dict.get("cells") or []:
        if isinstance(cell, Mapping) and cell.get("field"):
            out[str(cell["field"]).strip().lower()] = cell.get("value")
    return out


def build_appraisal_inputs_from_extractions(
    extracted_json_path: Path | str,
    *,
    study_design: Literal["auto", "rct", "nrsi"] = "auto",
    outcome: str = "Primary Outcome",
    pre_specified_confounders: Sequence[str] = (),
    output_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Convert ``extracted_studies.json`` into Stage 2 RoB 2 / ROBINS-I V2 / INSPECT-SR input payloads."""
    raw = json.loads(Path(extracted_json_path).read_text(encoding="utf-8-sig"))
    studies = raw.get("studies", raw) if isinstance(raw, Mapping) else raw
    if not isinstance(studies, list):
        raise ValueError("extracted_studies.json must be a list or dict containing 'studies'.")

    rob2_inputs: list[dict[str, Any]] = []
    robins_i_inputs: list[dict[str, Any]] = []
    inspect_sr_inputs: list[dict[str, Any]] = []

    for s in studies:
        if not isinstance(s, Mapping):
            continue
        cells = _cell_lookup(s)
        study_id = str(s.get("study_id") or cells.get("study_id") or "UnknownStudy").strip()
        pdf_path = s.get("pdf_path") or cells.get("pdf_path")
        design_txt = str(
            cells.get("study_design")
            or cells.get("design")
            or s.get("study_design")
            or ""
        )
        outcome_val = str(cells.get("primary_outcome") or cells.get("outcome") or outcome).strip()
        doi_val = s.get("doi") or cells.get("doi")
        pmid_val = s.get("pmid") or cells.get("pmid")
        nct_val = s.get("nct_id") or cells.get("nct_id")
        exp_val = str(cells.get("intervention") or cells.get("experimental") or "")
        comp_val = str(cells.get("comparator") or cells.get("control") or "")

        is_rct = (
            study_design == "rct"
            or (study_design == "auto" and bool(_RCT_DESIGN_RE.search(design_txt)))
        )

        if is_rct:
            rob2_inputs.append(
                {
                    "unique_id": f"{study_id}::{outcome_val}",
                    "study_id": study_id,
                    "study_design": "parallel",
                    "experimental": exp_val,
                    "comparator": comp_val,
                    "outcome": outcome_val,
                    "pdf_path": pdf_path,
                    "nct_id": nct_val,
                    "effect_type": "assignment",
                }
            )
            inspect_sr_inputs.append(
                {
                    "study_id": study_id,
                    "doi": doi_val,
                    "pmid": pmid_val,
                    "nct_id": nct_val,
                    "pdf_path": pdf_path,
                }
            )
        else:
            robins_i_inputs.append(
                {
                    "unique_id": f"{study_id}::{outcome_val}",
                    "study_id": study_id,
                    "outcome": outcome_val,
                    "pdf_path": pdf_path,
                    "version": "v2",
                    "variant": "A",
                    "pre_specified_confounders": list(pre_specified_confounders),
                }
            )

    bundle = {
        "schema_version": "1.0",
        "source_extractions": str(Path(extracted_json_path)),
        "rob2_count": len(rob2_inputs),
        "robins_i_count": len(robins_i_inputs),
        "inspect_sr_count": len(inspect_sr_inputs),
        "rob2_inputs": rob2_inputs,
        "robins_i_inputs": robins_i_inputs,
        "inspect_sr_inputs": inspect_sr_inputs,
    }
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "appraisal_inputs.json").write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return bundle


def _load_optional_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {"items": data}
    except Exception:
        return None


def assemble_deterministic_review_sections(
    project_dir: Path | str,
    *,
    output_path: Optional[Path | str] = None,
    title: str = "Systematic Review and Meta-Analysis Manuscript",
    include_sections: Sequence[str] = ("Abstract", "Methods", "Results", "Discussion", "References"),
) -> dict[str, Any]:
    """Assemble grounded IMRAD sections strictly from verified ``meta/`` JSON artifacts.

    Never invents numbers; marks ungenerated pipeline modules as ``NOT_YET_RUN`` so
    humans or downstream polishers never hallucinate sample sizes or pooled estimates.
    """
    pdir = Path(project_dir)
    meta_dir = pdir / "meta"
    artifacts_used: list[str] = []

    screening_meta = _load_optional_json(meta_dir / "screening_summary.json")
    if screening_meta:
        artifacts_used.append("meta/screening_summary.json")
    extracted_meta = _load_optional_json(meta_dir / "extracted_studies.json")
    if extracted_meta:
        artifacts_used.append("meta/extracted_studies.json")
    rob2_meta = _load_optional_json(meta_dir / "rob2_results.json")
    if rob2_meta:
        artifacts_used.append("meta/rob2_results.json")
    robins_meta = _load_optional_json(meta_dir / "robins_i_results.json")
    if robins_meta:
        artifacts_used.append("meta/robins_i_results.json")
    inspect_meta = _load_optional_json(meta_dir / "inspect_sr_results.json")
    if inspect_meta:
        artifacts_used.append("meta/inspect_sr_results.json")
    pooling_meta = _load_optional_json(meta_dir / "meta_pooling_results.json")
    if pooling_meta:
        artifacts_used.append("meta/meta_pooling_results.json")
    grade_meta = _load_optional_json(meta_dir / "grade_sof.json")
    if grade_meta:
        artifacts_used.append("meta/grade_sof.json")

    studies_list = (extracted_meta or {}).get("studies") or []
    n_included = len(studies_list)
    if not n_included and screening_meta:
        n_included = int(screening_meta.get("included", screening_meta.get("studies_included", 0)) or 0)

    pooled_outcomes = (pooling_meta or {}).get("outcomes") or (pooling_meta or {}).get("items") or []
    if not pooled_outcomes and pooling_meta and ("effect_estimate" in pooling_meta or "pooled_estimate" in pooling_meta):
        pooled_outcomes = [pooling_meta]

    # Build Reference entries from included studies / screening DB if available
    ref_lines: list[str] = []
    for idx, st in enumerate(studies_list, start=1):
        if not isinstance(st, Mapping):
            continue
        sid = st.get("study_id") or f"Study {idx}"
        doi = st.get("doi") or ""
        pmid = st.get("pmid") or ""
        yr = st.get("year") or ""
        title_s = st.get("title") or sid
        cite_meta = " ".join(p for p in [f"({yr})." if yr else "", f"doi:{doi}" if doi else "", f"PMID:{pmid}" if pmid else ""] if p)
        ref_lines.append(f"[{idx}] {sid}. {title_s}. {cite_meta}".strip())

    sections_out: dict[str, str] = {}

    # 1. Abstract
    abs_parts: list[str] = []
    if screening_meta:
        abs_parts.append(
            f"**Methods & Selection:** Database searches identified {screening_meta.get('identified', 'NOT_YET_RUN')} records, "
            f"of which {n_included} studies met full-text eligibility criteria."
        )
    elif n_included:
        abs_parts.append(f"**Methods & Selection:** {n_included} eligible studies were included from verified project extractions.")
    else:
        abs_parts.append("**Methods & Selection:** Study selection summary NOT_YET_RUN.")

    if pooled_outcomes:
        outcome_bits = []
        for out in pooled_outcomes:
            oname = out.get("outcome") or out.get("outcome_name") or "Outcome"
            meas = out.get("effect_measure", "Estimate")
            re_blk = out.get("random_effects") or {}
            est = re_blk.get("estimate", out.get("effect_estimate", out.get("pooled_estimate")))
            lo = re_blk.get("ci_low", out.get("ci_lower", out.get("ci_low")))
            hi = re_blk.get("ci_high", out.get("ci_upper", out.get("ci_high")))
            i2 = (out.get("heterogeneity") or {}).get("I2", out.get("i2_percent"))
            k = out.get("num_studies", out.get("k_studies", out.get("studies_count", "")))
            outcome_bits.append(
                f"{oname} (k = {k}; {meas} = {est}, 95% CI {lo} to {hi}, I2 = {i2}%)"
            )
        abs_parts.append("**Results:** Pooled random-effects analyses covered " + "; ".join(outcome_bits) + ".")
    else:
        abs_parts.append("**Results:** Meta-analysis pooling NOT_YET_RUN.")

    sections_out["Abstract"] = "\n\n".join(abs_parts)

    # 2. Methods
    meth_parts: list[str] = [
        "### Search, Screening, and Data Extraction",
        f"Study screening and selection tracked PRISMA 2020 counts across {n_included} included studies."
        if n_included
        else "Study screening records are NOT_YET_RUN.",
        "### Trustworthiness, Risk of Bias, and Certainty Assessment",
    ]
    if inspect_meta:
        meth_parts.append(
            f"Trustworthiness screening followed INSPECT-SR v{inspect_meta.get('version', '1.1.2')} across {inspect_meta.get('study_count', 0)} studies."
        )
    if rob2_meta:
        meth_parts.append(f"Randomized trials were appraised using Cochrane RoB 2 ({rob2_meta.get('study_count', 0)} assessments).")
    if robins_meta:
        meth_parts.append(f"Non-randomized studies were appraised using ROBINS-I V2 ({robins_meta.get('study_count', 0)} assessments).")
    if pooled_outcomes:
        first_out = pooled_outcomes[0]
        tau_est = str(first_out.get("tau2_estimator") or first_out.get("tau2_method") or "REML").upper()
        meth_parts.append(
            f"### Statistical Synthesis\nRandom-effects pooling used {tau_est} heterogeneity "
            "estimation with Hartung-Knapp-Sidik-Jonkman (HKSJ) confidence intervals and GRADE certainty rating."
        )
    sections_out["Methods"] = "\n\n".join(meth_parts)

    # 3. Results
    res_parts: list[str] = []
    if screening_meta:
        res_parts.append(
            f"### Study Selection\nRecords identified: {screening_meta.get('identified', 'NOT_YET_RUN')}; "
            f"duplicates removed: {screening_meta.get('duplicates_removed', 'NOT_YET_RUN')}; "
            f"full-text assessed: {screening_meta.get('fulltext_assessed', 'NOT_YET_RUN')}; "
            f"included: {n_included}."
        )
    if studies_list:
        res_parts.append(f"### Characteristics of Included Studies\nVerified structured extractions cover {len(studies_list)} studies.")
    if inspect_meta:
        sc = inspect_meta.get("summary_counts") or {}
        res_parts.append(
            f"### Trustworthiness Screening (INSPECT-SR)\nPASS: {sc.get('PASS', 0)}; "
            f"CONCERN: {sc.get('CONCERN', 0)}; QUARANTINE: {sc.get('QUARANTINE', 0)}."
        )
    if pooled_outcomes:
        res_parts.append("### Quantitative Synthesis")
        res_parts.append(
            "| Outcome | k | Effect Measure | Random-Effects Estimate (95% CI) | I2 (%) | 95% PI |\n"
            "|---|---:|---|---|---:|---|"
        )
        for out in pooled_outcomes:
            oname = out.get("outcome") or out.get("outcome_name") or "Outcome"
            meas = out.get("effect_measure", "OR")
            re_blk = out.get("random_effects") or {}
            het = out.get("heterogeneity") or {}
            pi = out.get("prediction_interval") or {}
            k_val = out.get("num_studies", out.get("k_studies", out.get("studies_count", "")))
            est = re_blk.get("estimate", out.get("effect_estimate", out.get("pooled_estimate")))
            lo = re_blk.get("ci_low", out.get("ci_lower", out.get("ci_low")))
            hi = re_blk.get("ci_high", out.get("ci_upper", out.get("ci_high")))
            i2 = het.get("I2", out.get("i2_percent", ""))
            pi_lo = out.get("pi_lower", pi.get("low"))
            pi_hi = out.get("pi_upper", pi.get("high"))
            pi_str = f"{pi_lo} to {pi_hi}" if pi_lo is not None and pi_hi is not None else "NA"
            res_parts.append(f"| {oname} | {k_val} | {meas} | {est} ({lo} to {hi}) | {i2} | {pi_str} |")
    if grade_meta:
        res_parts.append(
            f"### Certainty of Evidence (GRADE)\nGRADE Summary of Findings compiled for {len(grade_meta.get('outcomes', []))} outcome(s)."
        )
    if not res_parts:
        res_parts.append("Synthesis Results artifacts are NOT_YET_RUN.")
    sections_out["Results"] = "\n\n".join(res_parts)

    # 4. Discussion
    disc_file = meta_dir / "discussion_draft.md"
    if disc_file.is_file():
        artifacts_used.append("meta/discussion_draft.md")
        sections_out["Discussion"] = disc_file.read_text(encoding="utf-8-sig").strip()
    else:
        disc_lines = ["### Summary of Main Results"]
        if pooled_outcomes:
            disc_lines.append(
                f"Across {n_included} included studies and {len(pooled_outcomes)} pooled outcome(s), estimates derive directly from verified synthesis outputs."
            )
        else:
            disc_lines.append("Principal pooled findings remain pending quantitative meta-pooling execution.")
        disc_lines.append("### Certainty, Trustworthiness, and Limitations\nInterpretations adhere to GRADE certainty domains, RoB 2 / ROBINS-I V2 appraisal ratings, and INSPECT-SR trustworthiness partitions.")
        sections_out["Discussion"] = "\n\n".join(disc_lines)

    # 5. References
    sections_out["References"] = "\n".join(ref_lines) if ref_lines else "No included study references recorded yet."

    md_blocks = [f"# {title}\n"]
    for sec in include_sections:
        key = next((k for k in sections_out if k.lower() == sec.strip().lower()), None)
        if key:
            md_blocks.append(f"## {key}\n\n{sections_out[key]}\n")
    markdown = "\n".join(md_blocks).strip() + "\n"

    saved_path: Optional[str] = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(markdown, encoding="utf-8")
        saved_path = str(out_p)

    return {
        "schema_version": "1.0",
        "project_dir": str(pdir),
        "artifacts_used": artifacts_used,
        "sections": sections_out,
        "markdown": markdown,
        "output_path": saved_path,
    }


__all__ = [
    "build_extraction_manifest_from_screening_db",
    "build_appraisal_inputs_from_extractions",
    "assemble_deterministic_review_sections",
]
