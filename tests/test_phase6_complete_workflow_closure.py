"""Phase 6 Complete Workflow Closure test suite (offline, zero live LLM/network calls).

Covers:
- A1: Deterministic Meta-Analysis Pooling (`meta_pooling`) + 300-DPI PNG/SVG Forest & Funnel Plots (`meta_plots`)
- A2: SAP-Driven Observational Raw CSV Statistical Analyzer (`sap_analyzer`, Firth, Modified Poisson, OLS HC3/VIF)
- B1: Cross-Stage Pipeline Conveyor (`pipeline_conveyor` -> ScreeningDB -> Extraction -> Appraisal -> IMRAD Assembly)
- B2: Frozen-Block Rewriting & Entity/P-value Drift Rollback (`frozen_rewrite` + `main.py` polish guard)
- B3: Extended `main.py` Unified Quality Gates (integrity order/clusters, cross-section drift, inline math, placeholders)
- C1: PRISMA 2020 / PRISMA-ScR / PRIOR Flow Diagrams (`prisma_plot` + `export_audit_pack(..., include_flow_diagram=...)`)
- C2: Core-6 EQUATOR Checklist Auditor & JSON/CSV/DOCX Exporter (`equator_exporter`)
- C3: Journal Venue Profiles (`journal-venue-profiles`) + Title Page/Declarations & SHA-256 `submission_packager`
- D2: Peer-Review Rebuttal Parser, Diff Verifier & MD/DOCX/JSON Exporter (`rebuttal_forensics`)
- D3: Multi-File Study Evidence Bundles, Legal OA Resolver, and `TemplateExtractorSpecialist(include_supplements=True)`
- CLI subcommands (`pool-meta`, `analyze-dataset`, `conveyor`, `export-prisma-diagram`, `export-checklist`,
  `package-submission`, `rebuttal-audit`), core 6 `SUPPORTED_STUDY_TYPES` lock, and `ARCHITECTURE.md` / `README.md` parity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pytest
from docx import Document

from main import run_post_draft_quality_gates
from meddraft_ai.cli import main as cli_main
from meddraft_ai.core import (
    SUPPORTED_STUDY_TYPES,
    StudyRouter,
    StudySpec,
    assemble_deterministic_review_sections,
    build_appraisal_inputs_from_extractions,
    build_extraction_manifest_from_screening_db,
    freeze_non_prose_blocks,
    restore_non_prose_blocks,
    safe_polish_markdown,
)
from meddraft_ai.export import (
    EQUATOR_GUIDELINE_SPECS,
    audit_and_export_equator_checklist,
    build_submission_package,
    check_venue_compliance,
    compile_declarations_and_title_page,
    load_journal_venue_profile,
)
from meddraft_ai.extraction import (
    DoclingParseCache,
    ExtractionTemplate,
    TemplateExtractorSpecialist,
    TemplateFieldSpec,
    build_bundled_cached_parse,
    discover_study_bundles,
    resolve_open_access_pdfs,
)
from meddraft_ai.extraction.template_extractor import _LLMCellOutput, _LLMStudyExtractionBatch
from meddraft_ai.screening import (
    ScreeningDB,
    export_audit_pack,
    render_prisma_flow_diagram,
)
from meddraft_ai.synthesis import (
    GRADEOutcomeInput,
    MetaOutcomeSpec,
    StudyEffectInput,
    plot_forest,
    plot_funnel,
    pool_meta_outcome,
    run_project_meta_pooling,
    run_sap_analysis,
)
from meddraft_ai.validation import audit_and_export_rebuttal, parse_reviewer_comments


# ---------------------------------------------------------------------------
# A1: Deterministic Meta-Analysis Pooling & Plots
# ---------------------------------------------------------------------------


def test_meta_pooling_estimators_subgroups_plots_and_grade_bridge(tmp_path: Path) -> None:
    studies_2x2 = [
        StudyEffectInput(
            study_id="TrialA_2021",
            subgroup="Adult",
            events_treatment=10,
            n_treatment=100,
            events_control=22,
            n_control=100,
        ),
        StudyEffectInput(
            study_id="TrialB_2022",
            subgroup="Adult",
            events_treatment=8,
            n_treatment=80,
            events_control=18,
            n_control=80,
        ),
        StudyEffectInput(
            study_id="TrialC_2023",
            subgroup="Older",
            events_treatment=15,
            n_treatment=90,
            events_control=20,
            n_control=90,
        ),
        StudyEffectInput(
            study_id="TrialD_2024_DZ",
            subgroup="Older",
            events_treatment=0,
            n_treatment=30,
            events_control=0,
            n_control=30,
        ),
    ]

    for est in ("dl", "pm", "reml"):
        res = pool_meta_outcome(
            MetaOutcomeSpec(
                outcome="All-Cause Mortality",
                effect_measure="OR",
                model="random",
                method="iv",
                tau2_estimator=est,
                hakn=True,
                studies=studies_2x2,
            )
        )
        assert res.num_studies == 3
        assert "TrialD_2024_DZ" in res.excluded_double_zero_studies
        assert res.effect_estimate < 1.0
        assert res.ci_lower < res.effect_estimate < res.ci_upper
        assert res.pi_lower is not None and res.pi_upper is not None
        assert len(res.leave_one_out) == 3
        assert len(res.subgroups) == 2
        assert res.q_between is not None
        assert res.egger_p_value is not None
        assert res.peters_p_value is not None

        grade_in = GRADEOutcomeInput.model_validate(res.to_grade_outcome_input())
        assert grade_in.outcome == "All-Cause Mortality"
        assert grade_in.num_studies == 3

    mh_rr = pool_meta_outcome(
        MetaOutcomeSpec(
            outcome="Hospitalization",
            effect_measure="RR",
            model="fixed",
            method="mh",
            studies=studies_2x2[:3],
        )
    )
    assert mh_rr.method == "mh"
    assert mh_rr.effect_estimate < 1.0

    rd_res = pool_meta_outcome(
        MetaOutcomeSpec(
            outcome="Absolute Risk Diff",
            effect_measure="RD",
            model="random",
            method="mh",
            studies=studies_2x2,
        )
    )
    assert rd_res.num_studies == 4
    assert rd_res.effect_estimate < 0.0

    cont_res = pool_meta_outcome(
        MetaOutcomeSpec(
            outcome="Symptom Score",
            effect_measure="SMD",
            tau2_estimator="reml",
            studies=[
                StudyEffectInput(
                    study_id="C1",
                    mean_treatment=12.0,
                    sd_treatment=3.0,
                    n_treatment=40,
                    mean_control=15.0,
                    sd_control=3.5,
                    n_control=40,
                ),
                StudyEffectInput(
                    study_id="C2",
                    mean_treatment=10.5,
                    sd_treatment=2.8,
                    n_treatment=50,
                    mean_control=13.0,
                    sd_control=3.1,
                    n_control=50,
                ),
                StudyEffectInput(
                    study_id="C3",
                    mean_treatment=11.0,
                    sd_treatment=2.9,
                    n_treatment=45,
                    mean_control=13.8,
                    sd_control=3.0,
                    n_control=45,
                ),
            ],
        )
    )
    assert cont_res.effect_estimate < 0.0

    gen_hr = pool_meta_outcome(
        MetaOutcomeSpec(
            outcome="Overall Survival",
            effect_measure="HR",
            studies=[
                StudyEffectInput(study_id="H1", effect=0.72, ci_lower=0.55, ci_upper=0.94, total_n=210),
                StudyEffectInput(study_id="H2", effect=0.81, ci_lower=0.63, ci_upper=1.04, total_n=180),
                StudyEffectInput(study_id="H3", effect=0.68, ci_lower=0.50, ci_upper=0.92, total_n=240),
            ],
        )
    )
    assert gen_hr.effect_estimate < 1.0

    bundle = run_project_meta_pooling(
        [
            MetaOutcomeSpec(outcome="All-Cause Mortality", effect_measure="OR", studies=studies_2x2[:3]),
            MetaOutcomeSpec(outcome="Hospitalization", effect_measure="RR", method="mh", model="fixed", studies=studies_2x2[:3]),
        ],
        tmp_path,
        render_plots=True,
    )
    assert bundle["outcomes_pooled"] == 2
    assert (tmp_path / "meta" / "meta_pooling_results.json").is_file()
    assert (tmp_path / "meta" / "pooled_outcomes.json").is_file()
    assert (tmp_path / "audit_exports" / "meta_pooling_summary.csv").is_file()
    assert len(bundle["plot_paths"]) >= 3

    svg_forest = plot_forest(gen_hr, tmp_path / "outputs" / "forest_hr.svg")
    svg_funnel = plot_funnel(gen_hr, tmp_path / "outputs" / "funnel_hr.svg")
    assert svg_forest.is_file() and "<svg" in svg_forest.read_text(encoding="utf-8")
    assert svg_funnel.is_file() and "<svg" in svg_funnel.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# A2: SAP-Driven Observational Analyzer (Arabic digits, Firth, Poisson, OLS)
# ---------------------------------------------------------------------------


def test_sap_analyzer_full_pipeline_and_firth_separation(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw_survey.csv"
    rows = [
        "pid,eligible,age,bmi,sex,q1,q2_rev,q3,outcome_bin,rare_sep,score_cont"
    ]
    # 1 excluded underage row + 24 included rows (Arabic-Indic numerals included)
    rows.append("P00,No,١٧,21.5,Female,5,1,5,0,0,40")
    data_rows = [
        ("P01", "Yes", "٣٤", "29.1", "Female", "5", "1", "5", "0", "0", "85"),
        ("P02", "Yes", "28", "31.0", "Male", "4", "2", "4", "0", "1", "78"),
        ("P03", "Yes", "45", "21.5", "Female", "2", "4", "2", "0", "0", "55"),
        ("P04", "Yes", "52", "22.4", "Male", "1", "5", "2", "1", "1", "48"),
        ("P05", "Yes", "39", "30.2", "Female", "4", "2", "4", "1", "0", "80"),
        ("P06", "Yes", "61", "23.8", "Male", "2", "5", "1", "1", "1", "45"),
        ("P07", "Yes", "31", "21.8", "Female", "5", "1", "5", "0", "0", "88"),
        ("P08", "Yes", "49", "28.3", "Male", "2", "4", "2", "0", "1", "52"),
        ("P09", "Yes", "37", "28.6", "Female", "4", "2", "4", "0", "0", "82"),
        ("P10", "Yes", "56", "22.9", "Male", "1", "5", "1", "1", "1", "42"),
        ("P11", "Yes", "29", "27.1", "Female", "5", "2", "4", "0", "0", "84"),
        ("P12", "Yes", "44", "23.1", "Male", "2", "4", "2", "1", "1", "57"),
        ("P13", "Yes", "33", "29.8", "Female", "4", "2", "5", "0", "0", "81"),
        ("P14", "Yes", "58", "24.8", "Male", "1", "4", "2", "1", "1", "47"),
        ("P15", "Yes", "41", "26.0", "Female", "3", "3", "4", "1", "0", "70"),
        ("P16", "Yes", "47", "21.2", "Male", "2", "4", "2", "1", "1", "54"),
        ("P17", "Yes", "35", "30.5", "Female", "5", "1", "5", "0", "0", "86"),
        ("P18", "Yes", "53", "29.4", "Male", "1", "5", "1", "0", "1", "46"),
        ("P19", "Yes", "32", "22.4", "Female", "4", "1", "5", "0", "0", "83"),
        ("P20", "Yes", "50", "24.0", "Male", "2", "4", "2", "1", "1", "51"),
        ("P21", "Yes", "26", "28.0", "Female", "5", "1", "5", "0", "0", "90"),
        ("P22", "Yes", "60", "27.9", "Male", "1", "5", "1", "1", "1", "44"),
        ("P23", "Yes", "38", "24.5", "Female", "4", "2", "4", "0", "0", "79"),
        ("P24", "Yes", "46", "31.5", "Male", "2", "4", "2", "1", "1", "56"),
    ]
    for r in data_rows:
        rows.append(",".join(r))
    # Write UTF-8 with BOM to verify utf-8-sig stripping
    csv_path.write_bytes(("\ufeff" + "\n".join(rows)).encode("utf-8"))

    sap_spec = {
        "exclusion_filters": [{"column": "eligible", "op": "==", "value": "No", "reason": "Ineligible"}],
        "scales": [
            {
                "name": "kap_knowledge",
                "items": ["q1", "q2_rev", "q3"],
                "reverse_items": ["q2_rev"],
                "min_score": 1,
                "max_score": 5,
                "mode": "sum",
            }
        ],
        "table1": {
            "group_col": "sex",
            "groups": ["Female", "Male"],
            "variables": [
                {"name": "Age", "column": "age", "type": "continuous"},
                {"name": "Knowledge", "column": "kap_knowledge", "type": "continuous"},
                {"name": "Outcome", "column": "outcome_bin", "type": "categorical"},
            ],
        },
        "regressions": [
            {
                "model": "multivariable",
                "family": "ols",
                "outcome": "score_cont",
                "predictors": [{"variable": "age", "type": "continuous"}, {"variable": "bmi", "type": "continuous"}],
            },
            {
                "model": "multivariable",
                "family": "logistic",
                "outcome": "outcome_bin",
                "predictors": [{"variable": "age", "type": "continuous"}, {"variable": "bmi", "type": "continuous"}],
            },
            {
                "model": "univariable",
                "family": "firth_logistic",
                "outcome": "rare_sep",
                "predictors": [{"variable": "sex", "type": "categorical", "reference": "Female"}],
            },
            {
                "model": "multivariable",
                "family": "modified_poisson",
                "outcome": "outcome_bin",
                "predictors": [{"variable": "age", "type": "continuous"}, {"variable": "bmi", "type": "continuous"}],
            },
        ],
    }

    res = run_sap_analysis(csv_path, sap_spec, project_dir=tmp_path)
    assert res["participant_flow"]["initial_n"] == 25
    assert res["participant_flow"]["analytic_n"] == 24
    assert res["cleaning_log"]["totals_by_column"]["age"] >= 1
    assert res["subscales"][0]["reverse_scored_verified"] is True
    assert res["subscales"][0]["cronbach_alpha"] is not None
    assert res["subscales"][0]["cronbach_alpha"] > 0.8
    assert res["validation"]["passed"] is True
    assert len(res["stats"]["regressions"]) == 4

    firth_term = res["stats"]["regressions"][2]["terms"][0]
    assert 10.0 < firth_term["estimate"] < 1e4
    assert firth_term["ci_upper"] < 1e6  # Finite under complete separation (vs unpenalized infinity)
    poisson_reg = res["stats"]["regressions"][3]
    assert poisson_reg["effect_measure"] == "aPR"
    assert (tmp_path / "meta" / "stats.json").is_file()
    assert (tmp_path / "meta" / "observational_tables.md").is_file()
    assert (tmp_path / "meta" / "observational_stats_validation.json").is_file()


# ---------------------------------------------------------------------------
# B1: Pipeline Conveyor (ScreeningDB -> Manifest -> Appraisal -> IMRAD)
# ---------------------------------------------------------------------------


def test_pipeline_conveyor_end_to_end(tmp_path: Path) -> None:
    db = ScreeningDB(tmp_path / "screening.db")
    r_ids = db.insert_records(
        [
            {
                "title": "Randomized trial of intervention X in adults",
                "authors": ["Smith, John", "Doe, Jane"],
                "first_author_norm": "Smith",
                "year": "2023",
                "doi": "10.1000/test.1",
                "pmid": "11111111",
            },
            {
                "title": "Excluded editorial commentary",
                "authors": ["Brown, Bob"],
                "first_author_norm": "Brown",
                "year": "2022",
            },
        ]
    )
    r_id1, r_id2 = r_ids
    db.resolve_ta_conflict(r_id1, "INCLUDE", "Eligible trial")
    db.resolve_ta_conflict(r_id2, "EXCLUDE", "Wrong study type")
    db.record_fulltext_decision(r_id1, "RETRIEVED", "INCLUDE", verbatim_quote="randomized", page_number=1)

    bundle_root = tmp_path / "studies"
    sfolder = bundle_root / "Smith_2023"
    sfolder.mkdir(parents=True)
    (sfolder / "main.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (sfolder / "supplement_table_s1.csv").write_text("arm,n\nTx,50\n", encoding="utf-8")

    manifest = build_extraction_manifest_from_screening_db(
        tmp_path / "screening.db",
        tmp_path / "meta" / "extraction_manifest.json",
        bundle_root=bundle_root,
    )
    assert manifest["included_count"] == 1
    assert manifest["studies"][0]["pdf_path"] is not None
    assert len(manifest["studies"][0]["supplement_paths"]) == 1

    ext_path = tmp_path / "meta" / "extracted_studies.json"
    ext_path.write_text(
        json.dumps(
            {
                "studies": [
                    {
                        "study_id": "Smith_2023",
                        "doi": "10.1000/test.1",
                        "pmid": "11111111",
                        "title": "Randomized trial of intervention X",
                        "year": "2023",
                        "cells": [
                            {"field": "study_design", "value": "Randomized controlled trial"},
                            {"field": "primary_outcome", "value": "Mortality"},
                        ],
                    },
                    {
                        "study_id": "Lee_2024",
                        "title": "Retrospective cohort study",
                        "year": "2024",
                        "cells": [
                            {"field": "study_design", "value": "Observational cohort"},
                            {"field": "primary_outcome", "value": "Mortality"},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    app_inputs = build_appraisal_inputs_from_extractions(
        ext_path,
        study_design="auto",
        pre_specified_confounders=["Age", "Baseline Severity"],
        output_dir=tmp_path / "meta",
    )
    assert app_inputs["rob2_count"] == 1
    assert app_inputs["robins_i_count"] == 1
    assert app_inputs["inspect_sr_count"] == 1
    assert app_inputs["robins_i_inputs"][0]["pre_specified_confounders"] == ["Age", "Baseline Severity"]

    # Feed real pooling output and test assemble_deterministic_review_sections
    run_project_meta_pooling(
        [
            MetaOutcomeSpec(
                outcome="Mortality",
                effect_measure="OR",
                studies=[
                    StudyEffectInput(study_id="S1", events_treatment=5, n_treatment=50, events_control=12, n_control=50),
                    StudyEffectInput(study_id="S2", events_treatment=7, n_treatment=60, events_control=15, n_control=60),
                    StudyEffectInput(study_id="S3", events_treatment=6, n_treatment=55, events_control=14, n_control=55),
                ],
            )
        ],
        tmp_path,
        render_plots=False,
    )
    imrad = assemble_deterministic_review_sections(tmp_path, output_path=tmp_path / "outputs" / "assembled.md")
    md = imrad["markdown"]
    assert "meta/meta_pooling_results.json" in imrad["artifacts_used"]
    assert "Mortality" in md
    assert "NOT_YET_RUN" not in imrad["sections"]["Results"].split("Study Selection")[-1]
    assert "[1] Smith_2023" in md


# ---------------------------------------------------------------------------
# B2 & B3: Frozen-Block Rewriting + Extended Unified Quality Gates
# ---------------------------------------------------------------------------


def test_frozen_rewrite_and_extended_quality_gates(tmp_path: Path) -> None:
    draft = (
        "# Abstract\n\nCYP2B6*6 carriers showed higher exposure (P = 0.004).\n\n"
        "## Results\n\n"
        "| Subgroup | Effect |\n|---|---|\n| Carriers | 1.92 |\n\n"
        "## References\n\n[1] Smith J (2023). doi:10.1000/abc\n"
    )
    frozen, fmap = freeze_non_prose_blocks(draft)
    assert len(fmap) == 2  # Table + References
    assert "1.92" not in frozen
    assert "doi:10.1000/abc" not in frozen
    restored = restore_non_prose_blocks(frozen, fmap)
    assert restored == draft

    # Drift detection rolls back when LLM drops gene allele or changes P-value
    bad_polish = safe_polish_markdown(
        draft,
        lambda t: t.replace("CYP2B6*6", "variant").replace("P = 0.004", "P = 0.050"),
        rollback_on_drift=True,
    )
    assert bad_polish["rolled_back"] is True
    assert bad_polish["final_text"] == draft

    clean_polish = safe_polish_markdown(
        draft,
        lambda t: t.replace("showed higher exposure", "demonstrated elevated concentrations"),
        rollback_on_drift=True,
    )
    assert clean_polish["rolled_back"] is False
    assert "| Carriers | 1.92 |" in clean_polish["final_text"]
    assert "doi:10.1000/abc" in clean_polish["final_text"]

    # B3: run_post_draft_quality_gates catches inline math mismatch & placeholder tokens
    router = StudyRouter(StudySpec(study_type="cross-sectional"))
    bad_gate = run_post_draft_quality_gates(
        "# Title\n\n## Abstract\n\nOverall 10/100 (25.0%) improved [INSERT_VALUE].\n",
        study_router=router,
        out_path=tmp_path / "gate_out",
    )
    assert bad_gate["inline_math_verdict"] == "FAIL"
    assert bad_gate["placeholder_scan_verdict"] == "FAIL"
    assert bad_gate["passed"] is False


# ---------------------------------------------------------------------------
# C1: PRISMA Flow Diagram (PNG & SVG) & export_audit_pack Contract
# ---------------------------------------------------------------------------


def test_prisma_flow_diagram_and_audit_pack_flag(tmp_path: Path) -> None:
    db = ScreeningDB(tmp_path / "screening.db")
    r1, r2, r3 = db.insert_records(
        [
            {"title": "Included study", "source_type": "database"},
            {"title": "Excluded abstract", "source_type": "database"},
            {"title": "Excluded fulltext", "source_type": "register"},
        ]
    )
    db.resolve_ta_conflict(r1, "INCLUDE")
    db.resolve_ta_conflict(r2, "EXCLUDE")
    db.resolve_ta_conflict(r3, "INCLUDE")
    db.record_fulltext_decision(r1, "RETRIEVED", "INCLUDE")
    db.record_fulltext_decision(r3, "RETRIEVED", "EXCLUDE", exclusion_codes="WRONG_OUTCOME")

    default_files = export_audit_pack(db, tmp_path / "audit_default", include_flow_diagram=False)
    assert len(default_files) == 8

    with_diag = export_audit_pack(db, tmp_path / "audit_diag", framework="prisma_scr", include_flow_diagram=True)
    assert len(with_diag) == 10
    assert with_diag["prisma_flow_diagram.png"].stat().st_size > 1000
    assert "<svg" in with_diag["prisma_flow_diagram.svg"].read_text(encoding="utf-8")

    prior_imgs = render_prisma_flow_diagram(db, tmp_path / "prior_flow.png", framework="prior", formats=("png", "svg"))
    assert len(prior_imgs) == 2 and all(p.is_file() for p in prior_imgs)


# ---------------------------------------------------------------------------
# C2: Core-6 EQUATOR Checklist Exporter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("guideline", sorted(EQUATOR_GUIDELINE_SPECS.keys()))
def test_equator_exporter_all_six_core_guidelines(tmp_path: Path, guideline: str) -> None:
    sample_ms = (
        "# Systematic Review and Cross-Sectional Overview Title\n\n"
        "## Abstract\n\nBackground, methods, results (95% CI 1.1 to 2.2), and conclusion.\n\n"
        "## Introduction\n\nRationale, burden, objective, PICO, and PCC aims.\n\n"
        "## Methods\n\nEligibility criteria, PubMed/Scopus search strategy, screening, data extraction, "
        "RoB 2, INSPECT-SR, AMSTAR 2, ROBIS, overlap CCA, regression, random-effects REML HKSJ I2, Egger funnel, GRADE, IRB, PROSPERO.\n\n"
        "## Results\n\nPRISMA counts, characteristics, Table 1, pooled OR 0.72 (95% CI 0.55 to 0.94), certainty moderate.\n\n"
        "## Discussion\n\nHowever limitations, bias, gaps, and implications.\n\n"
        "## Declarations\n\nFunding, competing interests, ethics, and data availability.\n"
    )
    out = audit_and_export_equator_checklist(sample_ms, guideline=guideline, output_dir=tmp_path / guideline)
    assert out["guideline"] == guideline
    assert out["reported_count"] + out["partial_count"] > 0
    assert out["pages_verified"] is False
    assert all(r["page"] in {"PDF_PENDING", "N/A"} for r in out["rows"])
    assert Path(out["json_path"]).is_file()
    assert Path(out["csv_path"]).is_file()
    docx_p = Path(out["docx_path"])
    assert docx_p.is_file()
    doc = Document(docx_p)
    assert len(doc.tables) == 1 and len(doc.tables[0].rows) == len(EQUATOR_GUIDELINE_SPECS[guideline]["items"]) + 1


# ---------------------------------------------------------------------------
# C3: Journal Venue Profiles & Submission Packager
# ---------------------------------------------------------------------------


def test_venue_profiles_declarations_and_submission_packager(tmp_path: Path) -> None:
    for pname in (
        "general_medical_jama_lancet",
        "specialty_clinical_journal",
        "nature_portfolio_article",
        "plos_bmc_open",
    ):
        prof = load_journal_venue_profile(pname)
        assert prof["profile_id"] == pname

    ms_path = tmp_path / "manuscript.md"
    ms_path.write_text(
        "# Manuscript\n\n"
        "## Abstract\n\nStructured summary with 120 participants.\n\n"
        "## Introduction\n\nClinical rationale.\n\n"
        "## Methods\n\nStudy methods registered in PROSPERO.\n\n"
        "## Results\n\nObserved OR = 0.75.\n\n"
        "## Discussion\n\nBalanced interpretation.\n\n"
        "## References\n\n1. Reference A.\n",
        encoding="utf-8",
    )
    spec_path = tmp_path / "study_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "title": "Test Clinical Review",
                "study_type": "systematic",
                "funding": "No external funding received.",
                "competing_interests": "The authors declare no competing interests.",
                "ethics_approval": "Not applicable (secondary literature synthesis).",
                "data_availability": "All extracted data are included in the supplementary files.",
                "registration_id": "PROSPERO CRD42026000001",
            }
        ),
        encoding="utf-8",
    )

    decl = compile_declarations_and_title_page(
        {"title": "Minimal"},
        output_dir=tmp_path / "decl_missing",
    )
    assert "[METADATA_MISSING:" in decl["title_page_markdown"]
    assert "[METADATA_MISSING:" in decl["declarations_markdown"]

    prof_jama = load_journal_venue_profile("general_medical_jama_lancet")
    comp = check_venue_compliance(ms_path.read_text(encoding="utf-8"), prof_jama, declarations_text=decl["declarations_markdown"])
    assert comp["passed"] is True

    extra_fig = tmp_path / "fig1.png"
    extra_fig.write_bytes(b"PNG_PLACEHOLDER")
    pkg = build_submission_package(
        tmp_path,
        ms_path,
        output_dir=tmp_path / "pkg_out",
        profile_name="general_medical_jama_lancet",
        extra_files=[extra_fig],
        authors=[{"name": "Ada Lovelace", "affiliation": "Dept Med", "orcid": "0000-0000-0000-0001", "credit_roles": ["Writing"], "corresponding": True, "email": "ada@example.org"}],
    )
    assert Path(pkg["manifest_path"]).is_file()
    sums_lines = Path(pkg["sha256sums_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_lines) >= 6
    pkg_dir = Path(pkg["package_dir"])
    for item in pkg["files"]:
        expected = hashlib.sha256((pkg_dir / item["filename"]).read_bytes()).hexdigest()
        assert item["sha256"] == expected


# ---------------------------------------------------------------------------
# D2: Peer-Review Rebuttal Parser & Diff Verifier
# ---------------------------------------------------------------------------


def test_rebuttal_forensics_parser_diff_verification_and_docx(tmp_path: Path) -> None:
    comments = (
        "Reviewer 1\n"
        "1.1 Clarify missingness assumption in Methods.\n"
        "1.2 Report sensitivity I2.\n"
        "Reviewer 2\n"
        "2.1 Explain clinical applicability.\n"
    )
    parsed = parse_reviewer_comments(comments)
    assert len(parsed) == 3

    base_ms = (
        "# Title\n\n## Methods\n\nWe pooled trials using random effects.\n\n"
        "## Results\n\nOverall OR = 0.72.\n\n"
        "## Discussion\n\nClinicians should weigh benefits carefully.\n"
    )
    rev_ms = (
        "# Title\n\n## Methods\n\nWe pooled trials using random effects.\n"
        "Sensitivity analyses assumed informative missingness for dropouts.\n\n"
        "## Results\n\nOverall OR = 0.72; leave-one-out heterogeneity was I2 = 18%.\n\n"
        "## Discussion\n\nClinicians should weigh benefits carefully.\n"
    )

    good_responses = {
        "responses": [
            {
                "comment_id": "Reviewer1_1.1",
                "response": "Added missingness sensitivity description.",
                "action_taken": "revised",
                "section_locator": "Section 'Methods'",
                "revised_quote": "Sensitivity analyses assumed informative missingness for dropouts.",
            },
            {
                "comment_id": "Reviewer1_1.2",
                "response": "Added leave-one-out I2 statistic.",
                "action_taken": "revised",
                "section_locator": "Section 'Results'",
                "revised_quote": "leave-one-out heterogeneity was I2 = 18%.",
            },
            {
                "comment_id": "Reviewer2_2.1",
                "response": "Already covered explicitly in Discussion paragraph 1.",
                "action_taken": "no_change",
                "section_locator": "Section 'Discussion'",
            },
        ]
    }
    ok_res = audit_and_export_rebuttal(
        comments,
        good_responses,
        baseline_manuscript=base_ms,
        revised_manuscript=rev_ms,
        output_dir=tmp_path / "rebuttal_ok",
    )
    assert ok_res["passed"] is True
    assert Path(ok_res["rebuttal_docx_path"]).is_file()
    assert Path(ok_res["rebuttal_md_path"]).is_file()

    # Fake quote that wasn't actually edited in diff (existed in base_ms untouched) + missing ask
    bad_responses = {
        "responses": [
            {
                "comment_id": "Reviewer1_1.1",
                "response": "Clarified.",
                "action_taken": "revised",
                "section_locator": "Section 'Methods'",
                "revised_quote": "We pooled trials using random effects.",
            }
        ]
    }
    bad_res = audit_and_export_rebuttal(
        comments,
        bad_responses,
        baseline_manuscript=base_ms,
        revised_manuscript=rev_ms,
    )
    codes = {f["code"] for f in bad_res["findings"]}
    assert bad_res["passed"] is False
    assert "NO_ACTUAL_DIFF_FOR_QUOTED_REVISION" in codes
    assert "MISSING_SUB_ASK_RESPONSE" in codes


# ---------------------------------------------------------------------------
# D3: Multi-File Study Evidence Bundles, Supplement Extraction, Legal OA Resolver
# ---------------------------------------------------------------------------


def test_study_bundles_supplement_extraction_and_oa_resolver(tmp_path: Path) -> None:
    root = tmp_path / "bundles"
    sdir = root / "TrialX_2025"
    sdir.mkdir(parents=True)
    main_pdf = sdir / "main.pdf"
    main_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    supp_docx = sdir / "supplement_appendix.docx"
    sdoc = Document()
    sdoc.add_paragraph("Supplemental Table S2 shows baseline HbA1c = 8.4% in intervention arm.")
    sdoc.save(supp_docx)

    supp_xlsx = sdir / "supplement_counts.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Arm", "Events", "Total"])
    ws.append(["Drug", 12, 100])
    wb.save(supp_xlsx)

    erratum_txt = sdir / "erratum_note.txt"
    erratum_txt.write_text("Erratum: Table 1 sample size corrected from 198 to 200.", encoding="utf-8")

    (sdir / "nct_registry.json").write_text(json.dumps({"nct_id": "NCT05550001"}), encoding="utf-8")

    discovered = discover_study_bundles(root)
    assert len(discovered) == 1
    bnd = discovered[0]
    assert bnd.primary_pdf == main_pdf
    assert len(bnd.supplement_paths) == 2
    assert len(bnd.erratum_paths) == 1
    assert bnd.registry_json["nct_id"] == "NCT05550001"

    cache = DoclingParseCache(tmp_path / "cache.sqlite")
    fake_parser = lambda p: {
        "page_texts": {1: "Primary manuscript page 1 reports mortality HR = 0.72."},
        "tables_data": [],
        "imrad_chunks": {"results": "Mortality HR = 0.72."},
        "metadata": {},
        "markdown": "Mortality HR = 0.72.",
    }
    merged = build_bundled_cached_parse(bnd, parse_cache=cache, parser_fn=fake_parser)
    full_txt = merged.full_text()
    assert "mortality HR = 0.72" in full_txt
    assert "baseline HbA1c = 8.4%" in full_txt
    assert "corrected from 198 to 200" in full_txt
    assert "NCT05550001" in full_txt

    # Verify TemplateExtractorSpecialist(include_supplements=True) grounds quotes inside supplement
    fake_llm = SimpleNamespace(
        query_structured=lambda *a, **kw: _LLMStudyExtractionBatch(
            cells=[
                _LLMCellOutput(
                    field="baseline_hba1c",
                    value="8.4%",
                    verbatim_quote="baseline HbA1c = 8.4% in intervention arm",
                    page=2,
                    section="Supplements",
                )
            ]
        )
    )
    tpl = ExtractionTemplate(
        template_name="supp_tpl",
        fields=[TemplateFieldSpec(field="baseline_hba1c", type="string")],
    )
    ext = TemplateExtractorSpecialist(tpl, llm_client=fake_llm, parse_cache=cache, parser_fn=fake_parser)
    ext_res = ext.extract_pdf(main_pdf, study_id="TrialX_2025", include_supplements=True, bundle_dir=root)
    assert ext_res.cells[0].verification_status == "VERIFIED"

    # Legal OA resolver with mocked Europe PMC + Unpaywall HTTP callbacks
    def fake_get(url: str) -> dict:
        if "europepmc" in url and "PMC12345" in url:
            return {
                "resultList": {
                    "result": [
                        {
                            "fullTextUrlList": {
                                "fullTextUrl": [
                                    {
                                        "documentStyle": "pdf",
                                        "availabilityCode": "OA",
                                        "url": "https://europepmc.org/oa/PMC12345.pdf",
                                    }
                                ]
                            }
                        }
                    ]
                }
            }
        if "unpaywall" in url and "open" in url:
            return {"is_oa": True, "best_oa_location": {"url_for_pdf": "https://repo.example/paper.pdf"}}
        return {"is_oa": False}

    def fake_dl(url: str, dest: Path) -> bool:
        dest.write_bytes(b"%PDF-1.4\nOA\n")
        return True

    oa_res = resolve_open_access_pdfs(
        [
            {"study_id": "PMC_Study", "pmcid": "PMC12345"},
            {"study_id": "UPW_Study", "doi": "10.1000/open.1"},
            {"study_id": "Paywalled_Study", "doi": "10.1000/closed.2"},
        ],
        output_dir=tmp_path / "oa_pdfs",
        email="tester@example.org",
        http_get_json=fake_get,
        http_download=fake_dl,
    )
    statuses = {r["study_id"]: r["retrieval_status"] for r in oa_res}
    assert statuses["PMC_Study"] == "OA_DOWNLOADED"
    assert statuses["UPW_Study"] == "OA_DOWNLOADED"
    assert statuses["Paywalled_Study"] == "CLOSED_OR_MANUAL_REQUIRED"


# ---------------------------------------------------------------------------
# CLI End-to-End Subcommands & Core 6 Guardrails & Documentation Parity
# ---------------------------------------------------------------------------


def test_phase6_cli_subcommands_and_docs_parity(tmp_path: Path) -> None:
    assert SUPPORTED_STUDY_TYPES == (
        "systematic",
        "umbrella",
        "scoping",
        "narrative",
        "cross-sectional",
        "thesis",
    )

    proj = tmp_path / "cli_proj"
    proj.mkdir()

    # 1. pool-meta
    pool_in = tmp_path / "pool.json"
    pool_in.write_text(
        json.dumps(
            [
                {
                    "outcome": "Mortality",
                    "effect_measure": "OR",
                    "studies": [
                        {"study_id": "S1", "events_treatment": 5, "n_treatment": 50, "events_control": 12, "n_control": 50},
                        {"study_id": "S2", "events_treatment": 7, "n_treatment": 60, "events_control": 16, "n_control": 60},
                        {"study_id": "S3", "events_treatment": 6, "n_treatment": 55, "events_control": 14, "n_control": 55},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    assert cli_main(["pool-meta", "--input-json", str(pool_in), "--project-dir", str(proj)]) == 0
    assert (proj / "meta" / "meta_pooling_results.json").is_file()

    # 2. analyze-dataset
    csv_f = tmp_path / "obs.csv"
    csv_f.write_text(
        "grp,x,y\nA,10,1\nA,12,0\nB,14,1\nB,16,0\nA,11,0\nB,15,1\nA,13,0\nB,18,1\n",
        encoding="utf-8",
    )
    sap_f = tmp_path / "sap.json"
    sap_f.write_text(
        json.dumps(
            {
                "table1": {"group_col": "grp", "variables": [{"name": "x", "type": "continuous"}]},
                "regressions": [{"model": "univariable", "family": "logistic", "outcome": "y", "predictors": ["x"]}],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["analyze-dataset", "--csv", str(csv_f), "--sap-json", str(sap_f), "--project-dir", str(proj)]) == 0
    assert (proj / "meta" / "stats.json").is_file()

    # 3. conveyor assemble-imrad
    ms_out = proj / "outputs" / "draft.md"
    assert cli_main(["conveyor", "assemble-imrad", "--project-dir", str(proj), "--out", str(ms_out)]) == 0
    assert ms_out.is_file()

    # 4. export-prisma-diagram
    stats_f = tmp_path / "prisma_stats.json"
    stats_f.write_text(
        json.dumps(
            {
                "identified_databases": 100,
                "identified_registers": 10,
                "identified_other": 0,
                "identified_total": 110,
                "duplicates_removed": 20,
                "records_screened": 90,
                "records_excluded_ta": 70,
                "reports_sought": 20,
                "reports_not_retrieved": 2,
                "reports_assessed": 18,
                "reports_excluded_ft": 10,
                "studies_included": 8,
            }
        ),
        encoding="utf-8",
    )
    diag_out = tmp_path / "prisma.png"
    assert cli_main(["export-prisma-diagram", "--stats-json", str(stats_f), "--out", str(diag_out)]) == 0
    assert diag_out.is_file() and (tmp_path / "prisma.svg").is_file()

    # 5. export-checklist
    assert cli_main(["export-checklist", "--manuscript", str(ms_out), "--guideline", "PRISMA_2020", "--out-dir", str(tmp_path / "chk")]) == 0
    assert (tmp_path / "chk" / "equator_checklist_PRISMA_2020.docx").is_file()

    # 6. package-submission
    assert cli_main(["package-submission", "--project-dir", str(proj), "--manuscript", str(ms_out), "--out-dir", str(tmp_path / "sub")]) == 0
    assert (tmp_path / "sub" / "submission_package" / "SHA256SUMS.txt").is_file()

    # 7. rebuttal-audit
    cfile = tmp_path / "c.txt"
    cfile.write_text("1. Clarify outcome.\n", encoding="utf-8")
    bfile = tmp_path / "b.md"
    bfile.write_text("## Results\n\nOld text.\n", encoding="utf-8")
    rfile = tmp_path / "r.md"
    rfile.write_text("## Results\n\nAdded primary outcome clarification.\n", encoding="utf-8")
    resp_file = tmp_path / "resp.json"
    resp_file.write_text(
        json.dumps(
            {
                "Reviewer1_1": {
                    "response": "Added clarification.",
                    "section_locator": "Section 'Results'",
                    "revised_quote": "Added primary outcome clarification.",
                }
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(
        [
            "rebuttal-audit",
            "--comments", str(cfile),
            "--responses", str(resp_file),
            "--baseline", str(bfile),
            "--revised", str(rfile),
            "--out-dir", str(tmp_path / "reb"),
        ]
    ) == 0
    assert (tmp_path / "reb" / "rebuttal_letter.docx").is_file()

    repo_root = Path(__file__).resolve().parent.parent
    arch_txt = (repo_root / "ARCHITECTURE.md").read_text(encoding="utf-8")
    readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
    for token in ("meta_pooling.py", "sap_analyzer.py", "frozen_rewrite.py", "equator_exporter.py", "submission_packager.py", "rebuttal_forensics.py", "study_bundle.py"):
        assert token in arch_txt
    for cmd in ("pool-meta", "analyze-dataset", "conveyor", "export-prisma-diagram", "export-checklist", "package-submission", "rebuttal-audit", "--rollback-on-drift", "--assemble-imrad"):
        assert cmd in readme_txt
