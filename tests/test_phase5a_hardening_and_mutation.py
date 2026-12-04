"""Phase 5A hardening unit tests and seeded-defect mutation harness."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

import main as app_main
from meddraft_ai.cli import main as cli_main
from meddraft_ai.core import (
    TriStateVerdict,
    normalize_scientific_text,
    read_csv_safe,
    require_columns,
    safe_remove_reference,
    sub_once,
)
from meddraft_ai.core.study_router import StudyRouter, StudySpec
from meddraft_ai.export.packaging_parity import (
    generate_manifest_and_checksums,
    verify_packaging_parity,
)
from meddraft_ai.screening.prisma_exporter import evaluate_prisma_balance
from meddraft_ai.validation.causal_linter import lint_causal_language
from meddraft_ai.validation.claim_ledger import (
    VALID_CLAIM_STATUSES,
    ClaimLedger,
    ClaimRecord,
    audit_analysis_sets,
    audit_cross_document_drift,
    load_analysis_sets,
)
from meddraft_ai.validation.claim_linter import (
    CLAIM_LINT_CSV_COLUMNS,
    export_claim_lint_report,
    lint_claims,
)
from meddraft_ai.validation.manuscript_integrity import (
    audit_manuscript_integrity,
    check_bidirectional_citations,
    check_citation_placement,
    check_float_order_and_citations,
)
from meddraft_ai.validation.reference_validator import (
    Citation,
    ValidationResult,
    build_crossref_summary,
    generate_report,
    validate_citation,
)
from meddraft_ai.validation.universal_fidelity import verify_universal_fidelity


def _valid_prisma_stats() -> dict[str, object]:
    return {
        "identified_databases": 90,
        "identified_registers": 10,
        "identified_other": 0,
        "identified_total": 100,
        "duplicates_removed": 20,
        "records_screened": 80,
        "ta_pending": 0,
        "records_excluded_ta": 60,
        "reports_sought": 20,
        "reports_not_retrieved": 2,
        "reports_assessed": 18,
        "ft_pending": 0,
        "reports_excluded_ft": 8,
        "studies_included": 10,
        "ft_exclusion_reasons": {"WRONG_DESIGN": 5, "NO_OUTCOME": 3},
    }


def _broken_prisma_stats() -> dict[str, object]:
    bad = _valid_prisma_stats()
    bad["records_screened"] = 50  # breaks identified - duplicates == screened
    return bad


# ---------------------------------------------------------------------------
# 1. Safe IO & Encoding Primitives (meddraft_ai.core.safe_ops)
# ---------------------------------------------------------------------------


def test_sub_once_exact_vs_missing_and_ambiguous() -> None:
    src = "alpha BETA gamma"
    assert sub_once(src, "BETA", "beta") == "alpha beta gamma"

    with pytest.raises(ValueError):
        sub_once(src, "MISSING", "x", label="missing_test")

    with pytest.raises(ValueError):
        sub_once("dup dup", "dup", "one", label="dup_test")


def test_read_csv_safe_strips_bom_and_require_columns() -> None:
    headers = ["\ufeffreceptor", "ic50_nm", "ki_nm"]
    with pytest.raises(ValueError) as exc_info:
        require_columns(headers, ["receptor", "ic50_nm"], context="bom-test")
    assert "receptor" in str(exc_info.value)
    assert "utf-8-sig" in str(exc_info.value)

    assert require_columns(["receptor", "ic50_nm", "extra"], ["receptor", "ic50_nm"]) == [
        "receptor",
        "ic50_nm",
    ]


def test_read_csv_safe_on_bom_file(tmp_path: Path) -> None:
    csv_path = tmp_path / "scores.csv"
    csv_path.write_text("\ufeffreceptor,score\nEGFR,-7.749\n", encoding="utf-8")

    rows = read_csv_safe(csv_path, required_columns=["receptor", "score"])
    assert len(rows) == 1
    assert rows[0]["receptor"] == "EGFR"
    assert rows[0]["score"] == "-7.749"

    with pytest.raises(ValueError):
        read_csv_safe(csv_path, required_columns=["receptor", "missing_col"])


def test_normalize_scientific_text() -> None:
    raw = "Docking score was \u22127.749 kcal/mol (p = 1.6 \u00d7 10\u207b\u00b2, q < 10\u207b\u2074, R\u00b2 = 0.84)."
    norm = normalize_scientific_text(raw)
    assert "-7.749" in norm
    assert "1.6e-2" in norm
    assert "1e-4" in norm
    assert "R2 = 0.84" in norm


def test_safe_remove_reference_boundary_and_unicode() -> None:
    bib = (
        "1. Sun, J. (2022). Docking benchmark. J Chem Inf. https://doi.org/10.1000/sun2022\n"
        "2. Sung, K. (2023). Kinase panel. Nat Methods. https://doi.org/10.1000/sung2023\n"
        "3. Garc\u00eda-L\u00f3pez, M. (2021). Assay design. Eur J Med Chem. https://doi.org/10.1000/garcia2021\n"
    )
    cleaned_doi, n1 = safe_remove_reference(bib, doi="10.1000/sun2022")
    assert n1 == 1
    assert "Sun, J. (2022)" not in cleaned_doi
    assert "Sung, K. (2023)" in cleaned_doi

    cleaned_sun, n2 = safe_remove_reference(bib, author_surname="Sun", year=2022)
    assert n2 == 1
    assert "Sun, J. (2022)" not in cleaned_sun
    assert "Sung, K. (2023)" in cleaned_sun

    cleaned_unicode, n3 = safe_remove_reference(bib, author_surname="Garc\u00eda-L\u00f3pez", year=2021)
    assert n3 == 1
    assert "Garc\u00eda-L\u00f3pez" not in cleaned_unicode
    assert "Sung, K. (2023)" in cleaned_unicode


# ---------------------------------------------------------------------------
# 2. Universal Fidelity with Scientific Normalization
# ---------------------------------------------------------------------------


def test_universal_fidelity_scientific_notation_and_verdict(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    meta_dir = project_dir / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "docking_stats.json").write_text(
        json.dumps(
            {
                "egfr_affinity": -7.749,
                "p_value": 0.016,
                "r2": 0.84,
            }
        ),
        encoding="utf-8",
    )

    draft = (
        "EGFR docking affinity reached \u22127.749 kcal/mol "
        "(p = 1.6 \u00d7 10\u207b\u00b2, R\u00b2 = 0.84)."
    )
    report = verify_universal_fidelity(draft, project_dir=project_dir)
    assert report.verdict == "PASS"
    assert report.passed is True
    assert report.to_dict()["verdict"] == "PASS"

    vacuous_report = verify_universal_fidelity(
        "Qualitative discussion without quantitative measurements.",
        project_dir=project_dir,
    )
    assert vacuous_report.verdict == "VACUOUS"

    bad_report = verify_universal_fidelity(
        "EGFR docking affinity reached \u221299.99 kcal/mol.",
        project_dir=project_dir,
    )
    assert bad_report.verdict == "FAIL"
    assert bad_report.passed is False


# ---------------------------------------------------------------------------
# 3. Claim Ledger, Drift Audit, and Analysis Set Registry
# ---------------------------------------------------------------------------


def test_claim_ledger_statuses_hashes_and_roundtrip(tmp_path: Path) -> None:
    assert VALID_CLAIM_STATUSES == {
        "COMPUTED",
        "READ_FROM_SOURCE",
        "INFERRED",
        "PENDING",
        "NOT_ESTABLISHED",
        "NOT_REPORTED",
    }

    with pytest.raises(ValueError):
        ClaimRecord(claim_id="C1", key="n_total", value=100, status="HALLUCINATED")

    src = tmp_path / "metrics.json"
    src.write_text(json.dumps({"n_total": 42}), encoding="utf-8")
    digest = ClaimLedger.compute_file_sha256(src)

    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="C_N",
            key="n_total",
            value=42,
            unit="compounds",
            source_path=str(src),
            source_sha256=digest,
            extraction_method="json_read",
            execution_id="exec-1",
            status="READ_FROM_SOURCE",
        )
    )
    assert ledger.verify_source_hashes() == []

    saved = tmp_path / "ledger.json"
    ledger.save(saved)
    loaded = ClaimLedger.load(saved)
    assert loaded.get("C_N") is not None
    assert loaded.find_by_key("n_total")[0].value == 42

    # Mutate file -> hash mismatch
    src.write_text(json.dumps({"n_total": 43}), encoding="utf-8")
    mismatches = loaded.verify_source_hashes()
    assert len(mismatches) == 1


def test_cross_document_drift_and_analysis_sets(tmp_path: Path) -> None:
    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="C1",
            key="filtered compounds",
            value=120,
            status="COMPUTED",
            aliases=["n_filtered"],
        )
    )

    ok_files = {
        "results.md": "After filtering, n_filtered = 120 compounds remained (70 active + 50 inactive = 120).",
        "abstract.md": "We retained 120 compounds across 3 scaffolds.",
    }
    pass_rep = audit_cross_document_drift(
        ok_files,
        ledger=ledger,
        decompositions=[{"total": 120, "parts": [70, 50], "name": "activity split"}],
        enumerated_totals=[{"stated_total": 3, "parts": [1, 1, 1], "label": "scaffolds"}],
        old_values=[999],
    )
    assert pass_rep.verdict == "PASS"

    fail_files = {
        "results.md": "After filtering, n_filtered = 135 compounds remained, down from old count 999.",
        "abstract.md": "We retained n_filtered = 120 compounds.",
    }
    fail_rep = audit_cross_document_drift(
        fail_files,
        ledger=ledger,
        decompositions=[{"total": 120, "parts": [70, 40], "name": "broken split"}],
        enumerated_totals=[{"stated_total": 4, "parts": [1, 1, 1], "label": "broken enum"}],
        old_values=[999],
    )
    assert fail_rep.verdict == "FAIL"
    codes = {f.code for f in fail_rep.findings}
    assert {
        "LEDGER_VALUE_DRIFT",
        "CROSS_DOCUMENT_CONFLICT",
        "DECOMPOSITION_MISMATCH",
        "ENUMERATED_TOTAL_MISMATCH",
        "STALE_VALUE_SURVIVED",
    }.issubset(codes)

    spec = StudySpec.from_mapping(
        {
            "study_id": "egfr-1",
            "study_type": "observational",
            "analysis_sets": {
                "included_studies": ["Erlotinib", "Gefitinib"],
                "unsimulated_items": ["Osimertinib"],
            },
        }
    )
    assert spec.analysis_sets["unsimulated_items"] == ["Osimertinib"]

    (tmp_path / "study_spec.json").write_text(
        json.dumps({"analysis_sets": spec.analysis_sets}),
        encoding="utf-8",
    )
    loaded_reg = load_analysis_sets(tmp_path)
    assert "Osimertinib" in loaded_reg.unanalyzed_items

    clean_as = audit_analysis_sets("Erlotinib showed strong binding affinity.", loaded_reg)
    assert clean_as.verdict == "PASS"

    bad_as = audit_analysis_sets(
        "Osimertinib demonstrated superior IC50 in our docking run.",
        loaded_reg,
    )
    assert bad_as.verdict == "FAIL"
    assert bad_as.findings[0].code == "UNANALYZED_ITEM_ATTRIBUTED"


# ---------------------------------------------------------------------------
# 4. Claim Linter & Causal Title Linter
# ---------------------------------------------------------------------------


def test_claim_linter_and_csv_export(tmp_path: Path) -> None:
    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="C_DOCK",
            key="docking_score",
            value=-7.7,
            execution_id="exec-clean",
            status="COMPUTED",
        )
    )
    ref_summary = {"n_resolved": 12, "n_total": 12, "failed_dois": []}

    clean_text = (
        "# Methods\n"
        "All pairwise comparisons used two-sided Mann-Whitney U tests (alpha = 0.05).\n\n"
        "# Results\n"
        "Computed docking checks were verified against source metrics and confirmed using CrossRef metadata.\n"
    )
    clean_rep = lint_claims(
        clean_text,
        execution_id="exec-clean",
        ledger=ledger,
        reference_summary=ref_summary,
        audit_dir=tmp_path,
    )
    assert clean_rep.verdict == "PASS"

    json_path, csv_path = export_claim_lint_report(clean_rep, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()
    csv_rows = read_csv_safe(csv_path, required_columns=CLAIM_LINT_CSV_COLUMNS)
    assert isinstance(csv_rows, list)

    bad_text = (
        "# Methods\n"
        "Groups were compared using one-sided Mann-Whitney tests.\n\n"
        "# Results\n"
        "Every reference was 100% verified cleanly. "
        "Candidate A achieved the highest potency (-9.5) among tested analogues. "
        "Candidate A significantly outperformed Candidate B despite mean 5.1 \u00b1 1.1 "
        "vs 4.9 \u00b1 1.0 (CI: 4.0-6.2 vs CI: 3.9-6.0). "
        "A two-sided Mann-Whitney test yielded p = 0.04.\n"
    )
    bad_rep = lint_claims(bad_text, execution_id="")
    assert bad_rep.verdict == "FAIL"
    codes = {v.rule_code for v in bad_rep.violations}
    assert "UNBACKED_VERIFICATION_CLAIM" in codes
    assert "UNVERIFIED_SUPERLATIVE" in codes
    assert "OVERLAPPING_INTERVAL_SUPERIORITY" in codes
    assert "CONFLICTING_TEST_SIDEDNESS" in codes

    missing_side_text = "# Results\nThe Mann-Whitney test yielded p = 0.03 without further detail.\n"
    missing_rep = lint_claims(missing_side_text)
    assert missing_rep.verdict == "FAIL"
    assert any(v.rule_code == "MISSING_TEST_SIDEDNESS" for v in missing_rep.violations)


def test_causal_linter_title_rule() -> None:
    bad_draft = (
        "# Hydrophobicity governs EGFR inhibitor selectivity\n\n"
        "In this cross-sectional analysis, ligand logP was associated with binding affinity.\n"
    )
    rep = lint_causal_language(bad_draft, study_type="cross-sectional")
    assert rep.verdict == "FAIL"
    assert any(v.rule_code == "CAUSAL_TITLE" for v in rep.violations)

    good_draft = (
        "# Association between hydrophobicity and EGFR inhibitor selectivity\n\n"
        "Ligand logP was positively associated with binding affinity across the dataset.\n"
    )
    good_rep = lint_causal_language(good_draft, study_type="cross-sectional")
    assert good_rep.verdict == "PASS"


# ---------------------------------------------------------------------------
# 5. Manuscript Integrity & Reference Validator Upgrades
# ---------------------------------------------------------------------------


def test_manuscript_integrity_floats_placement_and_bidirectional() -> None:
    good_doc = (
        "# Abstract\n"
        "We evaluated 120 compounds across two assays.\n\n"
        "# Results\n"
        "Figure 1 shows the workflow. Baseline statistics appear in Table 1, followed by Figure 2 and Table 2. "
        "Prior benchmarks support this pattern (Garc\u00eda, 2021; Smith & Doe, 2022).\n\n"
        "Figure 1: Screening workflow diagram.\n"
        "Figure 2: Affinity correlation scatter plot.\n"
        "Table 1: Compound summary characteristics.\n"
        "Table 2: Regression model coefficients.\n\n"
        "# References\n"
        "1. Garc\u00eda, M. (2021). Assay screen. J Med Chem.\n"
        "2. Smith, A., & Doe, B. (2022). Kinase models. Bioinformatics.\n"
    )
    good_rep = audit_manuscript_integrity(good_doc)
    assert good_rep.verdict == "PASS"
    assert good_rep.passed is True

    # Out-of-order float + caption-only uncited float + undefined float citation
    bad_floats = (
        "# Results\n"
        "See Figure 2 first and then Figure 1, plus Figure 9.\n"
        "Figure 1: Caption A.\n"
        "Figure 2: Caption B.\n"
        "Table 1: Never cited in body text.\n"
    )
    f_res = check_float_order_and_citations(bad_floats)
    assert f_res.verdict == "FAIL"
    f_codes = {f.code for f in f_res.findings}
    assert {"FLOAT_OUT_OF_ORDER", "UNDEFINED_FLOAT_CITATION", "UNCITED_FLOAT"}.issubset(f_codes)

    # Abstract citation + nested parens
    bad_place = (
        "# Abstract\n"
        "Previous work showed potency (Smith, 2020).\n\n"
        "# Results\n"
        "Compound potency matched benchmarks (e.g., as reported earlier (Smith, 2020)).\n"
    )
    p_res = check_citation_placement(bad_place)
    assert p_res.verdict == "FAIL"
    p_codes = {f.code for f in p_res.findings}
    assert {"ABSTRACT_CITATION", "NESTED_PARENTHESES_CITATION"}.issubset(p_codes)

    # Bidirectional mismatch
    bad_bi = (
        "# Results\n"
        "This aligns with GhostAuthor (2024).\n\n"
        "# References\n"
        "1. UnusedAuthor, R. (2020). Forgotten paper.\n"
    )
    b_res = check_bidirectional_citations(bad_bi)
    assert b_res.verdict == "FAIL"
    b_codes = {f.code for f in b_res.findings}
    assert {"CITED_NOT_IN_REFERENCES", "UNCITED_REFERENCE"}.issubset(b_codes)


def test_reference_validator_crossref_summary_notices_and_mismatches(tmp_path: Path) -> None:
    from meddraft_ai.validation.reference_validator import _extract_crossref_notices

    cit = Citation(
        id="smith2023",
        doi="10.1000/retracted",
        title="Actual Expected Title",
        authors=["Smith, J."],
        year="2023",
        journal="J Correct",
    )
    raw_crossref_msg = {
        "DOI": "10.1000/retracted",
        "title": ["Completely Different Retracted Paper Title"],
        "author": [{"family": "Jones", "given": "K."}],
        "issued": {"date-parts": [[2019]]},
        "container-title": ["Other Journal"],
        "update-to": [
            {
                "type": "retraction",
                "label": "Retraction",
                "DOI": "10.1000/retraction-notice",
            }
        ],
    }
    is_ret, is_corr, notices = _extract_crossref_notices(raw_crossref_msg)
    assert is_ret is True
    assert is_corr is False

    normalized_paper = {
        "source": "CrossRef",
        "doi": "10.1000/retracted",
        "title": "Completely Different Retracted Paper Title",
        "authors": ["K. Jones"],
        "year": 2019,
        "journal": "Other Journal",
        "is_retracted": is_ret,
        "is_corrigendum": is_corr,
        "update_notices": notices,
    }

    with patch(
        "meddraft_ai.validation.reference_validator._query_crossref_by_doi",
        return_value=normalized_paper,
    ):
        res = validate_citation(cit, {})

    assert res.is_retracted is True
    assert res.field_matches.get("title_match") is False
    assert res.field_matches.get("first_author_match") is False
    assert res.field_matches.get("year_match") is False
    assert res.field_matches.get("journal_match") is False

    bad_res = ValidationResult(
        citation_id="missing",
        status="not_found",
        confidence="none",
        matched_source="",
        query_doi="10.1000/nope",
        query_title="Missing",
        message="HTTP 404",
    )
    summary = build_crossref_summary([res, bad_res], execution_id="exec-ref")
    assert summary["n_resolved"] == 1
    assert summary["n_total"] == 2
    assert summary["resolution_summary"] == "1 / 2 resolved"
    assert summary["failed_dois"] == ["10.1000/nope"]
    assert "10.1000/retracted" in summary["retracted_dois"]
    assert summary["verdict"] == "FAIL"

    report_path = tmp_path / "ref_report.json"
    generate_report([res, bad_res], str(report_path))
    assert report_path.exists()


# ---------------------------------------------------------------------------
# 6. Packaging Parity, PRISMA Tri-State, CLI, and Main Wiring
# ---------------------------------------------------------------------------


def test_packaging_parity_manifest_and_prisma_balance(tmp_path: Path) -> None:
    canon_dir = tmp_path / "canon"
    consumer_dir = tmp_path / "consumer"
    canon_dir.mkdir()
    consumer_dir.mkdir()

    ms = canon_dir / "manuscript.md"
    ms.write_text("# Title\nFinal manuscript body.\n", encoding="utf-8")
    (consumer_dir / "manuscript.md").write_text("# Title\nFinal manuscript body.\n", encoding="utf-8")

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(ms, arcname="manuscript.md")

    pass_parity = verify_packaging_parity(
        {"manuscript.md": ms},
        consumer_dirs=[consumer_dir],
        zip_archives=[zip_path],
    )
    assert pass_parity.verdict == "PASS"

    # Seed drift in consumer copy
    (consumer_dir / "manuscript.md").write_text("# Title\nStale draft!\n", encoding="utf-8")
    fail_parity = verify_packaging_parity(
        {"manuscript.md": ms},
        consumer_dirs=[consumer_dir],
        zip_archives=[zip_path],
    )
    assert fail_parity.verdict == "FAIL"
    assert any(f.code == "HASH_MISMATCH" for f in fail_parity.findings)

    manifest_csv, checksums = generate_manifest_and_checksums(canon_dir)
    rows = read_csv_safe(manifest_csv, required_columns=["relative_path", "sha256", "size_bytes"])
    assert len(rows) == 1
    assert checksums.exists()
    assert "manuscript.md" in checksums.read_text(encoding="utf-8")

    assert evaluate_prisma_balance({})["verdict"] == "VACUOUS"
    assert evaluate_prisma_balance(_valid_prisma_stats())["verdict"] == "PASS"
    assert evaluate_prisma_balance(_broken_prisma_stats())["verdict"] == "FAIL"


def test_cli_audit_integrity_and_check_drift(tmp_path: Path) -> None:
    proj = tmp_path / "study_proj"
    proj.mkdir()
    doc = proj / "manuscript.md"
    doc.write_text(
        "# Association of X and Y\n\n"
        "# Methods\nAll tests were two-sided.\n\n"
        "# Results\nFigure 1 summarizes counts (Smith, 2021).\n\n"
        "Figure 1: Counts.\n\n"
        "# References\n"
        "1. Smith, J. (2021). Counts study.\n",
        encoding="utf-8",
    )
    ledger_path = proj / "claim_ledger.json"
    ledger = ClaimLedger()
    ledger.register(ClaimRecord(claim_id="C1", key="sample_n", value=50, status="COMPUTED"))
    ledger.save(ledger_path)

    doc_with_claim = proj / "results.md"
    doc_with_claim.write_text("Total sample_n = 50 subjects.\n", encoding="utf-8")

    rc_int = cli_main(
        ["audit-integrity", "--draft", str(doc), "--audit-dir", str(proj / "audit_exports")]
    )
    assert rc_int == 0

    rc_drift = cli_main(
        [
            "check-drift",
            "--ledger",
            str(ledger_path),
            "--file",
            f"results={doc_with_claim}",
        ]
    )
    assert rc_drift == 0

    # Mutate to force non-zero exit
    doc_with_claim.write_text("Total sample_n = 999 subjects.\n", encoding="utf-8")
    rc_drift_fail = cli_main(
        [
            "check-drift",
            "--ledger",
            str(ledger_path),
            "--file",
            f"results={doc_with_claim}",
        ]
    )
    assert rc_drift_fail == 1


def test_main_post_draft_quality_gates_wires_phase5a(tmp_path: Path) -> None:
    proj = tmp_path / "gate_proj"
    cli_main(["init-project", str(proj), "--type", "cross-sectional", "--title", "Docking KAP"])
    out_dir = proj / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    router = StudyRouter.from_project_dir(proj)
    clean_draft = (
        "# Association of LogP and Affinity\n\n"
        "## Methods\nAll comparisons were two-sided.\n\n"
        "## Results\nFigure 1 shows the summary (Smith, 2022).\n\n"
        "Figure 1: Distribution summary.\n\n"
        "## References\n1. Smith, J. (2022). Docking benchmark.\n"
    )

    with patch.object(app_main, "verify_and_report_references", return_value=(1, [])):
        gate_summary = app_main.run_post_draft_quality_gates(
            clean_draft,
            study_router=router,
            out_path=out_dir,
            project_path=proj,
        )

    assert gate_summary["passed"] is True
    assert gate_summary["claim_lint_verdict"] == "PASS"
    assert gate_summary["claim_lint_violations"] == 0
    assert gate_summary["manuscript_integrity_verdict"] == "PASS"
    assert gate_summary["manuscript_integrity_findings"] == 0
    assert (out_dir / "claim_lint_report.json").is_file()
    assert (out_dir / "claim_lint_report.csv").is_file()
    assert (out_dir / "manuscript_integrity_report.json").is_file()


# ---------------------------------------------------------------------------
# 7. Seeded-Defect Mutation Harness (baseline -> PASS, empty -> VACUOUS, defect -> FAIL)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate_name",
    [
        "universal_fidelity",
        "causal_linter",
        "claim_ledger",
        "claim_linter",
        "manuscript_integrity",
        "prisma_exporter",
    ],
)
def test_seeded_defect_mutation_harness(gate_name: str, tmp_path: Path) -> None:
    def _run_gate(mode: str) -> TriStateVerdict:
        if gate_name == "universal_fidelity":
            p = tmp_path / "fid_proj"
            (p / "meta").mkdir(parents=True, exist_ok=True)
            (p / "meta" / "stats.json").write_text(json.dumps({"n": 50, "r2": 0.91}), encoding="utf-8")
            if mode == "baseline":
                return verify_universal_fidelity("N = 50 with R\u00b2 = 0.91.", project_dir=p).verdict
            if mode == "vacuous":
                return verify_universal_fidelity("No numbers here.", project_dir=p).verdict
            return verify_universal_fidelity("N = 500 with R\u00b2 = 0.12.", project_dir=p).verdict

        if gate_name == "causal_linter":
            if mode == "baseline":
                return lint_causal_language(
                    "# Association of exposure and outcome\n\nExposure correlated with outcome.",
                    study_type="cross-sectional",
                ).verdict
            if mode == "vacuous":
                return lint_causal_language("", study_type="cross-sectional").verdict
            return lint_causal_language(
                "# Exposure governs outcome\n\nExposure causes outcome.",
                study_type="cross-sectional",
            ).verdict

        if gate_name == "claim_ledger":
            ledger = ClaimLedger()
            ledger.register(ClaimRecord(claim_id="M1", key="sample_n", value=50, status="COMPUTED"))
            if mode == "baseline":
                return audit_cross_document_drift({"a.md": "sample_n = 50"}, ledger=ledger).verdict
            if mode == "vacuous":
                return audit_cross_document_drift({}).verdict
            return audit_cross_document_drift({"a.md": "sample_n = 75"}, ledger=ledger).verdict

        if gate_name == "claim_linter":
            if mode == "baseline":
                return lint_claims(
                    "# Methods\nAll tests were two-sided.\n\n# Results\nScores differed (p = 0.02).\n"
                ).verdict
            if mode == "vacuous":
                return lint_claims("").verdict
            return lint_claims(
                "# Results\nGroup A achieved the best score (99.1) and 100% verified cleanly."
            ).verdict

        if gate_name == "manuscript_integrity":
            if mode == "baseline":
                return audit_manuscript_integrity(
                    "# Results\nFigure 1 matches (Smith, 2021).\n\n"
                    "Figure 1: Summary.\n\n"
                    "# References\n1. Smith, J. (2021). Paper.\n"
                ).verdict
            if mode == "vacuous":
                return audit_manuscript_integrity("Plain paragraph only.").verdict
            return audit_manuscript_integrity(
                "# Abstract\nBad cite (Ghost, 2024).\n\n# Results\nFigure 2 then Figure 1.\n"
            ).verdict

        if gate_name == "prisma_exporter":
            if mode == "baseline":
                return evaluate_prisma_balance(_valid_prisma_stats())["verdict"]
            if mode == "vacuous":
                return evaluate_prisma_balance({})["verdict"]
            return evaluate_prisma_balance(_broken_prisma_stats())["verdict"]

        raise AssertionError(f"Unknown gate {gate_name}")

    assert _run_gate("baseline") == "PASS"
    assert _run_gate("vacuous") == "VACUOUS"
    assert _run_gate("defect") == "FAIL"
