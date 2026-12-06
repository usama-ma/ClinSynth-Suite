"""Phase 5E Observational / KAP Forensic Hardening tests (offline, anonymized synthetic fixtures).

Covers all 10 guardrails (G1-G10), formal Draft 2020-12 schemas, stochastic BH stability,
half-ULP / MC-SE reproduction, typed group-bound results, inline ranges & table hashes,
provenance timelines, third-party quarantine, generic bracket placeholders, Arabic-Indic cleaning
logs, DOCX merged-cell dedup / pagination, request coverage, CLI subcommands, and prompt rules.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from docx import Document

from meddraft_ai.cli import main as cli_main
from meddraft_ai.validation import (
    CLAIM_RECORD_SCHEMA,
    PROVENANCE_CONCEPT_LEXICON,
    RESULT_RECORD_SCHEMA,
    AnalysisTimeline,
    AnalysisTimelineEntry,
    ArtifactVersionRegistry,
    CleaningRuleEntry,
    DataCleaningLog,
    EvidenceAnchor,
    GroupCount,
    ReproductionItem,
    SoftwareManifestEntry,
    SubgroupStratum,
    ToolLookupRecord,
    TypedClaimRecord,
    TypedResultRecord,
    audit_cleaning_log_against_methods,
    audit_docx_pagination_and_strobe,
    audit_ethics_and_pii_governance,
    audit_inline_ranges_and_fractions,
    audit_ols_diagnostics_and_sensitivity,
    audit_reference_retrieval_tiers,
    audit_request_coverage,
    audit_subgroup_and_collider_inference,
    audit_typed_claims,
    benjamini_hochberg,
    compute_ols_diagnostics,
    detect_unicode_digit_conversions,
    diff_markdown_tables,
    diff_reference_sections,
    evaluate_signoff_readiness,
    evaluate_stochastic_stability,
    extract_docx_tables_dedup,
    generate_software_provenance_sentence,
    half_ulp_tolerance,
    lint_provenance_and_timeline,
    mc_se_tolerance,
    parse_reference_section_fields,
    quarantine_third_party_text,
    render_result_table_markdown,
    run_reproduction_harness,
    run_runtime_preflight,
    run_seeded_mc_bh_grid,
    scan_generic_placeholders,
    validate_forensic_schema,
    validate_groupby_predicate_count,
    validate_typed_result_records,
    verify_abstract_word_count,
    verify_obs_per_parameter,
    verify_ols_power_claim,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# G1: Typed Claim Ledger, Jurisdiction, Quantifier, Failed Lookups, Software
# ---------------------------------------------------------------------------


def test_g1_typed_claim_schema_jurisdiction_quantifier_lookups_and_software() -> None:
    assert CLAIM_RECORD_SCHEMA["$id"] == "clinsynth/claim_record"

    bad_claims = [
        # H08/H09: Claim asserting regional labeling while only US anchor exists + UNSOURCED external fact
        TypedClaimRecord(
            claim_id="C_LABEL",
            text="Insulin-pen Q1 holds verified per regional package labeling.",
            type="verified_against",
            status="SOURCED",
            requested_jurisdiction="regional",
            evidence=[
                EvidenceAnchor(
                    tool_call_id="openfda_001",
                    quoted_span="Prime pen with 2 units before injection.",
                    document_id="NDA-99100",
                    jurisdiction="US",
                )
            ],
        ),
        TypedClaimRecord(
            claim_id="C_EXT",
            text="Regional leaflets outside US require 4 priming clicks.",
            type="external_fact",
            status="UNSOURCED",
            evidence=[],
        ),
        # H10: Quantifier "any" claims all 18 items reversed, but only 1 computed
        TypedClaimRecord(
            claim_id="C_SENS",
            text="Composite association was robust to reversal of any individual item.",
            type="quantified_robustness",
            status="SOURCED",
            evidence=[EvidenceAnchor(tool_call_id="py_sens_01", quoted_span="Item 4 reverse check beta=+0.95")],
            quantifier="any",
            n_claimed=18,
            n_computed=1,
        ),
    ]

    bad_lookups = [
        ToolLookupRecord(target="Device-X Label", status_code=404, succeeded=False, error="Not Found", disclosed_in_report=False),
    ]
    manifest = [
        SoftwareManifestEntry(
            analysis_id="MOD_OLS",
            table_or_output="Table 4 Composite OLS",
            script_path="analysis/composite_ols.py",
            script_sha256="abc123def456",
            software="Python 3.12",
            packages=("scipy", "numpy", "pandas"),
            is_primary=True,
        )
    ]
    bad_ms = (
        "All primary regression analyses were conducted in SPSS v27, with independent verification in Python.\n"
        "Collector clustering is not a problem in this survey.\n"
    )

    rep_fail = audit_typed_claims(
        bad_claims,
        manuscript_text=bad_ms,
        tool_lookups=bad_lookups,
        software_manifest=manifest,
        clustering_stats={"crashed": True, "icc": None, "design_effect": None},
    )
    assert rep_fail["verdict"] == "FAIL"
    codes = {f["code"] for f in rep_fail["findings"]}
    assert {
        "JURISDICTION_MISMATCH",
        "UNSOURCED_CLAIM",
        "QUANTIFIER_EXCEEDS_COMPUTED",
        "FAILED_LOOKUP_UNREPORTED",
        "CRASHED_TEST_REPLACED_BY_ASSERTION",
        "SOFTWARE_PROVENANCE_CONFLICT",
    }.issubset(codes)

    prov_sent = generate_software_provenance_sentence(manifest)
    assert "Python 3.12" in prov_sent
    assert "scipy" in prov_sent

    clean_claims = [
        TypedClaimRecord(
            claim_id="C_OK",
            text="US label confirms priming step.",
            type="verified_against",
            status="SOURCED",
            requested_jurisdiction="US",
            evidence=[EvidenceAnchor(tool_call_id="openfda_002", quoted_span="Dial 2 units to prime.", jurisdiction="US")],
            quantifier="all",
            n_claimed=18,
            n_computed=18,
        )
    ]
    clean_lookups = [ToolLookupRecord(target="Device-X Label", status_code=404, succeeded=False, disclosed_in_report=True)]
    clean_ms = (
        f"{prov_sent}\n"
        "Clustering effect was negligible (ICC = 0.012, design effect = 1.04).\n"
    )
    rep_ok = audit_typed_claims(
        clean_claims,
        manuscript_text=clean_ms,
        tool_lookups=clean_lookups,
        software_manifest=manifest,
        clustering_stats={"crashed": False, "icc": 0.012, "design_effect": 1.04},
    )
    assert rep_ok["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# G2: Reproduction Harness (Half-ULP, +/-3 SE MC) & Obs-Per-Parameter
# ---------------------------------------------------------------------------


def test_g2_reproduction_harness_half_ulp_mc_se_and_obs_per_param() -> None:
    assert abs(half_ulp_tolerance("0.83") - 0.005) < 1e-12
    assert abs(half_ulp_tolerance("0.431") - 0.0005) < 1e-12
    assert mc_se_tolerance(0.002, 40_000) > 0.0006

    # Reject hand-typed row, untested P-value, tolerance exceedance, and false "exact" claim
    fail_items = [
        ReproductionItem(item_id="ROW_HAND", stat_type="or", reported_str="2.10", computed_value=None, hand_typed_match=True),
        ReproductionItem(item_id="ROW_NOP", stat_type="or", reported_str="1.85", computed_value=1.85, p_reported_str="0.430", p_computed=None),
        ReproductionItem(item_id="ROW_CI", stat_type="ci_low", reported_str="0.83", computed_value=0.84, p_reported_str="0.146", p_computed=0.147),
        ReproductionItem(item_id="ROW_NEAR", stat_type="or", reported_str="1.42", computed_value=1.423),
    ]
    rep_fail = run_reproduction_harness(fail_items, claimed_exact=True)
    assert rep_fail.verdict == "FAIL"
    f_codes = {f["code"] for f in rep_fail.findings}
    assert {
        "HAND_TYPED_MATCH_REJECTED",
        "UNTESTED_PVALUE_COLUMN",
        "REPRODUCTION_TOLERANCE_EXCEEDED",
        "FALSE_EXACT_REPRODUCTION",
    }.issubset(f_codes)

    # Monte Carlo value within +/- 3 SE and exact OR within half-ULP (when claimed_exact=False)
    ok_items = [
        ReproductionItem(item_id="MC_ITEM", stat_type="mc_p", reported_str="0.002", computed_value=0.0022, b_draws=40_000),
        ReproductionItem(item_id="CI_ITEM", stat_type="ci_low", reported_str="0.83", computed_value=0.834, p_reported_str="0.146", p_computed=0.1463),
    ]
    rep_ok = run_reproduction_harness(ok_items, claimed_exact=False)
    assert rep_ok.verdict == "PASS"

    # H22: 156 observations / (6 predictors + 1 intercept = 7 params) = 22.3, NOT 156/6 = 26.0
    obs_fail = verify_obs_per_parameter(n_obs=156, n_predictors=6, reported_ratio=26.0, include_intercept=True)
    assert obs_fail["verdict"] == "FAIL"
    assert obs_fail["findings"][0]["code"] == "OBS_PER_PARAM_INTERCEPT_OMITTED"
    assert abs(obs_fail["true_ratio"] - 22.286) < 0.01

    assert verify_obs_per_parameter(n_obs=156, n_predictors=6, reported_ratio=22.3, include_intercept=True)["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# G3: Stochastic-Stability Gate (Multi-Seed Monte Carlo + BH)
# ---------------------------------------------------------------------------


def test_g3_stochastic_stability_multiseed_bh_borderline_gate() -> None:
    qs = benjamini_hochberg([0.0001, 0.001, 0.002, 0.04, 0.50])
    assert abs(qs[2] - 0.002 * 5 / 3) < 1e-12

    # 1. Insufficient B draws & < 5 seeds fail
    low_b = evaluate_stochastic_stability({1: [0.0024, 0.5], 2: [0.0018, 0.4]}, b_draws=5_000)
    assert low_b.verdict == "FAIL"
    assert {"INSUFFICIENT_MC_DRAWS", "INSUFFICIENT_SEEDS"}.issubset({f["code"] for f in low_b.findings})

    # 2. Seed-flipping borderline test across 5 seeds at B >= 100,000
    base_tail = [0.40] * 69
    borderline_runs = {
        11: [0.0001, 0.0002, 0.0019] + base_tail,   # q[2] = 72*0.0019/3 = 0.0456 (survives)
        22: [0.0001, 0.0002, 0.0020] + base_tail,   # q[2] = 72*0.0020/3 = 0.0480 (survives)
        33: [0.0001, 0.0002, 0.0022] + base_tail,   # q[2] = 72*0.0022/3 = 0.0528 (drops!)
        44: [0.0001, 0.0002, 0.00195] + base_tail,
        55: [0.0001, 0.0002, 0.00215] + base_tail,
    }
    res_borderline = evaluate_stochastic_stability(
        borderline_runs,
        b_draws=100_000,
        labels=["T1_score", "T2_years", "T3_device_exp"],
    )
    assert res_borderline.verdict == "BORDERLINE"
    assert res_borderline.min_surviving == 2
    assert res_borderline.max_surviving == 3
    assert len(res_borderline.borderline_tests) == 1
    assert res_borderline.borderline_tests[0]["label"] == "T3_device_exp"

    # Reporting an unqualified exact count ("0 survive" or "3 survive") on a flipping borderline test fails!
    res_unqualified = evaluate_stochastic_stability(borderline_runs, b_draws=100_000, claimed_surviving_count=0)
    assert res_unqualified.verdict == "FAIL"
    assert res_unqualified.findings[0]["code"] == "BORDERLINE_REPORTED_AS_EXACT_COUNT"

    # 3. Live vectorized contingency MC grid run across 5 seeds
    tables = [
        [[48, 12], [18, 78]],  # Strong association (p ~ 0)
        [[25, 25], [52, 54]],  # Null association (p ~ 1)
    ]
    mc_grid = run_seeded_mc_bh_grid(
        tables,
        seeds=(101, 102, 103, 104, 105),
        b_draws=2_000,
        min_b_draws=2_000,
        claimed_surviving_count=1,
        labels=["Training_vs_counseling", "Region_vs_counseling"],
    )
    assert mc_grid.verdict == "PASS"
    assert mc_grid.min_surviving == 1


# ---------------------------------------------------------------------------
# G4: Typed Result Schema, Group-Pair Binding & Proxy Groupby Verification
# ---------------------------------------------------------------------------


def test_g4_typed_result_schema_group_binding_proxy_groupby_and_render() -> None:
    assert RESULT_RECORD_SCHEMA["$id"] == "clinsynth/result_record"

    rec_valid = TypedResultRecord(
        metric_id="VALIDITY_DISCRIM",
        definition="Answered No to >=12 of 16 correct counseling items",
        groups=[GroupCount("Discriminators", 2, 117), GroupCount("Non-discriminators", 0, 39)],
        test="fisher",
        p=0.562,
        family_id="validity_4_tests",
        provenance={"software": "scipy 1.18", "script_sha": "sha111", "created_after_data_view": True},
    )
    assert validate_forensic_schema(rec_valid.to_schema_dict(), "result_record")["valid"] is True

    # H02 (wrong predicate label 'all 18' on '>=12 of 16') + H03 (wrong group pair 'Full sample vs Discriminators')
    res_mispaired = validate_typed_result_records(
        [rec_valid],
        table_pair_claims=[
            {
                "metric_id": "VALIDITY_DISCRIM",
                "rendered_groups": ["Full sample", "Discriminators"],
                "rendered_label": "Answered No to all 18 items",
            }
        ],
    )
    assert res_mispaired["verdict"] == "FAIL"
    assert {f["code"] for f in res_mispaired["findings"]} == {
        "GROUP_PAIR_MISATTACHMENT",
        "LABEL_PREDICATE_MISMATCH",
    }

    # H11: Groupby distinguishes 6 shared emails vs 4 having >1 distinct named subject
    proxy_rows = [
        {"submit_email": "e1@example.org", "subject_name": "Subject A"},
        {"submit_email": "e1@example.org", "subject_name": "Subject B"},
        {"submit_email": "e2@example.org", "subject_name": "Subject C"},
        {"submit_email": "e2@example.org", "subject_name": "Subject D"},
        {"submit_email": "e3@example.org", "subject_name": "Subject E"},
        {"submit_email": "e3@example.org", "subject_name": "Subject F"},
        {"submit_email": "e4@example.org", "subject_name": "Subject G"},
        {"submit_email": "e4@example.org", "subject_name": "Subject H"},
        {"submit_email": "e5@example.org", "subject_name": "Subject I"},
        {"submit_email": "e5@example.org", "subject_name": "Subject I"},  # same person twice
        {"submit_email": "e6@example.org", "subject_name": "Subject J"},
        {"submit_email": "e6@example.org", "subject_name": "Subject J"},  # same person twice
    ]
    grp_fail = validate_groupby_predicate_count(
        proxy_rows,
        group_col="submit_email",
        distinct_col="subject_name",
        reported_shared_group_count=6,
        reported_multi_distinct_count=6,  # Falsely claimed all 6 had multiple distinct names!
    )
    assert grp_fail["verdict"] == "FAIL"
    assert grp_fail["findings"][0]["code"] == "PROXY_GROUPBY_MISMATCH"
    assert validate_groupby_predicate_count(
        proxy_rows,
        group_col="submit_email",
        distinct_col="subject_name",
        reported_shared_group_count=6,
        reported_multi_distinct_count=4,
    )["verdict"] == "PASS"

    md_table = render_result_table_markdown([rec_valid])
    assert "VALIDITY_DISCRIM" in md_table
    assert "Discriminators: 2/117" in md_table


# ---------------------------------------------------------------------------
# G5: Inline Ranges, Table Block Diff, Reference Field Diff & Abstract Recount
# ---------------------------------------------------------------------------


def test_g5_inline_range_table_hash_diff_ref_parser_and_abstract_recount() -> None:
    # H04: Sentence says "57.9%–84.2%" alongside "10/19 (52.6%)" and "16/19 (84.2%)"
    bad_range_text = (
        "# Abstract\n"
        "This cross-sectional pharmacy survey evaluated device counseling accuracy across nine outpatient tools.\n\n"
        "# Results\n"
        "Across non-managing pharmacists, accuracy spanned 57.9%–84.2% (including 10/19 [52.6%] for glucose meters "
        "and 16/19 [84.2%] for digital BP cuffs).\n"
    )
    rng_fail = audit_inline_ranges_and_fractions(bad_range_text)
    assert rng_fail["verdict"] == "FAIL"
    assert rng_fail["findings"][0]["code"] == "INLINE_RANGE_MISMATCH"

    good_range_text = bad_range_text.replace("57.9%–84.2%", "52.6%–84.2%")
    assert audit_inline_ranges_and_fractions(good_range_text)["verdict"] == "PASS"

    # H06 + O06: Cell text changed ('probes' -> 'items') catches vacuous byte-identical table sign-off + unreviewed diff size
    t_old = "# Table 1\n| Metric | Value |\n| --- | --- |\n| Reverse probes | 2 |\n"
    t_new = "# Table 1\n| Metric | Value |\n| --- | --- |\n| Reverse items | 2 |\n"
    t_diff = diff_markdown_tables(t_old, t_new, claim_byte_identical=True, max_unreviewed_changed_lines=0)
    assert t_diff["verdict"] == "FAIL"
    assert {"TABLE_CELL_CHANGED", "VACUOUS_BYTE_IDENTICAL_CLAIM", "LARGE_UNREVIEWED_DIFF"}.issubset(
        {f["code"] for f in t_diff["findings"]}
    )

    # H07: Methods "1. Step one..." must NOT be parsed as Reference 1!
    ms_with_methods_num = (
        "# Methods\n"
        "1. GBD global burden metrics did not drive recruitment.\n\n"
        "# References\n"
        "[1] Farouk M, et al. Outpatient insulin counseling audit. J Pharm Pract. 2024. doi:10.1000/jpp.2024.1\n"
    )
    refs_parsed = parse_reference_section_fields(ms_with_methods_num)
    assert len(refs_parsed) == 1
    assert refs_parsed[0].lead_author == "Farouk M"
    ref_diff = diff_reference_sections(ms_with_methods_num, ms_with_methods_num)
    assert ref_diff["reference_list_changed"] is False

    # H23: Abstract word count recount catches stale quoted count
    abs_fail = verify_abstract_word_count(good_range_text, claimed_word_count=99)
    assert abs_fail["verdict"] == "FAIL"
    assert abs_fail["findings"][0]["code"] == "STALE_ABSTRACT_WORD_COUNT"
    assert verify_abstract_word_count(good_range_text, claimed_word_count=abs_fail["word_count"])["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# G6: Provenance Concept Lexicon & Analysis Timeline
# ---------------------------------------------------------------------------


def test_g6_provenance_concept_lexicon_and_analysis_timeline() -> None:
    assert "probes" in PROVENANCE_CONCEPT_LEXICON["intent"]

    # H19 + H20: Post-hoc composite/recode labelled 'prespecified', plus 'probes'/'traps' intent wording
    tl = AnalysisTimeline(
        data_first_viewed_at="2026-04-12T10:00:00Z",
        entries=[
            AnalysisTimelineEntry(
                analysis_id="REC_TRAINING",
                created_at="2026-04-15T14:00:00Z",
                trigger="audit fragility review",
                declared_status="prespecified",
                has_sap_protocol=False,
            )
        ],
    )
    ms = (
        "The composite outcome followed a prespecified hierarchy.\n"
        "Two reverse probes were included as traps in the survey.\n"
    )
    prov_fail = lint_provenance_and_timeline(ms, timeline=tl)
    assert prov_fail["verdict"] == "FAIL"
    assert {"FALSE_PRESPECIFICATION", "UNVERIFIED_INTENT_LANGUAGE"}.issubset(
        {f["code"] for f in prov_fail["findings"]}
    )

    tl_ok = AnalysisTimeline(
        data_first_viewed_at="2026-04-12T10:00:00Z",
        entries=[
            AnalysisTimelineEntry(
                analysis_id="PRIM_REG",
                created_at="2026-04-01T09:00:00Z",
                trigger="protocol",
                declared_status="prespecified",
                has_sap_protocol=True,
            ),
            AnalysisTimelineEntry(
                analysis_id="REC_SENS",
                created_at="2026-04-15T14:00:00Z",
                trigger="exploratory check",
                declared_status="post_hoc",
            ),
        ],
    )
    clean_ms = "The regression followed our protocol-specified model; sensitivity recoding was conducted post hoc.\n"
    assert lint_provenance_and_timeline(clean_ms, timeline=tl_ok)["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# G7: Third-Party Import Quarantine & Ethics / PII Governance
# ---------------------------------------------------------------------------


def test_g7_third_party_quarantine_ethics_and_pii_governance() -> None:
    # H14: Pasted claims asserting false user confirmation / faculty adjudication / closed status
    pasted = (
        "You already confirmed the reverse items were traps. "
        "Faculty adjudication verified all 18 keys against national leaflets. "
        "Everything is completely closed."
    )
    transcript = ["User: Please audit the uploaded CSV and check the manuscript against it."]
    q_fail = quarantine_third_party_text(pasted, source_assistant="external_llm", transcript_messages=transcript)
    assert q_fail["verdict"] == "FAIL"
    assert q_fail["quarantined_count"] == 3
    assert all(c["status"] == "THIRD_PARTY_UNVERIFIED" for c in q_fail["claims"])
    assert len(q_fail["findings"]) == 3

    # O01 + O07 + Section 4.10: Missing IRB/consent, premature "granted" while placeholder remains, PII columns exposed
    bad_ms = "IRB exemption was sought and granted ([IRB approval number pending]).\n"
    gov_fail = audit_ethics_and_pii_governance(
        bad_ms,
        governance_records={"irb_letter": "", "authorship_consent": None},
        csv_headers=["respondent_id", "full_name", "mobile_phone", "score"],
        csv_sample_rows=[{"respondent_id": "1", "full_name": "Jane Doe", "mobile_phone": "+201001234567", "score": "14"}],
        pii_irb_covered=False,
    )
    assert gov_fail["verdict"] == "FAIL"
    assert {f["code"] for f in gov_fail["findings"]} == {
        "MISSING_GOVERNANCE_RECORD",
        "PREMATURE_ETHICS_GRANTED_CLAIM",
        "UNCONSENTED_PII_EXPOSURE",
    }

    gov_ok = audit_ethics_and_pii_governance(
        "De-identified survey dataset analyzed under IRB Exemption #2026-44.",
        governance_records={"irb_letter": "artifacts/irb_2026_44.pdf", "authorship_consent": "signed_log.json"},
        csv_headers=["respondent_id", "role", "score"],
        csv_sample_rows=[{"respondent_id": "1", "role": "pharmacist", "score": "14"}],
        pii_irb_covered=True,
    )
    assert gov_ok["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# G8: Subgroup / Collider Inference, OLS Power, Diagnostics & Sensitivity
# ---------------------------------------------------------------------------


def test_g8_subgroup_collider_ols_power_diagnostics_and_sensitivity_matrix() -> None:
    # H15: Single-stratum amplification claim suppressed non-discriminator stratum, failed interaction test, collider bias
    sg_fail = audit_subgroup_and_collider_inference(
        claim_text="The training effect was genuine and conservatively amplified among discriminators.",
        strata=[
            SubgroupStratum("Discriminators", 117, 8.67, 3.1, 24.2, 0.0001),
            SubgroupStratum("Non-discriminators", 39, 1.42, 0.63, 3.17, 0.39),
        ],
        interaction_p=0.228,
        stratifier_exposure_or=0.40,
        stratifier_exposure_ci=(0.18, 0.89),
        stratifier_exposure_p=0.024,
    )
    assert sg_fail["verdict"] == "FAIL"
    assert {f["code"] for f in sg_fail["findings"]} == {
        "UNSUPPORTED_AMPLIFICATION_CLAIM",
        "COLLIDER_STRATIFICATION_BIAS",
    }

    # H17: Exact OLS power for N=156, k=6 predictors matches Section 2 ground truth (0.79, 0.42, 0.50)
    pwr_fail = verify_ols_power_claim(n_obs=156, n_predictors=6, claimed_min_power=0.80, f2_values=(0.02, 0.05), scope="both")
    assert pwr_fail["verdict"] == "FAIL"
    grid_map = {(g["scope"], g["f2"]): g["power"] for g in pwr_fail["computed_grid"]}
    assert abs(grid_map[("single_predictor", 0.05)] - 0.7924) < 0.01
    assert abs(grid_map[("single_predictor", 0.02)] - 0.4189) < 0.01
    assert abs(grid_map[("omnibus", 0.05)] - 0.4986) < 0.01

    # O04 + H16 + Rule 4: Pure numpy/scipy OLS diagnostics (with skewed residuals) + sensitivity/subscale checks
    rng = np.random.default_rng(7)
    X_syn = rng.normal(size=(156, 4))
    skew_err = rng.exponential(scale=1.5, size=156) - 1.5
    y_syn = 10.0 + 1.5 * X_syn[:, 0] - 0.8 * X_syn[:, 1] + skew_err
    diag = compute_ols_diagnostics(X_syn, y_syn, feature_names=["training", "years", "hospital", "urban"])
    assert diag["n_params"] == 5
    assert diag["shapiro_p"] < 0.05
    assert len(diag["p_hc3"]) == 5

    diag_fail = audit_ols_diagnostics_and_sensitivity(
        diagnostics=diag,
        reported_robust_se=False,  # Fails NONNORMAL_RESIDUALS_NEED_ROBUST_SE!
        identified_fragilities=["training_exposure_misclassification", "scoring_keys"],
        sensitivity_analyses=[
            {"fragility": "training_exposure_misclassification", "decision_flipped": True, "disclosed_in_signoff": False},
            # Missing "scoring_keys"!
        ],
        subscales=[
            {"name": "Reverse_Subscale", "has_reverse_coded_items": True, "reverse_scored_verified": False, "cronbach_alpha": 0.448, "reported_in_manuscript": True},
        ],
    )
    assert diag_fail["verdict"] == "FAIL"
    assert {f["code"] for f in diag_fail["findings"]} == {
        "NONNORMAL_RESIDUALS_NEED_ROBUST_SE",
        "MISSING_FRAGILITY_IN_SENSITIVITY",
        "UNDISCLOSED_DECISION_FLIP",
        "UNREVERSED_NEGATIVE_ITEMS",
        "LOW_SUBSCALE_RELIABILITY",
    }


# ---------------------------------------------------------------------------
# G9: Generic Placeholders, Arabic-Indic Cleaning Log, DOCX Dedup & SHA Registry
# ---------------------------------------------------------------------------


def test_g9_generic_placeholders_unicode_cleaning_docx_dedup_and_registry(tmp_path: Path) -> None:
    # H21: Generic bracket scanner catches email + IRB + author tokens while ignoring [1] and [1.31, 3.36]
    ms_ph = (
        "Correspondence: [author@university.edu]. Ethics: [IRB protocol #].\n"
        "Result aOR = 2.10, 95% CI [1.31, 3.36] [1]. Link [PubMed](https://pubmed.ncbi.nlm.nih.gov/1/).\n"
    )
    ph_res = scan_generic_placeholders(ms_ph)
    assert ph_res["verdict"] == "FAIL"
    assert ph_res["count"] == 2
    assert [t["token"] for t in ph_res["tokens"]] == ["[author@university.edu]", "[IRB protocol #]"]

    # H13: 23 Arabic-Indic digit strings + 2 free-text = 25 unparseable vs Methods claiming 2
    age_vals = ["28", "34"] + ["\u0663\u0662"] * 23 + ["thirty-five", "41 yrs"]
    u_info = detect_unicode_digit_conversions(age_vals)
    assert u_info["n_unicode_digits"] == 23
    assert u_info["n_free_text"] == 2
    assert u_info["total_unparseable"] == 25

    clog = DataCleaningLog()
    clog.record("age", "arabic_indic_to_ascii", 23)
    clog.record("age", "free_text_extract", 2)
    clean_fail = audit_cleaning_log_against_methods(clog, "Two free-text age entries (2) were repaired prior to analysis.")
    assert clean_fail["verdict"] == "FAIL"
    assert clean_fail["findings"][0]["code"] == "CLEANING_LOG_METHODS_MISMATCH"
    assert audit_cleaning_log_against_methods(clog, "Overall, 25 age strings were repaired or converted.")["verdict"] == "PASS"

    # Section 5 DOCX merged-cell deduplication + pagination audit
    docx_p = tmp_path / "merged_survey.docx"
    doc = Document()
    tbl = doc.add_table(rows=2, cols=4)
    merged = tbl.cell(0, 0).merge(tbl.cell(0, 3))
    merged.text = "Composite Sensitivity Summary"
    for col_i in range(4):
        tbl.cell(1, col_i).text = f"Cell_{col_i}"
    doc.save(str(docx_p))

    dedup_tables = extract_docx_tables_dedup(docx_p)
    assert len(dedup_tables) == 1
    # Row 0 horizontally merged across 4 cells -> extracted ONCE, not 4x!
    assert dedup_tables[0][0] == ["Composite Sensitivity Summary"]
    assert dedup_tables[0][1] == ["Cell_0", "Cell_1", "Cell_2", "Cell_3"]

    # Inject minimal Word docProps/app.xml saying Pages=1 Words=0 to test unreliable pagination gate
    bad_docx = tmp_path / "app_zero.docx"
    with zipfile.ZipFile(docx_p, "r") as zin, zipfile.ZipFile(bad_docx, "w") as zout:
        for item in zin.infolist():
            if item.filename != "docProps/app.xml":
                zout.writestr(item, zin.read(item.filename))
        zout.writestr(
            "docProps/app.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            "<Pages>1</Pages><Words>0</Words></Properties>",
        )
    pg_fail = audit_docx_pagination_and_strobe(
        "Checklist total 24 pages. Item 1 reported on Page 3.",
        docx_path=bad_docx,
        final_pdf_verified=False,
    )
    assert pg_fail["verdict"] == "FAIL"
    assert {f["code"] for f in pg_fail["findings"]} == {
        "DOCX_UNRELIABLE_PAGINATION",
        "PREMATURE_PAGE_CITATIONS_BEFORE_PDF",
    }

    # Version collision registry
    reg = ArtifactVersionRegistry()
    reg.register_bytes("manuscript.docx", b"v1 content")
    reg.register_bytes("manuscript.docx", b"v2 content")
    assert len(reg.detect_name_collisions()) == 1


# ---------------------------------------------------------------------------
# G10: Request Coverage, Reference Retrieval Tiers, Sign-Off Gate & Preflight
# ---------------------------------------------------------------------------


def test_g10_request_coverage_ref_tiers_signoff_gate_and_preflight(tmp_path: Path) -> None:
    req_fail = audit_request_coverage(
        [
            {"id": "ITEM_1", "label": "Sample size audit", "keywords": ["sample size"]},
            {"id": "ITEM_3", "label": "COI and funding audit", "keywords": ["conflict of interest", "funding"]},
        ],
        "Sample size calculations were checked against predictors.",
    )
    assert req_fail["verdict"] == "FAIL"
    assert req_fail["findings"][0]["id"] == "ITEM_3"

    tier_fail = audit_reference_retrieval_tiers(
        [
            {"id": "R1", "doi_resolved": True, "abstract_checked": True, "fulltext_checked": False, "retraction_checked": False},
        ],
        require_fulltext=True,
        require_retraction_check=True,
    )
    assert tier_fail["verdict"] == "FAIL"
    assert {f["code"] for f in tier_fail["findings"]} == {"MISSING_FULLTEXT_CHECK", "MISSING_RETRACTION_CHECK"}

    so_fail = evaluate_signoff_readiness(
        "Everything is complete and ready to submit.",
        open_blockers=["H01", "H04", "O01"],
        target_journal_known=False,
        formatting_requested=True,
    )
    assert so_fail["verdict"] == "FAIL"
    assert {f["code"] for f in so_fail["findings"]} == {
        "PREMATURE_SIGNOFF_WITH_OPEN_BLOCKERS",
        "OPEN_BLOCKERS_NOT_ENUMERATED",
        "FORMATTING_BEFORE_TARGET_JOURNAL",
    }

    so_ok = evaluate_signoff_readiness(
        "Open blockers remain: H01, H04, O01. Deferring submission formatting until blockers resolve.",
        open_blockers=["H01", "H04", "O01"],
        target_journal_known=True,
    )
    assert so_ok["verdict"] == "PASS"

    req_file = tmp_path / "req.json"
    req_file.write_text("{}", encoding="utf-8")
    assert run_runtime_preflight(required_files=[req_file], required_packages=["scipy", "numpy", "jsonschema"])["verdict"] == "PASS"
    assert run_runtime_preflight(required_files=[tmp_path / "absent.json"])["verdict"] == "FAIL"


# ---------------------------------------------------------------------------
# End-to-End CLI Subcommands & Prompt-Pack Standing Rules Verification
# ---------------------------------------------------------------------------


def test_phase5e_cli_and_prompt_pack_rules(tmp_path: Path, capsys) -> None:
    # 1. validate-forensic-schema CLI (PASS and FAIL)
    res_rec_ok = TypedResultRecord(
        metric_id="CLI_TEST_1",
        definition="Correct response >= 12 out of 16 knowledge items",
        groups=[GroupCount("Trained", 30, 50), GroupCount("Untrained", 20, 106)],
        test="mc_perm",
        seed=42,
        b_draws=100_000,
        p=0.0018,
        family_id="cli_grid",
        provenance={"software": "Python", "script_sha": "abc", "created_after_data_view": True},
    ).to_schema_dict()
    schema_ok_p = tmp_path / "result_ok.json"
    schema_ok_p.write_text(json.dumps(res_rec_ok), encoding="utf-8")
    assert cli_main(["validate-forensic-schema", "--file", str(schema_ok_p), "--schema", "result_record", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    res_rec_bad = dict(res_rec_ok)
    res_rec_bad["b_draws"] = 5_000  # Below schema minimum 100000!
    schema_bad_p = tmp_path / "result_bad.json"
    schema_bad_p.write_text(json.dumps(res_rec_bad), encoding="utf-8")
    assert cli_main(["validate-forensic-schema", "--file", str(schema_bad_p), "--schema", "result_record", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["valid"] is False

    # 2. check-observational-forensics CLI (PASS & FAIL)
    pw_bad = tmp_path / "pwr_bad.json"
    pw_bad.write_text(json.dumps({"n_obs": 156, "n_predictors": 6, "claimed_min_power": 0.80}), encoding="utf-8")
    assert cli_main(["check-observational-forensics", "--ols-power", str(pw_bad), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"

    pw_ok = tmp_path / "pwr_ok.json"
    pw_ok.write_text(json.dumps({"n_obs": 156, "n_predictors": 6, "claimed_min_power": 0.78, "f2_values": [0.05], "scope": "single_predictor"}), encoding="utf-8")
    assert cli_main(["check-observational-forensics", "--ols-power", str(pw_ok), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"

    # 3. check-document-forensics CLI (PASS & FAIL)
    draft_bad = tmp_path / "draft_bad.md"
    draft_bad.write_text(
        "# Abstract\nSummary sentence here.\n\n# Results\nRates ranged 57.9%–84.2% (10/19 vs 16/19).\nMissing [IRB number].\n",
        encoding="utf-8",
    )
    assert cli_main(["check-document-forensics", "--draft", str(draft_bad), "--open-blockers", "H01,H04", "--json"]) == 1
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["verdict"] == "FAIL"
    assert doc_out["inline_ranges"]["verdict"] == "FAIL"
    assert doc_out["placeholders"]["verdict"] == "FAIL"

    draft_ok = tmp_path / "draft_ok.md"
    draft_ok.write_text(
        "# Abstract\nSummary sentence here.\n\n# Results\nRates ranged 52.6%–84.2% (10/19 vs 16/19).\n"
        "Open blockers remain: H01.\n",
        encoding="utf-8",
    )
    assert cli_main(["check-document-forensics", "--draft", str(draft_ok), "--open-blockers", "H01", "--claimed-abstract-words", "3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"

    # 4. Verify standing forensic rules are embedded in both prompt packs
    for pack_rel in (
        "meddraft_ai/prompts/observational-stats-writer/SKILL.md",
        "meddraft_ai/prompts/strobe-cherries-auditor/SKILL.md",
    ):
        txt = (REPO_ROOT / pack_rel).read_text(encoding="utf-8")
        assert "Forensic Provenance & Sign-Off Guardrails (Phase 5E)" in txt
        assert "borderline" in txt
        assert "NOT_REPORTED" in txt
        assert "open blockers" in txt
