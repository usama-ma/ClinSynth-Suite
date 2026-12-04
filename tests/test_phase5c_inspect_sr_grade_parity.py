"""Phase 5C Parity Tests: Official INSPECT-SR v1.1.2 & GRADE Book 2026 / Cochrane Ch. 11/14/15."""

from __future__ import annotations

import json
import math
from pathlib import Path

import openpyxl
import pytest
from docx import Document
from docx.oxml.ns import qn

from meddraft_ai.appraisal.common import (
    CONFLICT_HIGHLIGHT_HEX,
    adjudicate_appraisal_conflicts,
    compare_appraisal_reviewers,
    compute_weighted_cohens_kappa,
)
from meddraft_ai.appraisal.inspect_sr import (
    INSPECT_SR_CHECKS_21,
    INSPECT_SR_DOMAINS,
    InspectSRCheckRecord,
    InspectSRCorrespondenceRecord,
    InspectSRRecheckLog,
    InspectSRStudyResult,
    build_inspect_sr_assessment,
    check_inspect_sr_prefinalization_gate,
    export_inspect_sr_outputs,
    partition_inspect_sr_studies,
)
from meddraft_ai.appraisal.inspect_sr_forensics import (
    build_post_publication_queries,
    check_allocation_plausibility,
    check_baseline_plausibility,
    check_categorical_pvalue_consistency,
    check_continuous_pvalue_consistency,
    check_continuous_table_exact_repro_warning,
    check_grim,
    check_grim_percentage,
    check_grimmer,
    check_logical_counts,
    check_scale_bounds,
    check_subgroup_consistency,
    scan_cross_study_duplication_and_outliers,
    scan_tortured_phrases,
)
from meddraft_ai.appraisal.plots import export_appraisal_figures
from meddraft_ai.appraisal.rob2 import ROB2_DOMAINS, RoB2DomainRating, RoB2Result, export_rob2_outputs, score_rob2_overall
from meddraft_ai.appraisal.robins_i import RobinsIDomainRating, RobinsIResult
from meddraft_ai.cli import main as cli_main
from meddraft_ai.export.appraisal_exporters import (
    export_appraisal_docx,
    export_appraisal_workbook,
    export_inspect_sr_docx,
    export_inspect_sr_workbook,
)
from meddraft_ai.export.grade_exporters import (
    export_grade_docx,
    export_grade_isof_html,
    export_grade_workbook,
)
from meddraft_ai.screening.audit_sync import sync_appraisal_xlsx
from meddraft_ai.synthesis.grade_engine import (
    EtDRecord,
    GoodPracticeStatement,
    GRADEDomainJudgment,
    GRADEOutcomeInput,
    GRADEPicoHeader,
    IndirectnessMatrix,
    SubgroupCredibilityAssessment,
    adjudicate_grade_consensus,
    build_grade_sof_table,
    check_prefinalization_pipeline_gate,
    compare_grade_reviewers,
    compile_sof_footnotes,
    compute_grade_profile,
    export_grade_outputs,
    lint_grade_footnotes,
    load_locked_rob_weighted_records,
    validate_good_practice_statement,
)
from meddraft_ai.synthesis.grade_plots import export_grade_figures
from meddraft_ai.synthesis.grade_stats import (
    MANDATORY_ACR_FOOTNOTE,
    compute_continuous_smd_backtransform,
    compute_decision_thresholds_from_utility,
    compute_dichotomous_absolute_effect,
    compute_ois_continuous,
    compute_ois_dichotomous,
    compute_stratified_dichotomous_effects,
    compute_time_to_event_absolute_effect,
    convert_or_to_rr,
    validate_no_deprecated_contextualization_labels,
)


def _full_domain_judgements(default: str = "No concerns") -> dict[str, str]:
    return {d: default for d in INSPECT_SR_DOMAINS}


# ---------------------------------------------------------------------------
# 1. INSPECT-SR v1.1.2 Deterministic Forensics Parity
# ---------------------------------------------------------------------------


def test_inspect_sr_check_4_2_allocation_plausibility() -> None:
    res_flag = check_allocation_plausibility(
        [52, 47],
        allocation_method="blocked_fixed",
        block_size=4,
        single_center=True,
        stratified=False,
    )
    assert res_flag["flagged"] is True
    assert res_flag["imbalance"] == 5
    assert res_flag["max_allowed_imbalance"] == 2.0

    res_ok = check_allocation_plausibility(
        [50, 50],
        allocation_method="blocked_fixed",
        block_size=4,
        single_center=True,
        stratified=False,
    )
    assert res_ok["flagged"] is False

    res_simple = check_allocation_plausibility([52, 47], allocation_method="simple")
    assert res_simple["flagged"] is False
    assert res_simple["binomial_p"] is not None


def test_inspect_sr_check_4_3_baseline_and_guardrails() -> None:
    rows = [
        {"name": "Age", "arms": [{"n": 50, "mean": 42.2, "sd": 6.4}, {"n": 50, "mean": 42.2, "sd": 6.4}]},
        {"name": "BMI", "arms": [{"n": 50, "mean": 26.8, "sd": 3.2}, {"n": 50, "mean": 26.8, "sd": 3.2}]},
        {"name": "SBP", "arms": [{"n": 50, "mean": 124.0, "sd": 0.12}, {"n": 50, "mean": 122.4, "sd": 10.6}]},
    ]
    res = check_baseline_plausibility(rows, run_benford=True, run_baseline_balance_p=True)
    assert res["flagged"] is True
    assert res["identical_arm_count"] == 2
    assert res["excess_even_or_odd_digits"] is True
    assert len(res["se_vs_sd_extraction_checks"]) == 1
    assert len(res["disallowed_method_warnings"]) == 2
    assert any("Benford" in msg for msg in res["disallowed_method_warnings"])
    assert any("p-value balance" in msg for msg in res["disallowed_method_warnings"])


def test_inspect_sr_check_4_8_apgar_grim_and_grimmer() -> None:
    assert check_grim(15, "8.96")["consistent"] is False
    assert check_grim(15, "9.96")["consistent"] is False
    res_ok = check_grim(15, "9.93")
    assert res_ok["consistent"] is True
    assert 149 in res_ok["candidate_sums"]

    res_grimmer_fail = check_grimmer(15, "9.93", "0.18", scale_min=0, scale_max=10)
    assert res_grimmer_fail["grim_consistent"] is True
    assert res_grimmer_fail["grimmer_consistent"] is False
    assert res_grimmer_fail["consistent"] is False

    # Valid integer dataset: fourteen 10s and one 9 -> mean 9.933..., sample SD = sqrt((14*(1/15)^2 + (14/15)^2)/14) = 0.2582
    res_grimmer_pass = check_grimmer(15, "9.93", "0.26", scale_min=0, scale_max=10)
    assert res_grimmer_pass["consistent"] is True

    assert check_grim_percentage(20, "52.3")["consistent"] is False
    assert check_grim_percentage(20, "55.0")["consistent"] is True


def test_inspect_sr_check_4_9_bolland_ttest_and_categorical() -> None:
    bolland = check_continuous_pvalue_consistency(30, 20, 4, 30, 21, 2, 0.02)
    assert bolland["consistent"] is True
    assert bolland["error_flagged"] is False
    assert bolland["p_min"] <= 0.02 <= bolland["p_max"]
    assert bolland["naive_student_p"] > 0.20

    # Exact reproduction warning across >=3 continuous rows
    exact_specs = [
        (30, "20.0", "4.0", 30, "21.0", "2.0"),
        (40, "50.0", "8.0", 40, "52.0", "7.0"),
        (25, "10.0", "2.0", 25, "11.0", "3.0"),
    ]
    exact_rows = []
    for n1, m1, s1, n2, m2, s2 in exact_specs:
        probe = check_continuous_pvalue_consistency(n1, m1, s1, n2, m2, s2, "0.5000")
        exact_rows.append(
            check_continuous_pvalue_consistency(
                n1, m1, s1, n2, m2, s2, f"{probe['naive_student_p']:.4f}"
            )
        )
    tbl_warn = check_continuous_table_exact_repro_warning(exact_rows)
    assert tbl_warn["all_exact_reproduction_warning"] is True

    base_cat = check_categorical_pvalue_consistency([[12, 8], [8, 12]])
    pearson_p = round(base_cat["computed_p_values"]["pearson_chi2"], 4)
    matched_cat = check_categorical_pvalue_consistency([[12, 8], [8, 12]], reported_p=pearson_p)
    assert matched_cat["consistent"] is True
    assert "pearson_chi2" in matched_cat["matched_tests"]

    split_err = check_categorical_pvalue_consistency(
        [[12, 8], [8, 12]],
        per_row_reported_ps=[0.21, 0.34],
        binary_mutually_exclusive=True,
    )
    assert split_err["split_binary_pvalue_error"] is True
    assert split_err["consistent"] is False


def test_inspect_sr_check_4_10_and_1_x_3_1_4_7() -> None:
    sg_bad = check_subgroup_consistency(
        overall_n=41,
        overall_mean="7.3",
        subgroups=[{"n": 30, "mean": "6.2"}, {"n": 11, "mean": "7.4"}],
    )
    assert sg_bad["mean_consistent"] is False
    assert sg_bad["consistent"] is False
    assert sg_bad["contradiction_flagged"] is True

    sg_good = check_subgroup_consistency(
        overall_n=41,
        overall_mean="6.5",
        subgroups=[{"n": 30, "mean": "6.2"}, {"n": 11, "mean": "7.4"}],
    )
    assert sg_good["mean_consistent"] is True

    scale_bad = check_scale_bounds("4.8", 1.0, 5.0, sd="1.5", n=50)
    assert scale_bad["mean_in_bounds"] is True
    assert scale_bad["sd_in_bounds"] is False
    assert scale_bad["contradiction_flagged"] is True

    counts_bad = check_logical_counts(
        hierarchy_constraints=[
            {
                "subset_label": "birth_events",
                "superset_label": "pregnancies",
                "subset_count": 45,
                "superset_count": 40,
            }
        ]
    )
    assert counts_bad["consistent"] is False
    assert counts_bad["contradiction_flagged"] is True

    queries = build_post_publication_queries(
        doi="10.1000/test.1",
        title="Sample Trial Title",
        first_author="John Smith",
    )
    assert "retractiondatabase.org" in queries["database_policy"]
    assert "retractionwatch.com" in queries["database_policy"]
    q_strings = [q["query"] for q in queries["queries"]]
    assert "John Smith" in q_strings
    assert "Smith John" in q_strings

    tp = scan_tortured_phrases("We applied counterfeit consciousness and irregular timberland classification.")
    assert tp["flagged"] is True
    assert tp["match_count"] == 2

    dup = scan_cross_study_duplication_and_outliers(
        [
            {
                "study_id": "S1",
                "author_team": "TeamA",
                "effects": {"pain": -1.25, "function": 0.85},
                "effect": 5.2,
                "ci_lower": 4.5,
                "ci_upper": 5.9,
            },
            {
                "study_id": "S2",
                "author_team": "TeamA",
                "effects": {"pain": -1.25, "function": 0.85},
                "effect": 5.4,
                "ci_lower": 4.8,
                "ci_upper": 6.0,
            },
            {
                "study_id": "S3",
                "author_team": "OtherTeam",
                "effects": {"pain": -0.20, "function": 0.15},
                "effect": 0.4,
                "ci_lower": 0.2,
                "ci_upper": 0.6,
            },
        ]
    )
    assert dup["flagged"] is True
    assert len(dup["duplicated_effect_pairs"]) == 1
    assert len(dup["outlier_teams"]) == 1
    assert dup["outlier_teams"][0]["divergence_ratio"] > 6.0


# ---------------------------------------------------------------------------
# 2. INSPECT-SR v1.1.2 Workflow, RAISE Guardrails, Escalation & Gate
# ---------------------------------------------------------------------------


def test_inspect_sr_v112_workflow_and_prefinalization_gate() -> None:
    assert len(INSPECT_SR_CHECKS_21) == 21
    assert len(INSPECT_SR_DOMAINS) == 4

    with pytest.raises(ValueError, match="non-algorithmic|reviewer confirmation"):
        build_inspect_sr_assessment(
            "Trial_NoConfirm",
            domain_judgements=_full_domain_judgements(),  # type: ignore[arg-type]
            overall_judgement="No concerns",
            reviewer_confirmed=False,
        )

    with pytest.raises(ValueError, match="RAISE compliance"):
        build_inspect_sr_assessment(
            "Trial_Accusatory",
            domain_judgements=_full_domain_judgements(),  # type: ignore[arg-type]
            overall_judgement="No concerns",
            overall_justification="Data were fabricated by intent.",
        )

    # Early termination on Check 1.1=Yes (unreplaced retraction)
    early_res = build_inspect_sr_assessment(
        "Trial_Retracted",
        check_responses=[
            InspectSRCheckRecord(
                check_id="1.1",
                response="Yes",
                reviewer_comments="Retracted notice verified on journal page.",
                retracted_and_replaced=False,
            )
        ],
        domain_judgements={"D1_post_publication": "Serious concerns"},
        early_terminate_on_check="1.1",
        early_termination_reason="Retracted without replacement version.",
    )
    assert early_res.early_terminated is True
    assert early_res.overall_judgement == "Serious concerns"
    assert early_res.status == "QUARANTINE"
    assert early_res.domains["D2_conduct_governance"].judgement == "Not assessed (early termination)"
    assert early_res.domains["D4_results"].checks[0].response == "Not assessed (early termination)"

    # Retracted AND replaced forbids early termination on check 1.1
    with pytest.raises(ValueError, match="replacement"):
        build_inspect_sr_assessment(
            "Trial_Replaced",
            check_responses=[
                InspectSRCheckRecord(
                    check_id="1.1",
                    response="Yes",
                    retracted_and_replaced=True,
                )
            ],
            domain_judgements={"D1_post_publication": "Serious concerns"},
            early_terminate_on_check="1.1",
        )

    # Severity floor and v1.1 cumulative escalation
    with pytest.raises(ValueError, match="less severe"):
        build_inspect_sr_assessment(
            "Trial_FloorViolation",
            domain_judgements={
                "D1_post_publication": "Serious concerns",
                "D2_conduct_governance": "No concerns",
                "D3_text_figures": "No concerns",
                "D4_results": "No concerns",
            },
            overall_judgement="Some concerns",
        )

    with pytest.raises(ValueError, match="alternative_explanations_ruled_out"):
        build_inspect_sr_assessment(
            "Trial_CumFail",
            domain_judgements={
                "D1_post_publication": "No concerns",
                "D2_conduct_governance": "Some concerns",
                "D3_text_figures": "No concerns",
                "D4_results": "Some concerns",
            },
            overall_judgement="Serious concerns",
            overall_justification="Multiple converging statistical and governance concerns.",
            alternative_explanations_ruled_out=False,
        )

    cum_ok = build_inspect_sr_assessment(
        "Trial_CumOK",
        domain_judgements={
            "D1_post_publication": "No concerns",
            "D2_conduct_governance": "Some concerns",
            "D3_text_figures": "No concerns",
            "D4_results": "Some concerns",
        },
        overall_judgement="Serious concerns",
        overall_justification="Multiple converging statistical and governance concerns after ruling out word limits.",
        alternative_explanations_ruled_out=True,
        human_verified=True,
    )
    assert cum_ok.overall_judgement == "Serious concerns"

    clean_trial = build_inspect_sr_assessment(
        "Trial_Clean",
        domain_judgements=_full_domain_judgements("No concerns"),  # type: ignore[arg-type]
        overall_judgement="No concerns",
        human_verified=True,
    )
    some_trial = build_inspect_sr_assessment(
        "Trial_Some",
        domain_judgements={
            "D1_post_publication": "No concerns",
            "D2_conduct_governance": "Some concerns",
            "D3_text_figures": "No concerns",
            "D4_results": "No concerns",
        },
        overall_judgement="Some concerns",
        human_verified=True,
    )

    part_strict = partition_inspect_sr_studies([clean_trial, some_trial, cum_ok], mode="strict_primary")
    assert part_strict.primary_analysis_ids == ["Trial_Clean"]
    assert part_strict.sensitivity_analysis_ids == ["Trial_Clean", "Trial_Some"]
    assert part_strict.excluded_serious_ids == ["Trial_CumOK"]

    part_incl = partition_inspect_sr_studies([clean_trial, some_trial, cum_ok], mode="inclusive_primary")
    assert part_incl.primary_analysis_ids == ["Trial_Clean", "Trial_Some"]
    assert part_incl.sensitivity_analysis_ids == ["Trial_Clean"]

    # Prefinalization gate checks 1.1 / 1.2 / 4.7 re-checks
    gate_blocked = check_inspect_sr_prefinalization_gate([clean_trial], meta_analysis_completed=True)
    assert gate_blocked["passed"] is False
    assert len(gate_blocked["blocking_issues"]) == 3

    clean_rechecked = clean_trial.model_copy(
        update={
            "recheck_log": InspectSRRecheckLog(
                initial_check_date="2026-10-01",
                presubmission_recheck_1_1_date="2026-11-30",
                presubmission_recheck_1_2_date="2026-11-30",
                post_meta_analysis_recheck_4_7_date="2026-11-30",
            )
        }
    )
    gate_pass = check_inspect_sr_prefinalization_gate([clean_rechecked], meta_analysis_completed=True)
    assert gate_pass["passed"] is True


# ---------------------------------------------------------------------------
# 3. GRADE Book 2026, Guidance 42 & Cochrane Ch. 11/14/15 Statistical Parity
# ---------------------------------------------------------------------------


def test_grade_cochrane_ch14_15_conversions_and_guidance_42() -> None:
    # Compression stockings DVT: RR=0.10 (0.04, 0.26), ACR=0.01 -> CIR 1 per 1000 (0 to 3)
    dvt = compute_dichotomous_absolute_effect(
        effect_measure="RR",
        estimate=0.10,
        ci_lower=0.04,
        ci_upper=0.26,
        acr=0.01,
    )
    assert dvt.cir == pytest.approx(0.001)
    assert "1 per 1000 (0 to 3)" in dvt.corresponding_risk_display

    # Probiotics <5y: RR=0.41, ACR=0.223, percent -> 9.1% CIR, 13.2% fewer
    prob_rr = compute_dichotomous_absolute_effect(
        effect_measure="RR",
        estimate=0.41,
        acr=0.223,
        display_unit="percent",
    )
    assert prob_rr.cir == pytest.approx(0.09143)
    assert prob_rr.assumed_risk_display == "22.3%"
    assert prob_rr.corresponding_risk_display == "9.1%"
    assert prob_rr.difference_display == "13.2% fewer"

    # Exact OR -> RR & CIR conversion
    rr_from_or = convert_or_to_rr(0.41, 0.223)
    prob_or = compute_dichotomous_absolute_effect(
        effect_measure="OR",
        estimate=0.41,
        acr=0.223,
    )
    assert prob_or.rr_equivalent == pytest.approx(rr_from_or)
    assert prob_or.cir == pytest.approx(0.223 * rr_from_or)

    # Up to 3 stratified comparator-risk rows cap
    strata = compute_stratified_dichotomous_effects(
        effect_measure="RR",
        estimate=0.5,
        ci_lower=0.3,
        ci_upper=0.8,
        strata=[{"label": "Low", "acr": 0.02}, {"label": "High", "acr": 0.20}],
    )
    assert len(strata) == 2
    with pytest.raises(ValueError, match="at most 3"):
        compute_stratified_dichotomous_effects(
            effect_measure="RR",
            estimate=0.5,
            strata=[{"acr": 0.05}, {"acr": 0.1}, {"acr": 0.2}, {"acr": 0.3}],
        )

    # Tierney HR 0.42 (0.25, 0.72)
    tte = compute_time_to_event_absolute_effect(
        hr=0.42,
        ci_lower=0.25,
        ci_upper=0.72,
        acr_efs=0.9,
        acr_event=0.1,
        median_control=80.0,
    )
    assert tte.efs_per_1000 == pytest.approx(round((0.9 ** 0.42) * 1000, 1))
    assert 956.0 <= tte.efs_per_1000 <= 957.0
    assert tte.event_risk_per_1000 == pytest.approx(round((1.0 - (0.9 ** 0.42)) * 1000, 1))
    assert 43.0 <= tte.event_risk_per_1000 <= 44.0
    assert tte.median_intervention == pytest.approx(80.0 / 0.42)

    # Zero-event row display
    zero_row = compute_dichotomous_absolute_effect(
        effect_measure="RR",
        estimate=None,
        acr=0.01,
        zero_event=True,
    )
    assert zero_row.assumed_risk_display == "See comment"
    assert zero_row.corresponding_risk_display == "See comment"
    assert zero_row.difference_display == "See comment"
    assert zero_row.certainty_display == "See comment"

    # GRADE Guidance 42 empirical utility thresholds
    t_high_u = compute_decision_thresholds_from_utility(0.7, timeframe="2 years")
    assert t_high_u.trivial_small_per_1000 == pytest.approx(30.3, abs=0.5)
    assert t_high_u.small_moderate_per_1000 == pytest.approx(77.8, abs=0.5)
    assert t_high_u.moderate_large_per_1000 == pytest.approx(148.3, abs=0.5)

    t_low_u = compute_decision_thresholds_from_utility(0.2, timeframe="2 years")
    assert t_low_u.trivial_small_per_1000 == pytest.approx(60.8, abs=0.5)
    assert t_low_u.small_moderate_per_1000 == pytest.approx(150.8, abs=0.5)
    assert t_low_u.moderate_large_per_1000 == pytest.approx(283.8, abs=0.5)

    t_rare = compute_decision_thresholds_from_utility(0.5, timeframe="1 year", baseline_risk=0.005)
    assert any("Rare-outcome" in w for w in t_rare.calibration_warnings)

    with pytest.raises(ValueError, match="Deprecated"):
        compute_decision_thresholds_from_utility(
            0.5,
            timeframe="1 year",
            rationale="Using a minimally contextualized approach.",
        )
    assert validate_no_deprecated_contextualization_labels("partially contextualized framing") == [
        "partially contextualized"
    ]

    # SMD back-transformation & OIS
    smd_bt = compute_continuous_smd_backtransform(smd=-0.50, ci_lower=-0.80, ci_upper=-0.20, sd_ref=10.0, mid=2.5)
    assert smd_bt.md == pytest.approx(-5.0)
    assert smd_bt.mid_units == pytest.approx(-2.0)

    ois_d = compute_ois_dichotomous(0.20, rrr=0.25)
    ois_c = compute_ois_continuous(10.0, 2.5)
    assert ois_d["ois_total_participants"] > 100
    assert ois_c["rule_of_thumb_400"] >= 400


def test_grade_engine_weighted_rob_nrsi_matrix_gps_and_sof(tmp_path: Path) -> None:
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weighted Phase 5B RoB 2 ingestion
    low_doms = {d: RoB2DomainRating(domain=d, rating="Low") for d in ROB2_DOMAINS}
    r2_low = RoB2Result(
        study_id="T_Low",
        outcome="Pain",
        domains=low_doms,
        overall_rating=score_rob2_overall({d: v.rating for d, v in low_doms.items()})[0],
        weight=75.0,
    )
    high_doms = {
        d: RoB2DomainRating(domain=d, rating=("High" if d == "D1_randomization" else "Low"))
        for d in ROB2_DOMAINS
    }
    r2_high = RoB2Result(
        study_id="T_High",
        outcome="Pain",
        domains=high_doms,
        overall_rating=score_rob2_overall({d: v.rating for d, v in high_doms.items()})[0],
        weight=25.0,
    )
    export_rob2_outputs(
        [r2_low, r2_high],
        meta_path=meta_dir / "rob2_results.json",
        csv_path=tmp_path / "audit_exports" / "rob2_review.csv",
    )
    recs, wsum = load_locked_rob_weighted_records(meta_dir, "Pain", ["T_Low", "T_High"])
    assert len(recs) == 2
    assert wsum["rob2"]["Overall"]["High"] == pytest.approx(25.0)

    prof_w = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Pain",
            study_design="rct",
            num_studies=2,
            total_participants=2500,
            study_ids=["T_Low", "T_High"],
            effect_measure="SMD",
            effect_estimate=-0.5,
            ci_lower=-0.7,
            ci_upper=-0.3,
            smd_reference_sd=10.0,
            minimal_important_difference=2.5,
            decision_thresholds=compute_decision_thresholds_from_utility(0.5, timeframe="12 weeks"),
            importance_score=8,
            outcome_category="desirable",
            random_effects_model=True,
            i2_percent=65.0,
            inconsistent_directions=True,
            deduplicate_double_counting=True,
        ),
        meta_dir=meta_dir,
    )
    # Only 25% weight High (but >=1 High studio -> -1, not -2) + large-sample >=2000 & no crossed thresholds -> 0 imprecision
    assert prof_w.downgrades["risk_of_bias"].adjustment == -1
    assert prof_w.downgrades["inconsistency"].adjustment == -1
    assert prof_w.downgrades["imprecision"].adjustment == 0
    assert prof_w.continuous_backtransform is not None
    assert prof_w.continuous_backtransform["md"] == pytest.approx(-5.0)

    # 2. ROBINS-I Critical (-3 Extremely serious) & both NRSI pathways
    ri_crit = RobinsIResult(
        study_id="NRSI_Crit",
        outcome="Stroke",
        overall_rating="Critical",
        weight=60.0,
        domains={"D1": RobinsIDomainRating(domain="D1", rating="Critical")},
    )
    (meta_dir / "robins_i_results.json").write_text(
        json.dumps({"results": [ri_crit.model_dump(mode="json")]}, indent=2),
        encoding="utf-8",
    )
    prof_nrsi_int = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Stroke",
            study_design="observational",
            nrsi_pathway="robins_i_integrated",
            num_studies=1,
            total_participants=300,
            study_ids=["NRSI_Crit"],
            effect_measure="RR",
            effect_estimate=0.60,
            ci_lower=0.40,
            ci_upper=0.90,
            assumed_control_risk=0.10,
            acr_source="Baseline stroke registry",
        ),
        meta_dir=meta_dir,
    )
    assert prof_nrsi_int.starting_certainty == "High"
    assert prof_nrsi_int.downgrades["risk_of_bias"].adjustment == -3
    assert prof_nrsi_int.downgrades["risk_of_bias"].rating == "Extremely serious"
    assert prof_nrsi_int.downgrades["inconsistency"].rating == "None"

    prof_nrsi_trad = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Stroke Traditional",
            study_design="observational",
            nrsi_pathway="traditional",
            num_studies=3,
            total_participants=4000,
            optimal_information_size=400,
            rob_ratings_override=["Low", "Low", "Low"],
            effect_measure="RR",
            effect_estimate=0.35,
            ci_lower=0.25,
            ci_upper=0.48,
            dose_response_gradient=True,
            deduplicate_double_counting=True,
        ),
    )
    assert prof_nrsi_trad.starting_certainty == "Low"
    assert any("double-upgrading" in w.lower() for w in prof_nrsi_trad.double_counting_warnings)
    assert prof_nrsi_trad.upgrades["dose_response"].adjustment == 0

    # 3. Indirectness Matrix (Table 14.2.b), Subgroup Credibility & Double-Counting
    prof_ind = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Surrogate Mortality",
            study_design="rct",
            num_studies=4,
            total_participants=800,
            rob_ratings_override=["Low", "Low", "Low", "Low"],
            indirectness_matrix=IndirectnessMatrix(
                population="Probably no",
                intervention="Yes",
                comparator="Yes",
                direct_comparison="No",
                outcome_surrogate_timeframe="No",
                baseline_risk_uncertainty="High",
                nma_transitivity_concerns=True,
                nma_incoherence_p=0.012,
            ),
            subgroup_credibility=SubgroupCredibilityAssessment(
                subgroup_variable="Age group",
                baseline_characteristic=True,
                within_study_comparison=True,
                chance_unlikely_p_interaction=True,
                a_priori_direction_confirmed=True,
                small_number_tested=True,
                consistent_across_studies_outcomes=False,
                external_biological_rationale=False,
            ),
            i2_percent=70.0,
            inconsistent_directions=True,
        )
    )
    assert prof_ind.downgrades["indirectness"].adjustment == -2
    assert prof_ind.downgrades["inconsistency"].adjustment == 0  # 5/7 High subgroup credibility explains het

    # 4. Good Practice Statements hard-blocks + Review vs Guideline + <=7 cap + 1-3 exclusion + Footnote linter
    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_good_practice_statement(
            GoodPracticeStatement(
                statement_text="Verify informed consent.",
                rationale_text="Ethical prerequisite.",
                assigned_grade_certainty="High",
            )
        )
    with pytest.raises(ValueError, match="mandatory GRADE Book 2026 criteria"):
        validate_good_practice_statement(
            GoodPracticeStatement(
                statement_text="Verify informed consent.",
                rationale_text="Ethical prerequisite.",
                necessity=False,
            )
        )

    gps_valid = GoodPracticeStatement(
        statement_text="Ensure prompt sepsis recognition before prescribing.",
        rationale_text="Overwhelming indirect ethical and clinical necessity.",
    )
    pico = GRADEPicoHeader(
        comparison_title="Drug A vs Placebo",
        population="Adults",
        setting="Outpatient",
        intervention="Drug A",
        comparator="Placebo",
    )

    with pytest.raises(ValueError, match="Systematic Review mode forbids"):
        build_grade_sof_table(
            pico,
            [GRADEOutcomeInput(outcome="M1", importance_score=8, rob_ratings_override=["Low"])],
            mode="systematic_review",
            etd=EtDRecord(benefits_summary="Large net benefit"),
        )

    # Limited importance (1-3) excluded automatically; >7 critical/important blocked
    eight_critical = [
        GRADEOutcomeInput(
            outcome=f"Crit_{i}",
            importance_score=8,
            rob_ratings_override=["Low"],
            assumed_control_risk=0.10,
            acr_source="Trial control arm",
            effect_measure="RR",
            effect_estimate=0.8,
            ci_lower=0.6,
            ci_upper=1.05,
        )
        for i in range(8)
    ]
    with pytest.raises(ValueError, match="at most 7"):
        build_grade_sof_table(pico, eight_critical)

    inputs_mixed = eight_critical[:3] + [
        GRADEOutcomeInput(outcome="Unimportant_Outcome", importance_score=2, rob_ratings_override=["Low"])
    ]
    sof_guideline = build_grade_sof_table(
        pico,
        inputs_mixed,
        mode="guideline",
        good_practice_statements=[gps_valid],
        etd=EtDRecord(benefits_summary="Modest gain", recommendation_strength="conditional"),
    )
    assert "Unimportant_Outcome" in sof_guideline.excluded_limited_importance_outcomes
    assert len(sof_guideline.outcomes) == 3
    assert sof_guideline.overall_certainty_across_outcomes in {"High", "Moderate", "Low", "Very Low"}
    compiled_fn = compile_sof_footnotes(list(sof_guideline.outcomes))
    assert len(compiled_fn) >= 1

    # Linter flags forbidden 'statistically non-significant' and 'small number of studies' phrasing
    bad_prof = sof_guideline.outcomes[0].model_copy(
        update={
            "downgrades": {
                **sof_guideline.outcomes[0].downgrades,
                "imprecision": GRADEDomainJudgment(
                    domain="imprecision",
                    adjustment=-1,
                    rating="Serious",
                    reason="Result was not statistically significant due to small number of studies.",
                ),
            }
        }
    )
    lint_bad = lint_grade_footnotes([bad_prof])
    codes = {x["code"] for x in lint_bad}
    assert "FORBIDDEN_STAT_SIG_IMPRECISION" in codes
    assert "FORBIDDEN_STUDY_COUNT_IMPRECISION" in codes


# ---------------------------------------------------------------------------
# 4. Dual-Reviewer Reconciliation, Exporters, Plots, Sync & CLI End-to-End
# ---------------------------------------------------------------------------


def _sample_inspect_pair() -> tuple[list[InspectSRStudyResult], list[InspectSRStudyResult]]:
    r1_s1 = build_inspect_sr_assessment(
        "Trial_01",
        check_responses=[
            InspectSRCheckRecord(check_id="1.1", response="No", reviewer_comments="Clear on Retraction Watch."),
            InspectSRCheckRecord(check_id="4.8", response="No", reviewer_comments="GRIM passes."),
        ],
        domain_judgements=_full_domain_judgements("No concerns"),  # type: ignore[arg-type]
        overall_judgement="No concerns",
        overall_justification="No integrity concerns identified.",
        recheck_log=InspectSRRecheckLog(
            initial_check_date="2026-11-01",
            presubmission_recheck_1_1_date="2026-11-28",
            presubmission_recheck_1_2_date="2026-11-28",
            post_meta_analysis_recheck_4_7_date="2026-11-28",
        ),
        correspondence=InspectSRCorrespondenceRecord(authors_contacted=True, contact_date="2026-11-05"),
        human_verified=True,
    )
    r1_s2 = build_inspect_sr_assessment(
        "Trial_02",
        check_responses=[InspectSRCheckRecord(check_id="4.8", response="Yes", reviewer_comments="GRIM mismatch.")],
        domain_judgements={
            "D1_post_publication": "No concerns",
            "D2_conduct_governance": "No concerns",
            "D3_text_figures": "No concerns",
            "D4_results": "Some concerns",
        },
        overall_judgement="Some concerns",
        overall_justification="Minor reporting discrepancy.",
        recheck_log=InspectSRRecheckLog(
            initial_check_date="2026-11-01",
            presubmission_recheck_1_1_date="2026-11-28",
            presubmission_recheck_1_2_date="2026-11-28",
            post_meta_analysis_recheck_4_7_date="2026-11-28",
        ),
        human_verified=True,
    )
    # R2 disagrees on Trial_02 overall + D4_results
    r2_s1 = r1_s1.model_copy(deep=True)
    r2_s2 = build_inspect_sr_assessment(
        "Trial_02",
        check_responses=[InspectSRCheckRecord(check_id="4.8", response="Yes", reviewer_comments="GRIM + SD mismatch.")],
        domain_judgements={
            "D1_post_publication": "No concerns",
            "D2_conduct_governance": "No concerns",
            "D3_text_figures": "No concerns",
            "D4_results": "Serious concerns",
        },
        overall_judgement="Serious concerns",
        overall_justification="Reconstructed SD impossible.",
        recheck_log=r1_s2.recheck_log,
        human_verified=True,
    )
    return [r1_s1, r1_s2], [r2_s1, r2_s2]


def test_dual_reviewer_kappa_adjudication_exporters_and_plots(tmp_path: Path) -> None:
    # Linear weighted kappa exact verification
    k_perfect = compute_weighted_cohens_kappa(["Low", "High"], ["Low", "High"], ["Low", "Some concerns", "High"])
    assert k_perfect["weighted_kappa"] == pytest.approx(1.0)
    assert k_perfect["exact_agreement_pct"] == pytest.approx(100.0)

    r1_insp, r2_insp = _sample_inspect_pair()
    rep_insp = compare_appraisal_reviewers(r1_insp, r2_insp, tool="inspect_sr", out_csv=tmp_path / "insp_conf.csv")
    assert rep_insp.matched_records == 2
    assert rep_insp.conflict_count >= 2
    assert rep_insp.unresolved_conflict_count == rep_insp.conflict_count
    assert rep_insp.weighted_kappa is not None
    assert math.isfinite(rep_insp.weighted_kappa)

    rep_insp_adj = adjudicate_appraisal_conflicts(
        rep_insp,
        [
            {
                "unique_id": c.unique_id,
                "study_id": c.study_id,
                "field_type": c.field_type,
                "field_name": c.field_name,
                "consensus_value": c.reviewer_2_value,
            }
            for c in rep_insp.conflicts
        ],
        out_consensus_json=tmp_path / "insp_consensus.json",
    )
    assert rep_insp_adj.unresolved_conflict_count == 0

    xlsx_insp = export_inspect_sr_workbook(r1_insp, tmp_path / "insp.xlsx", conflicts_report=rep_insp)
    xlsx_disp = export_appraisal_workbook(r1_insp, tool="inspect-sr", out_path=tmp_path / "insp_disp.xlsx")
    assert xlsx_disp.is_file()
    wb_insp = openpyxl.load_workbook(xlsx_insp)
    assert wb_insp.sheetnames == [
        "Summary",
        "Check_Matrix_21",
        "Forensic_Math_Audit",
        "PostPub_Recheck_Log",
        "Conflicts",
        "Author_IPD_Log",
    ]
    # DataValidation present on Check_Matrix_21 and #FF9696 highlight present on Conflicts
    assert len(wb_insp["Check_Matrix_21"].data_validations.dataValidation) >= 2
    ws_cf = wb_insp["Conflicts"]
    assert any(
        CONFLICT_HIGHLIGHT_HEX in str(ws_cf.cell(r, 7).fill.start_color.rgb or "")
        for r in range(2, ws_cf.max_row + 1)
    )

    docx_insp = export_inspect_sr_docx(r1_insp, tmp_path / "insp.docx")
    docx_disp = export_appraisal_docx(r1_insp, tool="inspect-sr", out_path=tmp_path / "insp_disp.docx")
    assert docx_disp.is_file()
    doc_i = Document(str(docx_insp))
    assert len(doc_i.tables) >= 4
    for tbl in doc_i.tables:
        assert tbl.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None

    insp_figs = export_appraisal_figures(r1_insp, tool="inspect-sr", figures_dir=tmp_path / "figs_insp")
    assert insp_figs["inspect_sr_traffic_light_png"].stat().st_size > 1000
    assert insp_figs["inspect_sr_traffic_light_svg"].stat().st_size > 500
    assert insp_figs["inspect_sr_summary_png"].stat().st_size > 1000

    # GRADE Dual-Reviewer, Exporters (.xlsx, .docx w:tblHeader, iSoF .html), and Plots
    g1 = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="DVT",
            study_design="rct",
            num_studies=3,
            total_participants=1200,
            rob_ratings_override=["Low", "Low", "Low"],
            effect_measure="RR",
            effect_estimate=0.10,
            ci_lower=0.04,
            ci_upper=0.26,
            assumed_control_risk=0.01,
            acr_source="Surgical control arm",
            decision_thresholds=compute_decision_thresholds_from_utility(0.6, timeframe="90 days"),
            acr_strata=[
                {"label": "Low risk", "acr": 0.005, "acr_source": "Low baseline cohort"},
                {"label": "High risk", "acr": 0.05, "acr_source": "High baseline cohort"},
            ],
            human_verified=True,
        )
    )
    g2 = g1.model_copy(
        update={
            "certainty": "Low",
            "final_score": 2,
            "certainty_symbol": "⊕⊕◯◯",
            "downgrades": {
                **g1.downgrades,
                "risk_of_bias": GRADEDomainJudgment(domain="risk_of_bias", adjustment=-1, rating="Serious", reason="Unclear allocation concealment."),
            },
        }
    )
    rep_grade = compare_grade_reviewers([g1], [g2], out_csv=tmp_path / "grade_conf.csv")
    assert rep_grade.conflict_count >= 2

    resolutions = [
        {
            "study_id": "DVT",
            "field_type": c.field_type,
            "field_name": c.field_name,
            "consensus_value": c.reviewer_1_value,
            "resolution_notes": "Panel consensus.",
        }
        for c in rep_grade.conflicts
    ]
    rep_grade_adj = adjudicate_grade_consensus(
        rep_grade,
        resolutions,
        out_consensus_json=tmp_path / "grade_consensus.json",
        out_audit_csv=tmp_path / "grade_conf_resolved.csv",
    )
    assert rep_grade_adj.unresolved_conflict_count == 0
    assert json.loads((tmp_path / "grade_consensus.json").read_text(encoding="utf-8"))["locked"] is True

    pico = GRADEPicoHeader(
        comparison_title="Stockings vs Control",
        population="Surgical patients",
        intervention="Graduated compression stockings",
        comparator="No prophylaxis",
    )
    xlsx_pref = export_grade_workbook(
        [g1],
        tmp_path / "grade_pref.xlsx",
        pico=pico,
        format_style="preferred",
        conflicts_report=rep_grade,
    )
    wb_g = openpyxl.load_workbook(xlsx_pref)
    assert wb_g.sheetnames == [
        "Summary_of_Findings",
        "Evidence_Profile",
        "Indirectness_Matrix",
        "Decision_Thresholds",
        "Conflicts",
        "Informative_Statements",
    ]
    assert "002D64" in str(wb_g["Evidence_Profile"].cell(1, 1).fill.start_color.rgb or "")
    assert any(MANDATORY_ACR_FOOTNOTE in str(c.value or "") for row in wb_g["Summary_of_Findings"].iter_rows() for c in row)

    xlsx_cls = export_grade_workbook([g1], tmp_path / "grade_cls.xlsx", pico=pico, format_style="classic")
    assert "Summary_of_Findings" in openpyxl.load_workbook(xlsx_cls).sheetnames

    docx_g = export_grade_docx([g1], tmp_path / "grade.docx", pico=pico)
    doc_g = Document(str(docx_g))
    assert len(doc_g.tables) >= 2
    for tbl in doc_g.tables:
        assert tbl.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None

    html_isof = export_grade_isof_html([g1], tmp_path / "isof.html", pico=pico)
    html_txt = html_isof.read_text(encoding="utf-8")
    assert "Interactive Summary of Findings" in html_txt
    assert "Low risk" in html_txt and "High risk" in html_txt
    assert "https://" not in html_txt  # standalone offline html (no CDN links)

    grade_figs = export_grade_figures([g1], figures_dir=tmp_path / "figs_grade")
    assert grade_figs["grade_evidence_matrix_png"].stat().st_size > 1000
    assert grade_figs["grade_effect_thresholds_svg"].stat().st_size > 500


def test_two_way_xlsx_sync_and_cli_pipeline_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj = tmp_path / "project"
    meta_dir = proj / "meta"
    audit_dir = proj / "audit_exports"
    out_dir = proj / "outputs"
    meta_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)

    # Seed INSPECT-SR and GRADE results (initially unverified & missing recheck on Trial_01)
    r1_insp, r2_insp = _sample_inspect_pair()
    unver_trial = r1_insp[0].model_copy(
        update={
            "human_verified": False,
            "recheck_log": InspectSRRecheckLog(initial_check_date="2026-11-01"),
        }
    )
    export_inspect_sr_outputs(
        [unver_trial],
        meta_path=meta_dir / "inspect_sr_results.json",
        csv_path=audit_dir / "inspect_sr_review.csv",
    )

    g_prof = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Mortality",
            study_design="rct",
            num_studies=2,
            total_participants=600,
            rob_ratings_override=["Low", "Low"],
            effect_measure="RR",
            effect_estimate=0.75,
            ci_lower=0.55,
            ci_upper=1.02,
            assumed_control_risk=0.10,
            acr_source="Control arm pooled mortality",
            human_verified=False,
        )
    )
    export_grade_outputs(
        [g_prof],
        meta_path=meta_dir / "grade_evidence_profile.json",
        csv_path=audit_dir / "grade_review.csv",
    )

    # 1. prefinalize-gate initially fails (exit 1)
    rc_gate_fail = cli_main(["prefinalize-gate", "--project-dir", str(proj), "--strict-verified"])
    assert rc_gate_fail == 1
    capsys.readouterr()

    # 2. CLI export-appraisal --tool inspect-sr & export-grade
    assert cli_main(["export-appraisal", "--project-dir", str(proj), "--tool", "inspect-sr"]) == 0
    capsys.readouterr()
    assert (out_dir / "inspect_sr_workbook.xlsx").is_file()
    assert (out_dir / "inspect_sr_appendix.docx").is_file()

    assert cli_main(["export-grade", "--project-dir", str(proj), "--format", "preferred"]) == 0
    capsys.readouterr()
    assert (out_dir / "GRADE_Summary_of_Findings.xlsx").is_file()
    assert (out_dir / "GRADE_Summary_of_Findings.docx").is_file()
    assert (out_dir / "GRADE_iSoF.html").is_file()

    # 3. Simulate reviewer human edits in both .xlsx workbooks and sync back via CLI
    wb_insp = openpyxl.load_workbook(out_dir / "inspect_sr_workbook.xlsx")
    ws_sum = wb_insp["Summary"]
    sum_hdrs = {ws_sum.cell(1, c).value: c for c in range(1, ws_sum.max_column + 1)}
    ws_sum.cell(2, sum_hdrs["Human Verified"], "true")
    ws_sum.cell(2, sum_hdrs["Overall Judgement"], "Some concerns")
    ws_sum.cell(2, sum_hdrs["D4 Results"], "Some concerns")
    ws_rec = wb_insp["PostPub_Recheck_Log"]
    rec_hdrs = {ws_rec.cell(1, c).value: c for c in range(1, ws_rec.max_column + 1)}
    ws_rec.cell(2, rec_hdrs["Pre-Sub 1.1 Recheck"], "2026-12-01")
    ws_rec.cell(2, rec_hdrs["Pre-Sub 1.2 Recheck"], "2026-12-01")
    ws_rec.cell(2, rec_hdrs["Post-MA 4.7 Recheck"], "2026-12-01")
    wb_insp.save(out_dir / "inspect_sr_workbook.xlsx")

    wb_grade = openpyxl.load_workbook(out_dir / "GRADE_Summary_of_Findings.xlsx")
    ws_ep = wb_grade["Evidence_Profile"]
    ep_hdrs = {ws_ep.cell(1, c).value: c for c in range(1, ws_ep.max_column + 1)}
    ws_ep.cell(2, ep_hdrs["Certainty (GRADE)"], "⊕⊕⊕◯ Moderate")
    ws_ep.cell(2, ep_hdrs["Human Verified"], "true")
    wb_grade.save(out_dir / "GRADE_Summary_of_Findings.xlsx")

    assert (
        cli_main(
            [
                "sync-overrides",
                "--project-dir",
                str(proj),
                "--xlsx",
                str(out_dir / "inspect_sr_workbook.xlsx"),
                "--tool",
                "inspect-sr",
                "--strict-verified",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "sync-overrides",
                "--project-dir",
                str(proj),
                "--xlsx",
                str(out_dir / "GRADE_Summary_of_Findings.xlsx"),
                "--tool",
                "grade",
                "--strict-verified",
            ]
        )
        == 0
    )
    capsys.readouterr()

    synced_insp = json.loads((meta_dir / "inspect_sr_results.json").read_text(encoding="utf-8"))
    assert synced_insp["results"][0]["overall_judgement"] == "Some concerns"
    assert synced_insp["results"][0]["status"] == "CONCERN"
    assert synced_insp["results"][0]["human_verified"] is True
    assert synced_insp["results"][0]["domains"]["D4_results"]["judgement"] == "Some concerns"
    assert synced_insp["results"][0]["recheck_log"]["presubmission_recheck_1_1_date"] == "2026-12-01"

    synced_grade = json.loads((meta_dir / "grade_evidence_profile.json").read_text(encoding="utf-8"))
    assert synced_grade["profiles"][0]["certainty"] == "Moderate"
    assert synced_grade["profiles"][0]["human_override"] == "Moderate"
    assert synced_grade["profiles"][0]["human_verified"] is True

    # Direct sync_appraisal_xlsx dispatch check
    direct_sync = sync_appraisal_xlsx(
        out_dir / "GRADE_Summary_of_Findings.xlsx",
        meta_dir=meta_dir,
        tool="grade",
        require_human_verified=True,
    )
    assert direct_sync.downstream_ready is True

    # 4. compare-appraisal with --adjudicate-json & unresolved conflicts blocking prefinalize-gate
    r1_json = tmp_path / "r1_insp.json"
    r2_json = tmp_path / "r2_insp.json"
    r1_json.write_text(json.dumps([x.model_dump(mode="json") for x in r1_insp]), encoding="utf-8")
    r2_json.write_text(json.dumps([x.model_dump(mode="json") for x in r2_insp]), encoding="utf-8")

    cmp_dir = tmp_path / "cmp_out"
    assert (
        cli_main(
            [
                "compare-appraisal",
                "--r1",
                str(r1_json),
                "--r2",
                str(r2_json),
                "--tool",
                "inspect-sr",
                "--out-dir",
                str(cmp_dir),
            ]
        )
        == 0
    )
    cmp_stdout = json.loads(capsys.readouterr().out)
    assert cmp_stdout["conflict_count"] >= 2
    assert (cmp_dir / "inspect_sr_conflicts_review.xlsx").is_file()

    # Unresolved conflicts JSON blocks prefinalize-gate
    assert (
        cli_main(
            [
                "prefinalize-gate",
                "--project-dir",
                str(proj),
                "--strict-verified",
                "--conflicts-json",
                str(cmp_dir / "inspect_sr_conflicts.json"),
            ]
        )
        == 1
    )
    capsys.readouterr()

    # Adjudicate all conflicts via --adjudicate-json -> gate passes (exit 0)
    raw_conf = json.loads((cmp_dir / "inspect_sr_conflicts.json").read_text(encoding="utf-8"))
    adj_file = tmp_path / "adj.json"
    adj_file.write_text(
        json.dumps(
            [
                {
                    "unique_id": c["unique_id"],
                    "study_id": c["study_id"],
                    "field_type": c["field_type"],
                    "field_name": c["field_name"],
                    "consensus_value": c["reviewer_2_value"],
                    "resolution_notes": "Adjudicated by R3",
                }
                for c in raw_conf["conflicts"]
            ]
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "compare-appraisal",
                "--r1",
                str(r1_json),
                "--r2",
                str(r2_json),
                "--tool",
                "inspect-sr",
                "--out-dir",
                str(cmp_dir),
                "--adjudicate-json",
                str(adj_file),
            ]
        )
        == 0
    )
    adj_stdout = json.loads(capsys.readouterr().out)
    assert adj_stdout["unresolved_conflict_count"] == 0
    assert Path(adj_stdout["consensus_json_path"]).is_file()

    assert (
        cli_main(
            [
                "prefinalize-gate",
                "--project-dir",
                str(proj),
                "--strict-verified",
                "--conflicts-json",
                str(cmp_dir / "inspect_sr_consensus.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    gate_direct = check_prefinalization_pipeline_gate(proj, meta_analysis_completed=True, require_human_verified=True)
    assert gate_direct["passed"] is True
