"""Comprehensive Phase 5B test suite for RoB 2.0 (XLSM parity), ROBINS-I V2 (Nov 2025),
dual-reviewer reconciliation, macro-free Excel/Word exporters, plots, two-way sync, GRADE, and CLI.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import openpyxl
import pytest
from docx import Document
from docx.oxml.ns import qn

from meddraft_ai import cli
from meddraft_ai.appraisal.common import (
    CONFLICT_HIGHLIGHT_HEX,
    ROB_EXTENDED_REVIEW_COLUMNS,
    SignalingAnswer,
    compare_appraisal_reviewers,
    normalize_robins_v2_answer,
)
from meddraft_ai.appraisal.plots import export_appraisal_figures, plot_summary_bars, plot_traffic_light
from meddraft_ai.appraisal.rob2 import (
    ROB2_XLSM_COLUMNS_85,
    RoB2Result,
    apply_rob2_conditional_skips,
    compute_rob2_from_signaling,
    compute_rob2_weighted_summary,
    dedupe_unique_ids,
    export_rob2_outputs,
    import_rob2_xlsm,
    score_rob2_domain1,
    score_rob2_domain2,
    score_rob2_domain3,
    score_rob2_domain4,
    score_rob2_domain5,
    score_rob2_overall,
    upsert_rob2_result,
)
from meddraft_ai.appraisal.robins_i import (
    ROBINS_I_V2_LOW_CONFOUNDING,
    ROBINS_I_V2_SKIPPED,
    ConfounderEvaluationRecord,
    RobinsIPreliminaryConsiderations,
    apply_robins_i_v2_conditional_skips,
    check_robins_i_v2_early_critical,
    compute_robins_i_from_signaling,
    compute_robins_i_weighted_summary,
    export_robins_i_outputs,
    score_robins_v2_domain1_variant_a,
    score_robins_v2_domain1_variant_b,
    score_robins_v2_domain2,
    score_robins_v2_domain3,
    score_robins_v2_domain4,
    score_robins_v2_domain5,
    score_robins_v2_domain6,
    score_robins_v2_overall,
)
from meddraft_ai.export.appraisal_exporters import (
    export_appraisal_docx,
    export_rob2_workbook,
    export_robins_i_workbook,
)
from meddraft_ai.screening.audit_sync import sync_appraisal_xlsx, sync_csv_file
from meddraft_ai.synthesis.grade_engine import GRADEOutcomeInput, compute_grade_profile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rob2_all_low(
    study_id: str,
    outcome: str = "Mortality",
    *,
    effect: str = "assignment",
    weight: float = 1.0,
    unique_id: str = "",
) -> RoB2Result:
    answers = [
        SignalingAnswer(question_id="1.1", answer="Y", verbatim_quote="computer random sequence", page=2),
        SignalingAnswer(question_id="1.2", answer="Y", verbatim_quote="central web allocation", page=2),
        SignalingAnswer(question_id="1.3", answer="N", verbatim_quote="balanced baseline table", page=3),
        SignalingAnswer(question_id="2.1", answer="N", verbatim_quote="double blind placebo", page=2),
        SignalingAnswer(question_id="2.2", answer="N", verbatim_quote="staff blinded to group", page=2),
        SignalingAnswer(question_id="2.6", answer="Y", verbatim_quote="intention-to-treat analysis", page=4),
        SignalingAnswer(question_id="3.1", answer="Y", verbatim_quote="98% completed follow-up", page=4),
        SignalingAnswer(question_id="4.1", answer="N", verbatim_quote="validated registry endpoint", page=3),
        SignalingAnswer(question_id="4.2", answer="N", verbatim_quote="identical ascertainment", page=3),
        SignalingAnswer(question_id="4.3", answer="N", verbatim_quote="blinded adjudicators", page=3),
        SignalingAnswer(question_id="5.1", answer="Y", verbatim_quote="pre-registered SAP NCT123", page=1),
        SignalingAnswer(question_id="5.2", answer="N"),
        SignalingAnswer(question_id="5.3", answer="N"),
    ]
    if effect == "adhering":
        answers.extend(
            [
                SignalingAnswer(question_id="2.4", answer="N"),
                SignalingAnswer(question_id="2.5", answer="N"),
            ]
        )
    return compute_rob2_from_signaling(
        answers,
        unique_id=unique_id or f"{study_id}_{effect}",
        study_id=study_id,
        assessor="Reviewer A",
        reference=f"{study_id} et al. 2024",
        experimental="Drug X",
        comparator="Placebo",
        outcome=outcome,
        results_text="OR 0.72 (0.55 to 0.94)",
        effect_of_interest=effect,
        adhering_deviations=["non-adherence to assigned intervention"] if effect == "adhering" else [],
        weight=weight,
        sources=["Journal article(s)", "Trial protocol"],
    )


def _make_robins_v2_answers_low(variant: str = "A") -> list[SignalingAnswer]:
    d1_answers = (
        [
            SignalingAnswer(question_id="1.1", answer="Y", verbatim_quote="propensity weighted cohort", page=3),
            SignalingAnswer(question_id="1.2", answer="Y", verbatim_quote="EHR validated ICD codes", page=3),
            SignalingAnswer(question_id="1.3", answer="Y"),
            SignalingAnswer(question_id="1.5", answer="N"),
        ]
        if variant.upper() == "B"
        else [
            SignalingAnswer(question_id="1.1", answer="Y", verbatim_quote="propensity weighted cohort", page=3),
            SignalingAnswer(question_id="1.2", answer="Y", verbatim_quote="EHR validated ICD codes", page=3),
            SignalingAnswer(question_id="1.3", answer="N"),
            SignalingAnswer(question_id="1.4", answer="N"),
        ]
    )
    return [
        *d1_answers,
        SignalingAnswer(question_id="2.1", answer="Y", verbatim_quote="treatment started at index date", page=4),
        SignalingAnswer(question_id="2.4", answer="N"),
        SignalingAnswer(question_id="2.5", answer="N"),
        SignalingAnswer(question_id="3.1", answer="Y"),
        SignalingAnswer(question_id="3.2", answer="N"),
        SignalingAnswer(question_id="3.3", answer="N"),
        SignalingAnswer(question_id="4.1", answer="Y"),
        SignalingAnswer(question_id="4.2", answer="Y"),
        SignalingAnswer(question_id="4.3", answer="Y"),
        SignalingAnswer(question_id="5.1", answer="N"),
        SignalingAnswer(question_id="5.2", answer="N"),
        SignalingAnswer(question_id="6.1", answer="Y"),
    ]


# ---------------------------------------------------------------------------
# 1. RoB 2.0 Macro Parity: Skips, Decision Trees, Weighted Summary, XLSM Import
# ---------------------------------------------------------------------------


class TestRoB2MacroParity:
    def test_conditional_na_gating_itt_pp_d3_d4(self) -> None:
        # ITT D2: 2.1=N, 2.2=N -> 2.3/2.4/2.5 = NA; 2.6=Y -> 2.7 = NA
        sk_itt = apply_rob2_conditional_skips(
            "assignment",
            {"2.1": "N", "2.2": "PN", "2.3": "Y", "2.4": "Y", "2.5": "Y", "2.6": "Y", "2.7": "N"},
        )
        assert (sk_itt["2.3"], sk_itt["2.4"], sk_itt["2.5"], sk_itt["2.7"]) == ("NA", "NA", "NA", "NA")

        sk_itt2 = apply_rob2_conditional_skips("assignment", {"2.1": "Y", "2.2": "N", "2.3": "N", "2.4": "Y"})
        assert (sk_itt2["2.4"], sk_itt2["2.5"]) == ("NA", "NA")

        # PP D2: 2.7 forced NA; 2.1/2.2 N -> 2.3 NA; clean 2.4/2.5 -> 2.6 NA
        sk_pp = apply_rob2_conditional_skips(
            "adhering",
            {"2.1": "N", "2.2": "N", "2.3": "N", "2.4": "N", "2.5": "PN", "2.6": "Y", "2.7": "Y"},
        )
        assert (sk_pp["2.3"], sk_pp["2.6"], sk_pp["2.7"]) == ("NA", "NA", "NA")

        # D3 & D4
        sk_d3 = apply_rob2_conditional_skips("assignment", {"3.1": "Y", "3.2": "N", "3.3": "Y", "3.4": "Y"})
        assert (sk_d3["3.2"], sk_d3["3.3"], sk_d3["3.4"]) == ("NA", "NA", "NA")

        sk_d4 = apply_rob2_conditional_skips("assignment", {"4.1": "N", "4.2": "PY", "4.3": "Y", "4.4": "Y", "4.5": "Y"})
        assert (sk_d4["4.3"], sk_d4["4.4"], sk_d4["4.5"]) == ("NA", "NA", "NA")

    def test_all_rob2_decision_tree_branches(self) -> None:
        # Domain 1
        assert score_rob2_domain1({"1.1": "Y", "1.2": "N", "1.3": "N"}) == "High"
        assert score_rob2_domain1({"1.1": "N", "1.2": "Y", "1.3": "Y"}) == "Some concerns"
        assert score_rob2_domain1({"1.1": "NI", "1.2": "Y", "1.3": "N"}) == "Low"
        assert score_rob2_domain1({"1.1": "Y", "1.2": "NI", "1.3": "N"}) == "Some concerns"
        assert score_rob2_domain1({"1.1": "Y", "1.2": "NI", "1.3": "Y"}) == "High"

        # Domain 2 ITT
        assert score_rob2_domain2({"2.1": "Y", "2.2": "N", "2.3": "NI", "2.6": "Y"}, "assignment") == "Some concerns"
        assert score_rob2_domain2({"2.1": "Y", "2.2": "N", "2.3": "Y", "2.4": "Y", "2.5": "N", "2.6": "Y"}, "assignment") == "High"
        assert score_rob2_domain2({"2.1": "N", "2.2": "N", "2.6": "N", "2.7": "N"}, "assignment") == "Some concerns"
        assert score_rob2_domain2({"2.1": "N", "2.2": "N", "2.6": "N", "2.7": "Y"}, "assignment") == "High"

        # Domain 2 PP
        assert score_rob2_domain2({"2.1": "N", "2.2": "N", "2.4": "N", "2.5": "N"}, "adhering") == "Low"
        assert score_rob2_domain2({"2.1": "Y", "2.2": "N", "2.3": "N", "2.6": "Y"}, "adhering") == "Some concerns"
        assert score_rob2_domain2({"2.1": "Y", "2.2": "N", "2.3": "N", "2.6": "N"}, "adhering") == "High"
        assert score_rob2_domain2({"2.1": "N", "2.2": "N", "2.4": "Y", "2.6": "Y"}, "adhering") == "Some concerns"

        # Domain 3
        assert score_rob2_domain3({"3.1": "Y"}) == "Low"
        assert score_rob2_domain3({"3.1": "N", "3.2": "Y"}) == "Low"
        assert score_rob2_domain3({"3.1": "N", "3.2": "N", "3.3": "N"}) == "Low"
        assert score_rob2_domain3({"3.1": "N", "3.2": "N", "3.3": "Y", "3.4": "N"}) == "Some concerns"
        assert score_rob2_domain3({"3.1": "N", "3.2": "N", "3.3": "Y", "3.4": "NI"}) == "High"

        # Domain 4 (verified against flowcharts + SugButton4_Click)
        assert score_rob2_domain4({"4.1": "Y", "4.2": "N"}) == "High"
        assert score_rob2_domain4({"4.1": "N", "4.2": "Y"}) == "High"
        assert score_rob2_domain4({"4.1": "NI", "4.2": "N", "4.3": "N"}) == "Low"
        assert score_rob2_domain4({"4.1": "N", "4.2": "N", "4.3": "Y", "4.4": "N"}) == "Low"
        assert score_rob2_domain4({"4.1": "N", "4.2": "N", "4.3": "Y", "4.4": "Y", "4.5": "N"}) == "Some concerns"
        assert score_rob2_domain4({"4.1": "N", "4.2": "N", "4.3": "Y", "4.4": "Y", "4.5": "Y"}) == "High"
        assert score_rob2_domain4({"4.1": "N", "4.2": "NI", "4.3": "N"}) == "Some concerns"
        assert score_rob2_domain4({"4.1": "N", "4.2": "NI", "4.3": "Y", "4.4": "Y", "4.5": "Y"}) == "High"

        # Domain 5
        assert score_rob2_domain5({"5.1": "Y", "5.2": "N", "5.3": "N"}) == "Low"
        assert score_rob2_domain5({"5.1": "N", "5.2": "N", "5.3": "N"}) == "Some concerns"
        assert score_rob2_domain5({"5.1": "Y", "5.2": "PY", "5.3": "N"}) == "High"
        assert score_rob2_domain5({"5.1": "Y", "5.2": "N", "5.3": "NI"}) == "Some concerns"

        # Overall + escalation
        d_sc = {"D1": "Some concerns", "D2": "Some concerns", "D3": "Some concerns", "D4": "Low", "D5": "Low"}
        assert score_rob2_overall(d_sc) == ("Some concerns", True)
        assert score_rob2_overall(d_sc, escalate_multiple_some_concerns=True) == ("High", True)

    def test_weighted_itt_pp_summary_upsert_and_xlsm_import(self, tmp_path: Path) -> None:
        r1 = _make_rob2_all_low("Trial1", weight=3.0, effect="assignment", unique_id="UID_1")
        r2 = compute_rob2_from_signaling(
            [SignalingAnswer(question_id="1.1", answer="Y"), SignalingAnswer(question_id="1.2", answer="N"), SignalingAnswer(question_id="1.3", answer="N")],
            unique_id="UID_2",
            study_id="Trial2",
            effect_of_interest="assignment",
            weight=1.0,
        )
        r3_pp = _make_rob2_all_low("Trial3", weight=2.0, effect="adhering", unique_id="UID_3")

        # Case-insensitive unique_id upsert & dedupe
        recs = upsert_rob2_result([r1, r2, r3_pp], r1.model_copy(update={"unique_id": "uid_1", "weight": 3.0}))
        assert len(dedupe_unique_ids(recs)) == 3

        itt_sum = compute_rob2_weighted_summary(recs, effect_of_interest="assignment")
        assert itt_sum["D1_randomization"]["Low"] == 75.0
        assert itt_sum["D1_randomization"]["High"] == 25.0
        pp_sum = compute_rob2_weighted_summary(recs, effect_of_interest="adhering")
        assert pp_sum["Overall"]["Low"] == 100.0
        assert pp_sum["Overall"]["n"] == 1

        # Build an 85-col Cochrane Results worksheet and import via import_rob2_xlsm
        xlsm_like = tmp_path / "ROB2_filled.xlsm"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Results"
        for col_idx, name in ROB2_XLSM_COLUMNS_85.items():
            ws.cell(2, col_idx, name)
        col_by_name = {v: k for k, v in ROB2_XLSM_COLUMNS_85.items()}
        row_data = {
            "time": "2025/11/01 10.00",
            "unique_id": "XLSM_01",
            "assessor": "UN",
            "study_id": "Patel 2024",
            "reference": "NEJM 2024",
            "experimental": "Statin",
            "comparator": "Placebo",
            "outcome": "MACE",
            "results_text": "HR 0.81 (0.69-0.95)",
            "aim": "assignment to intervention (the 'intention-to-treat' effect)",
            "weight": 42.5,
            "sources": "Journal article(s); Trial protocol",
            "q1_1": "Y", "q1_2": "Y", "q1_3": "N",
            "q2_1": "N", "q2_2": "N", "q2_6": "Y",
            "q3_1": "Y",
            "q4_1": "N", "q4_2": "N", "q4_3": "N",
            "q5_1": "Y", "q5_2": "N", "q5_3": "N",
            "d1_algorithm": "Low", "d1_judgement": "Some concerns", "d1_note": "Manual override note",
            "d2_algorithm": "Low", "d2_judgement": "Low",
            "d3_algorithm": "Low", "d3_judgement": "Low",
            "d4_algorithm": "Low", "d4_judgement": "Low",
            "d5_algorithm": "Low", "d5_judgement": "Low",
            "overall_algorithm": "Low", "overall_judgement": "Some concerns",
            "overall_direction": "Towards null",
        }
        for cname, val in row_data.items():
            ws.cell(3, col_by_name[cname], val)
        wb.save(xlsm_like)

        imported = import_rob2_xlsm(xlsm_like, save_meta_path=tmp_path / "meta" / "rob2_results.json")
        assert len(imported) == 1
        assert imported[0].unique_id == "XLSM_01"
        assert imported[0].weight == 42.5
        assert imported[0].domains["D1_randomization"].algorithm_judgement == "Low"
        assert imported[0].domains["D1_randomization"].assessor_judgement == "Some concerns"
        assert imported[0].domains["D1_randomization"].override_justification == "Manual override note"
        assert imported[0].overall_rating == "Some concerns"
        assert (tmp_path / "meta" / "rob2_results.json").is_file()


# ---------------------------------------------------------------------------
# 2. ROBINS-I V2 (Nov 2025) Parity
# ---------------------------------------------------------------------------


class TestRobinsIV2Parity:
    def test_early_exit_critical_gates(self) -> None:
        p_b2 = RobinsIPreliminaryConsiderations(
            pre_specified_confounders=["age", "smoking"],
            b1_attempted_confounding_control="N",
            b2_sufficient_confounding_concern="Y",
            b3_inappropriate_outcome_measurement="N",
        )
        assert check_robins_i_v2_early_critical(p_b2)[0] is True
        res_b2 = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low(),
            study_id="NRSI_Unadj",
            preliminary=p_b2,
        )
        assert res_b2.early_critical_stop is True
        assert res_b2.overall_rating == "Critical"
        assert all(d.rating == ROBINS_I_V2_SKIPPED for d in res_b2.domains.values())

        p_b3 = RobinsIPreliminaryConsiderations(
            b1_attempted_confounding_control="Y",
            b2_sufficient_confounding_concern="NA",
            b3_inappropriate_outcome_measurement="PY",
        )
        res_b3 = compute_robins_i_from_signaling([], study_id="NRSI_BadMeasure", preliminary=p_b3)
        assert res_b3.early_critical_stop is True
        assert res_b3.overall_rating == "Critical"

    def test_normalization_and_conditional_skips(self) -> None:
        # Cribsheet 3.1 'SY' alias normalizes cleanly to 'SN'
        assert normalize_robins_v2_answer("SY", question_id="3.1") == "SN"
        assert normalize_robins_v2_answer("WN", question_id="1.1", variant="A") == "WN"
        assert normalize_robins_v2_answer("PY", question_id="2.4") == "WY"

        sk_d1 = apply_robins_i_v2_conditional_skips("A", {"1.1": "SN", "1.2": "Y", "1.3": "N", "1.4": "N"})
        assert (sk_d1["1.2"], sk_d1["1.3"]) == ("NA", "NA")

        sk_d4 = apply_robins_i_v2_conditional_skips("A", {"4.1": "Y", "4.2": "PY", "4.3": "Y", "4.4": "Y"})
        assert (sk_d4["4.4"], sk_d4["4.11"]) == ("NA", "NA")

    def test_all_robins_i_v2_domain_decision_trees(self) -> None:
        # Domain 1 Variant A
        assert score_robins_v2_domain1_variant_a({"1.1": "Y", "1.2": "Y", "1.3": "N", "1.4": "N"}) == ROBINS_I_V2_LOW_CONFOUNDING
        assert score_robins_v2_domain1_variant_a({"1.1": "WN", "1.2": "WN", "1.3": "N", "1.4": "N"}) == "Moderate"
        assert score_robins_v2_domain1_variant_a({"1.1": "SN", "1.4": "N"}) == "Serious"
        assert score_robins_v2_domain1_variant_a({"1.1": "SN", "1.4": "Y"}) == "Critical"
        assert score_robins_v2_domain1_variant_a({"1.1": "Y", "1.3": "Y", "1.2": "WN", "1.4": "N"}) == "Critical"

        # Domain 1 Variant B (Per-Protocol / g-methods)
        assert score_robins_v2_domain1_variant_b({"1.1": "Y", "1.2": "Y", "1.3": "Y", "1.5": "N"}) == ROBINS_I_V2_LOW_CONFOUNDING
        assert score_robins_v2_domain1_variant_b({"1.1": "Y", "1.2": "WN", "1.3": "WN", "1.5": "N"}) == "Moderate"
        assert score_robins_v2_domain1_variant_b({"1.1": "N", "1.4": "N", "1.5": "N"}) == "Serious"
        assert score_robins_v2_domain1_variant_b({"1.1": "N", "1.4": "Y", "1.5": "N"}) == "Critical"

        # Domain 2 Classification of interventions
        assert score_robins_v2_domain2({"2.1": "Y", "2.4": "N", "2.5": "N"}) == "Low"
        assert score_robins_v2_domain2({"2.1": "N", "2.2": "N", "2.3": "WY", "2.4": "N", "2.5": "N"}) == "Moderate"
        assert score_robins_v2_domain2({"2.1": "N", "2.2": "N", "2.3": "WY", "2.4": "SY", "2.5": "N"}) == "Critical"
        assert score_robins_v2_domain2({"2.1": "N", "2.2": "N", "2.3": "N", "2.4": "N", "2.5": "N"}) == "Serious"
        assert score_robins_v2_domain2({"2.1": "N", "2.2": "N", "2.3": "N", "2.4": "WY", "2.5": "N"}) == "Critical"

        # Domain 3 Selection (including 3.1 SY -> SN normalization)
        assert score_robins_v2_domain3({"3.1": "Y", "3.2": "N", "3.3": "N"}) == "Low"
        assert score_robins_v2_domain3({"3.1": "WN", "3.3": "N"}) == "Moderate"
        assert score_robins_v2_domain3({"3.1": "SY", "3.3": "N", "3.6": "N", "3.7": "N", "3.8": "N"}) == "Serious"
        assert score_robins_v2_domain3({"3.1": "SN", "3.3": "N", "3.6": "Y"}) == "Moderate"
        assert score_robins_v2_domain3({"3.1": "SN", "3.3": "N", "3.6": "N", "3.7": "N", "3.8": "Y"}) == "Critical"

        # Domain 4 Missing data (Complete case / Imputation / Alternative + 4.11)
        assert score_robins_v2_domain4({"4.1": "Y", "4.2": "Y", "4.3": "Y"}) == "Low"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "Y", "4.5": "N"}) == "Low"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "Y", "4.5": "Y", "4.6": "SN", "4.11": "N"}) == "Critical"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "Y", "4.5": "Y", "4.6": "SN", "4.11": "Y"}) == "Serious"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "N", "4.7": "Y", "4.8": "N"}) == "Serious"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "N", "4.7": "Y", "4.8": "Y", "4.9": "Y"}) == "Low"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "N", "4.7": "N", "4.10": "WN", "4.11": "Y"}) == "Moderate"
        assert score_robins_v2_domain4({"4.1": "N", "4.4": "N", "4.7": "N", "4.10": "SN", "4.11": "N"}) == "Critical"

        # Domain 5 Measurement
        assert score_robins_v2_domain5({"5.1": "Y", "5.2": "N"}) == "Serious"
        assert score_robins_v2_domain5({"5.1": "N", "5.2": "N"}) == "Low"
        assert score_robins_v2_domain5({"5.1": "N", "5.2": "Y", "5.3": "WY"}) == "Moderate"
        assert score_robins_v2_domain5({"5.1": "N", "5.2": "Y", "5.3": "SY"}) == "Serious"
        assert score_robins_v2_domain5({"5.1": "NI", "5.2": "Y", "5.3": "N"}) == "Moderate"

        # Domain 6 Reported result (including 6.4 subgroups)
        assert score_robins_v2_domain6({"6.1": "Y"}) == "Low"
        assert score_robins_v2_domain6({"6.1": "N", "6.2": "N", "6.3": "N", "6.4": "N"}) == "Low"
        assert score_robins_v2_domain6({"6.1": "N", "6.2": "NI", "6.3": "N", "6.4": "N"}) == "Moderate"
        assert score_robins_v2_domain6({"6.1": "N", "6.2": "NI", "6.3": "NI", "6.4": "NI"}) == "Serious"
        assert score_robins_v2_domain6({"6.1": "N", "6.2": "Y", "6.3": "N", "6.4": "N"}) == "Serious"
        assert score_robins_v2_domain6({"6.1": "N", "6.2": "Y", "6.3": "N", "6.4": "PY"}) == "Critical"

        # Overall Low-except-uncontrolled & additive escalation
        low_res = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low(),
            study_id="CohortA",
            confounding_factors=[
                ConfounderEvaluationRecord(
                    category="pre_specified",
                    confounding_factor="Smoking",
                    measured_variables="Pack-years",
                    controlled="Y",
                    measured_validly_reliably="Y",
                    verbatim_quote="adjusted for pack-years",
                    page=3,
                )
            ],
        )
        assert low_res.overall_rating == ROBINS_I_V2_LOW_CONFOUNDING

        ov_mod, note_m = score_robins_v2_overall(
            {
                "D1_confounding": ROBINS_I_V2_LOW_CONFOUNDING,
                "D2_classification": "Moderate",
                "D3_selection": "Moderate",
                "D4_missing_data": "Low",
                "D5_measurement": "Low",
                "D6_reported_result": "Low",
            },
            escalate_additive=True,
        )
        assert ov_mod == "Serious"
        assert "Moderate" in note_m

    def test_robins_i_v2_override_requires_justification(self) -> None:
        base_answers = _make_robins_v2_answers_low()
        with pytest.raises(ValueError, match="requires a non-empty justification"):
            compute_robins_i_from_signaling(
                base_answers,
                study_id="OvrMissingDom",
                assessor_domain_overrides={"D2_classification": "Serious"},
            )

        with pytest.raises(ValueError, match="requires a non-empty override_justification"):
            compute_robins_i_from_signaling(
                base_answers,
                study_id="OvrMissingOverall",
                assessor_overall="Moderate",
            )

        res_ok = compute_robins_i_from_signaling(
            base_answers,
            study_id="OvrWithJust",
            assessor_domain_overrides={"D2_classification": "Serious"},
            domain_override_justifications={
                "D2_classification": "Post-baseline exposure proxy likely introduced differential misclassification."
            },
        )
        d2 = res_ok.domains["D2_classification"]
        assert d2.algorithm_judgement == "Low"
        assert d2.assessor_judgement == "Serious"
        assert d2.override_justification.startswith("Post-baseline")
        assert res_ok.overall_rating == "Serious"


# ---------------------------------------------------------------------------
# 3. Conflicts, Exporters (.xlsx / .docx), Plots, Sync, GRADE & CLI
# ---------------------------------------------------------------------------


class TestExportersPlotsSyncGradeCLI:
    def test_dual_reviewer_conflicts_and_excel_highlight(self, tmp_path: Path) -> None:
        r1 = _make_rob2_all_low("S01", weight=1.0, unique_id="U1")
        r2_answers = [
            SignalingAnswer(question_id="1.1", answer="Y"),
            SignalingAnswer(question_id="1.2", answer="N"),  # Disagrees on 1.2 -> D1 High -> Overall High
            SignalingAnswer(question_id="1.3", answer="N"),
            SignalingAnswer(question_id="2.1", answer="N"),
            SignalingAnswer(question_id="2.2", answer="N"),
            SignalingAnswer(question_id="2.6", answer="Y"),
            SignalingAnswer(question_id="3.1", answer="Y"),
            SignalingAnswer(question_id="4.1", answer="N"),
            SignalingAnswer(question_id="4.2", answer="N"),
            SignalingAnswer(question_id="4.3", answer="N"),
            SignalingAnswer(question_id="5.1", answer="Y"),
            SignalingAnswer(question_id="5.2", answer="N"),
            SignalingAnswer(question_id="5.3", answer="N"),
        ]
        r2 = compute_rob2_from_signaling(r2_answers, unique_id="u1", study_id="S01")

        report = compare_appraisal_reviewers(
            [r1],
            [r2],
            tool="rob2",
            out_csv=tmp_path / "rob2_conflicts.csv",
        )
        assert report.matched_records == 1
        assert report.conflict_count == 3  # D1 domain, Overall, and signaling 1.2
        assert Path(report.csv_path or "").is_file()

        xlsx_p = export_rob2_workbook([r1], tmp_path / "rob2.xlsx", conflicts_report=report)
        wb = openpyxl.load_workbook(xlsx_p)
        assert {"Summary", "Signalling_Questions", "Print (ITT)", "Print (PP)", "Conflicts"}.issubset(
            set(wb.sheetnames)
        )
        ws_conf = wb["Conflicts"]
        assert ws_conf.cell(2, 7).fill.fgColor.rgb.endswith(CONFLICT_HIGHLIGHT_HEX)
        assert ws_conf.cell(2, 8).fill.fgColor.rgb.endswith(CONFLICT_HIGHLIGHT_HEX)

        ws_sig = wb["Signalling_Questions"]
        assert len(ws_sig.data_validations.dataValidation) >= 2

    def test_robins_i_v2_workbook_docx_headers_and_plots(self, tmp_path: Path) -> None:
        r_a = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low(),
            unique_id="NRSI_A",
            study_id="Cohort A",
            outcome="Mortality",
            variant="A",
            weight=3.0,
            preliminary=RobinsIPreliminaryConsiderations(
                pre_specified_confounders=["Age"],
                numerical_result="aHR 0.80",
                c4_accounts_for_switches_deviations=False,
                information_sources=["Journal article(s)"],
            ),
            confounding_factors=[
                ConfounderEvaluationRecord(
                    category="pre_specified",
                    confounding_factor="Age",
                    measured_variables="Years",
                    controlled="Y",
                    measured_validly_reliably="Y",
                )
            ],
        )
        r_b = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low("B"),
            unique_id="NRSI_B",
            study_id="Cohort B",
            outcome="Mortality",
            variant="B",
            weight=1.0,
            preliminary=RobinsIPreliminaryConsiderations(
                pre_specified_confounders=["Age"],
                numerical_result="aHR 1.15",
                c4_accounts_for_switches_deviations=True,
            ),
        )
        sum_a = compute_robins_i_weighted_summary([r_a, r_b], variant_filter="A")
        sum_b = compute_robins_i_weighted_summary([r_a, r_b], variant_filter="B")
        assert sum_a["Overall"]["Low"] == 100.0 and sum_a["Overall"]["total_weight"] == 3.0
        assert sum_b["Overall"]["Low"] == 100.0 and sum_b["Overall"]["total_weight"] == 1.0

        xlsx_ri = export_robins_i_workbook([r_a, r_b], tmp_path / "robins_i.xlsx")
        wb = openpyxl.load_workbook(xlsx_ri)
        assert {
            "Summary",
            "Signalling_Questions",
            "Preliminary_Considerations",
            "Confounders",
            "Print (ITT)",
            "Print (PP)",
        }.issubset(set(wb.sheetnames))

        # Word appendix checks w:tblHeader on EVERY table (both RoB 2 and ROBINS-I V2)
        docx_ri = export_appraisal_docx([r_a, r_b], tool="robins-i", out_path=tmp_path / "robins_i.docx")
        d_ri = Document(str(docx_ri))
        assert len(d_ri.tables) >= 4
        for tbl in d_ri.tables:
            trPr = tbl.rows[0]._tr.find(qn("w:trPr"))
            assert trPr is not None and trPr.find(qn("w:tblHeader")) is not None

        r2_itt = _make_rob2_all_low("RCT_A", effect="assignment", weight=3.0)
        r2_pp = _make_rob2_all_low("RCT_B", effect="adhering", weight=1.0)
        docx_r2 = export_appraisal_docx([r2_itt, r2_pp], tool="rob2", out_path=tmp_path / "rob2.docx")
        d_r2 = Document(str(docx_r2))
        assert len(d_r2.tables) >= 4
        for tbl in d_r2.tables:
            trPr = tbl.rows[0]._tr.find(qn("w:trPr"))
            assert trPr is not None and trPr.find(qn("w:tblHeader")) is not None

        # Publication plots (300-DPI PNG + SVG) for both tools
        figs_r2 = export_appraisal_figures([r2_itt, r2_pp], tool="rob2", figures_dir=tmp_path / "figs_r2")
        assert len(figs_r2) == 12  # (itt, pp) * (tl, weighted, unweighted) * (png, svg)
        for p in figs_r2.values():
            assert p.is_file() and p.stat().st_size > 200

        figs_ri = export_appraisal_figures([r_a, r_b], tool="robins-i", figures_dir=tmp_path / "figs_ri")
        assert len(figs_ri) == 12
        for p in figs_ri.values():
            assert p.is_file() and p.stat().st_size > 200

        tl_single = plot_traffic_light([r_a], tool="robins-i", out_path=tmp_path / "single.png")
        bar_single = plot_summary_bars([r_a], tool="robins-i", weighted=False, out_path=tmp_path / "single_bar.svg")
        assert tl_single.is_file() and bar_single.is_file()

    def test_two_way_xlsx_and_v2_csv_sync_recomputation(self, tmp_path: Path) -> None:
        r1 = _make_rob2_all_low("Trial1", unique_id="SYNC_01", weight=1.0)
        meta_dir = tmp_path / "meta"
        csv_path = tmp_path / "audit_exports" / "rob2_review.csv"
        export_rob2_outputs([r1], meta_path=meta_dir / "rob2_results.json", csv_path=csv_path)

        # Verify extended CSV schema columns are written
        with csv_path.open("r", encoding="utf-8") as fh:
            hdrs = next(csv.reader(fh))
        assert tuple(hdrs) == ROB_EXTENDED_REVIEW_COLUMNS

        xlsx_p = export_rob2_workbook([r1], tmp_path / "outputs" / "rob2.xlsx")
        # Edit Signalling_Questions 1.2 -> N, Summary Weight -> 4.0, and Summary D2 -> High in Excel
        wb = openpyxl.load_workbook(xlsx_p)
        ws_sig = wb["Signalling_Questions"]
        for row_idx in range(2, ws_sig.max_row + 1):
            if str(ws_sig.cell(row_idx, 6).value) == "1.2":
                ws_sig.cell(row_idx, 8, "N")
            ws_sig.cell(row_idx, 16, "true")
        ws_sum = wb["Summary"]
        ws_sum.cell(2, 11, 4.0)  # Weight column
        sum_headers = [ws_sum.cell(1, c).value for c in range(1, ws_sum.max_column + 1)]
        ws_sum.cell(2, sum_headers.index("D2") + 1, "High")
        wb.save(xlsx_p)

        sync_rep = sync_appraisal_xlsx(xlsx_p, meta_dir=meta_dir, tool="rob2", require_human_verified=True)
        assert sync_rep.downstream_ready is True
        saved = json.loads((meta_dir / "rob2_results.json").read_text(encoding="utf-8"))
        rec = saved["results"][0]
        assert rec["weight"] == 4.0
        assert rec["domains"]["D1_randomization"]["algorithm_judgement"] == "High"
        assert rec["domains"]["D2_deviations"]["algorithm_judgement"] == "Low"
        assert rec["domains"]["D2_deviations"]["assessor_judgement"] == "High"
        assert rec["overall_rating"] == "High"

        # ROBINS-I V2 CSV sync with WN/SN/WY/SY updates
        ri = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low(),
            unique_id="RI_SYNC_01",
            study_id="CohortSync",
        )
        ri_csv = tmp_path / "audit_exports" / "robins_i_review.csv"
        export_robins_i_outputs([ri], meta_path=meta_dir / "robins_i_results.json", csv_path=ri_csv)
        ri_rows = list(csv.DictReader(ri_csv.read_text(encoding="utf-8").splitlines()))
        for r in ri_rows:
            r["human_verified"] = "true"
            if r["domain_or_item"] == "D1_confounding":
                r["signaling_summary"] = "1.1=SN; 1.2=NA; 1.3=NA; 1.4=N"
        with ri_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ri_rows[0].keys()))
            w.writeheader()
            w.writerows(ri_rows)
        ri_sync = sync_csv_file(None, ri_csv, meta_dir=meta_dir, require_human_verified=True)
        assert ri_sync.downstream_ready is True
        ri_saved = json.loads((meta_dir / "robins_i_results.json").read_text(encoding="utf-8"))
        assert ri_saved["results"][0]["domains"]["D1_confounding"]["rating"] == "Serious"
        assert ri_saved["results"][0]["overall_rating"] == "Serious"

        # ROBINS-I V2 xlsx override without justification is flagged when require_human_verified=True
        ri_xlsx = export_robins_i_workbook([ri], tmp_path / "outputs" / "robins_i.xlsx")
        wb_ri = openpyxl.load_workbook(ri_xlsx)
        ws_ri_sig = wb_ri["Signalling_Questions"]
        for row_idx in range(2, ws_ri_sig.max_row + 1):
            ws_ri_sig.cell(row_idx, 16, "true")
        ws_ri_sum = wb_ri["Summary"]
        ri_sum_hdrs = [ws_ri_sum.cell(1, c).value for c in range(1, ws_ri_sum.max_column + 1)]
        ws_ri_sum.cell(2, ri_sum_hdrs.index("D2") + 1, "Serious")
        wb_ri.save(ri_xlsx)
        ri_xlsx_rep = sync_appraisal_xlsx(ri_xlsx, meta_dir=meta_dir, tool="robins-i", require_human_verified=True)
        assert ri_xlsx_rep.downstream_ready is False
        assert any("missing override_justification" in issue for issue in ri_xlsx_rep.blocking_issues)

    def test_grade_engine_robins_i_v2_low_and_critical_exclusion(self, tmp_path: Path) -> None:
        meta_dir = tmp_path / "meta"
        r_low = compute_robins_i_from_signaling(
            _make_robins_v2_answers_low(),
            study_id="Obs_Clean",
            outcome="Survival",
        )
        r_crit = compute_robins_i_from_signaling(
            [],
            study_id="Obs_Critical",
            outcome="Survival",
            preliminary=RobinsIPreliminaryConsiderations(
                b1_attempted_confounding_control="N",
                b2_sufficient_confounding_concern="Y",
            ),
        )
        export_robins_i_outputs(
            [r_low, r_crit],
            meta_path=meta_dir / "robins_i_results.json",
            csv_path=tmp_path / "audit_exports" / "robins_i_review.csv",
        )

        prof_low = compute_grade_profile(
            GRADEOutcomeInput(
                outcome="Survival",
                study_design="observational",
                num_studies=1,
                total_participants=300,
                study_ids=["Obs_Clean"],
            ),
            meta_dir=meta_dir,
        )
        assert prof_low.downgrades["risk_of_bias"].adjustment == 0
        assert prof_low.robins_i_critical_excluded_studies == []

        prof_crit = compute_grade_profile(
            GRADEOutcomeInput(
                outcome="Survival",
                study_design="observational",
                num_studies=2,
                total_participants=500,
                study_ids=["Obs_Clean", "Obs_Critical"],
            ),
            meta_dir=meta_dir,
        )
        assert prof_crit.robins_i_critical_excluded_studies == ["Obs_Critical"]
        assert "exclusion from primary synthesis" in prof_crit.downgrades["risk_of_bias"].reason

    def test_cli_import_compare_export_and_sync_xlsx(self, tmp_path: Path, capsys) -> None:
        proj = tmp_path / "rob2_cli_proj"
        proj.mkdir()

        # 1. import-rob2-xlsm
        xlsm = tmp_path / "in_rob2.xlsm"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Results"
        for c_i, col_name in ROB2_XLSM_COLUMNS_85.items():
            ws.cell(2, c_i, col_name)
        cmap = {v: k for k, v in ROB2_XLSM_COLUMNS_85.items()}
        for k, v in {
            "unique_id": "CLI_01",
            "study_id": "Garcia 2024",
            "outcome": "Pain VAS",
            "aim": "assignment",
            "weight": 10.0,
            "q1_1": "Y", "q1_2": "Y", "q1_3": "N",
            "q2_1": "N", "q2_2": "N", "q2_6": "Y",
            "q3_1": "Y",
            "q4_1": "N", "q4_2": "N", "q4_3": "N",
            "q5_1": "Y", "q5_2": "N", "q5_3": "N",
            "d1_judgement": "Low", "d2_judgement": "Low", "d3_judgement": "Low",
            "d4_judgement": "Low", "d5_judgement": "Low", "overall_judgement": "Low",
        }.items():
            ws.cell(3, cmap[k], v)
        wb.save(xlsm)

        assert cli.main(["import-rob2-xlsm", "--xlsm", str(xlsm), "--project-dir", str(proj)]) == 0
        imp_out = json.loads(capsys.readouterr().out)
        assert imp_out["count"] == 1

        # 2. export-appraisal
        assert cli.main(["export-appraisal", "--project-dir", str(proj), "--tool", "rob2"]) == 0
        exp_out = json.loads(capsys.readouterr().out)
        assert Path(exp_out["xlsx_path"]).is_file()
        assert Path(exp_out["docx_path"]).is_file()
        assert len(exp_out["figures"]) == 6  # itt: tl, weighted, unweighted x png/svg

        # 3. compare-appraisal
        r2_json = proj / "r2.json"
        r2_modified = _make_rob2_all_low("Garcia 2024", outcome="Pain VAS", unique_id="CLI_01")
        r2_modified.domains["D5_reported_result"].assessor_judgement = "High"
        r2_modified.overall_rating = "High"
        r2_modified.assessor_overall = "High"
        r2_json.write_text(json.dumps({"results": [r2_modified.model_dump(mode="json")]}), encoding="utf-8")

        assert cli.main([
            "compare-appraisal",
            "--r1", str(proj / "meta" / "rob2_results.json"),
            "--r2", str(r2_json),
            "--tool", "rob2",
            "--out-dir", str(proj / "audit_exports"),
        ]) == 0
        cmp_out = json.loads(capsys.readouterr().out)
        assert cmp_out["conflict_count"] >= 2

        # 4. sync-overrides --xlsx
        assert cli.main([
            "sync-overrides",
            "--project-dir", str(proj),
            "--xlsx", str(exp_out["xlsx_path"]),
            "--tool", "rob2",
        ]) == 0
        sync_out = json.loads(capsys.readouterr().out)
        assert sync_out["success"] is True
