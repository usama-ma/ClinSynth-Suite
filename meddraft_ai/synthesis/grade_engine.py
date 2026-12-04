"""Official GRADE Evidence Profile & Summary of Findings (SoF) engine.

Implements GRADE Book 2026 (including Guidance 42 decision thresholds & Good Practice
Statements), Cochrane Handbook v6.5 Ch. 11, 14, 15, and 24, and GRADE Handbook 5.2-5.4:
- PICO comparisons, 1-9 outcome importance filtering, <=7 outcome Cochrane cap
- Systematic Review mode (per-outcome only) vs Guideline mode (overall certainty, EtD, GPS)
- Weighted RoB 2 / ROBINS-I V2 (Phase 5B) + INSPECT-SR v1.1.2 sensitivity integration
- Both NRSI pathways (Traditional Low=2 vs ROBINS-I Integrated High=4 + Critical -3)
- Step 1-4 threshold-anchored certainty rating, OIS, large-sample exception, anti-double-counting
- Cochrane Ch. 14.1.5 / 15.5 conversions, MECIR C74/C75 footnote compiler & linter,
  Santesso Table 15.6.b informative statements, dual-reviewer reconciliation, and pre-finalization gate.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path
from .grade_stats import (
    DecisionThresholdSet,
    classify_magnitude_against_thresholds,
    compute_continuous_smd_backtransform,
    compute_dichotomous_absolute_effect,
    compute_ois_continuous,
    compute_ois_dichotomous,
    compute_stratified_dichotomous_effects,
    compute_time_to_event_absolute_effect,
    convert_or_to_rr,
    count_thresholds_crossed_by_ci,
    validate_no_deprecated_contextualization_labels,
)


CertaintyLabel = Literal["High", "Moderate", "Low", "Very Low"]
StudyDesignClass = Literal["rct", "observational"]
NRSIPathway = Literal["traditional", "robins_i_integrated"]
IndirectnessAnswer = Literal["Yes", "Probably yes", "Probably no", "No"]

_LEVEL_TO_LABEL: dict[int, CertaintyLabel] = {
    4: "High",
    3: "Moderate",
    2: "Low",
    1: "Very Low",
}

_LABEL_TO_LEVEL: dict[str, int] = {
    "high": 4,
    "moderate": 3,
    "low": 2,
    "very low": 1,
}

GRADE_CERTAINTY_SYMBOLS: dict[int, str] = {
    4: "⊕⊕⊕⊕",
    3: "⊕⊕⊕◯",
    2: "⊕⊕◯◯",
    1: "⊕◯◯◯",
}

GRADE_CERTAINTY_LETTERS: dict[int, str] = {
    4: "A",
    3: "B",
    2: "C",
    1: "D",
}


def classify_outcome_importance(score: int) -> Literal["Critical", "Important", "Limited"]:
    s = max(1, min(9, int(score)))
    if s >= 7:
        return "Critical"
    if s >= 4:
        return "Important"
    return "Limited"


# ---------------------------------------------------------------------------
# Structured GRADE Book 2026 & Cochrane Ch. 14 / 15 / 11 Models
# ---------------------------------------------------------------------------


class GRADEPicoHeader(BaseModel):
    """Structured PICO comparison header for Evidence Profiles and SoF tables."""

    comparison_title: str = "Intervention compared to Comparator"
    population: str = ""
    setting: str = ""
    intervention: str = "Intervention"
    comparator: str = "Comparator"
    timeframe: str = ""


class IndirectnessMatrix(BaseModel):
    """Cochrane Handbook Table 14.2.b structured indirectness matrix (+ baseline risk & NMA)."""

    population: IndirectnessAnswer = "Yes"
    intervention: IndirectnessAnswer = "Yes"
    comparator: IndirectnessAnswer = "Yes"
    direct_comparison: IndirectnessAnswer = "Yes"
    outcome_surrogate_timeframe: IndirectnessAnswer = "Yes"
    baseline_risk_uncertainty: Literal["Low", "Moderate", "High"] = "Low"
    nma_transitivity_concerns: bool = False
    nma_incoherence_p: Optional[float] = None
    notes: str = ""


class SubgroupCredibilityAssessment(BaseModel):
    """7-criterion subgroup credibility checklist (Sun et al. / GRADE Handbook 5.2.2.1)."""

    baseline_characteristic: bool = False
    within_study_comparison: bool = False
    chance_unlikely_p_interaction: bool = False
    a_priori_direction_confirmed: bool = False
    small_number_tested: bool = False
    consistent_across_studies_outcomes: bool = False
    external_biological_rationale: bool = False
    subgroup_variable: str = ""

    def score(self) -> int:
        return sum(
            [
                self.baseline_characteristic,
                self.within_study_comparison,
                self.chance_unlikely_p_interaction,
                self.a_priori_direction_confirmed,
                self.small_number_tested,
                self.consistent_across_studies_outcomes,
                self.external_biological_rationale,
            ]
        )

    def credibility_level(self) -> Literal["High", "Moderate", "Low"]:
        sc = self.score()
        if sc >= 5:
            return "High"
        if sc >= 3:
            return "Moderate"
        return "Low"


class GoodPracticeStatement(BaseModel):
    """GRADE Book 2026 Good Practice Statement (must meet 5 criteria; never GRADE-rated)."""

    statement_id: str = "GPS_1"
    statement_text: str
    rationale_category: Literal[
        "ethics_human_rights",
        "essential_principles",
        "well_established_evidence",
    ] = "essential_principles"
    rationale_text: str
    actionability: bool = True
    necessity: bool = True
    justifiability: bool = True
    efficiency: bool = True
    explicit_rationale: bool = True
    assigned_grade_certainty: Optional[str] = None


def validate_good_practice_statement(gps: GoodPracticeStatement) -> GoodPracticeStatement:
    """Enforce GRADE Book 2026 Ch. Good Practice Statements criteria and block GRADE certainty rating."""
    if gps.assigned_grade_certainty:
        raise ValueError(
            "GRADE certainty ratings are strictly prohibited on Good Practice Statements (GRADE Book 2026)."
        )
    missing: list[str] = []
    for crit in ("actionability", "necessity", "justifiability", "efficiency", "explicit_rationale"):
        if not getattr(gps, crit):
            missing.append(crit)
    if missing:
        raise ValueError(
            f"Good Practice Statement {gps.statement_id!r} fails mandatory GRADE Book 2026 criteria: {', '.join(missing)}."
        )
    if not (gps.statement_text or "").strip() or not (gps.rationale_text or "").strip():
        raise ValueError(f"Good Practice Statement {gps.statement_id!r} requires non-empty statement_text and rationale_text.")
    return gps


class EtDRecord(BaseModel):
    """Evidence-to-Decision (EtD) record permitted in Guideline mode only."""

    benefits_summary: str = ""
    harms_summary: str = ""
    certainty_of_evidence: str = ""
    values_uncertainty: str = ""
    resource_requirements: str = ""
    equity_impact: str = ""
    acceptability: str = ""
    feasibility: str = ""
    recommendation_direction: Literal["for", "against", "research_only", "none"] = "for"
    recommendation_strength: Literal["strong", "conditional", "weak"] = "conditional"
    justification: str = ""


class GRADEDomainJudgment(BaseModel):
    domain: str
    adjustment: int = 0  # -3, -2, -1, 0, +1, +2
    rating: str = "Not serious"
    reason: str = ""


class GRADEOutcomeInput(BaseModel):
    """Locked outcome-level quantitative & appraisal inputs for GRADE rating."""

    outcome: str
    study_design: StudyDesignClass = "rct"
    num_studies: int = 1
    total_participants: int = 0
    optimal_information_size: Optional[int] = None
    study_ids: list[str] = Field(default_factory=list)
    effect_measure: str = "OR"  # RR, OR, HR, MD, SMD, RD
    effect_estimate: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    null_value: Optional[float] = None
    minimal_important_difference: Optional[float] = None
    i2_percent: Optional[float] = None
    inconsistent_directions: bool = False
    indirectness_concerns: int = 0  # 0=none, 1=serious, 2=very serious
    indirectness_notes: str = ""
    egger_p_value: Optional[float] = None
    funnel_asymmetry_suspected: bool = False
    dose_response_gradient: bool = False
    plausible_confounding_reduces_effect: bool = False
    sensitivity_excludes_change_conclusion: Optional[bool] = None
    rob_ratings_override: list[str] = Field(default_factory=list)
    inspect_statuses_override: list[str] = Field(default_factory=list)
    # Phase 5C GRADE Book 2026 & Cochrane Ch. 14/15/11/24 extensions
    importance_score: int = 8  # 1-9: 7-9 Critical, 4-6 Important, 1-3 Limited
    outcome_category: Literal["desirable", "undesirable", "burden"] = "desirable"
    timeframe: str = ""
    no_data_available: bool = False
    zero_event: bool = False
    nrsi_pathway: NRSIPathway = "traditional"
    nrsi_mitigation_rationale: str = ""
    decision_thresholds: Optional[DecisionThresholdSet] = None
    assumed_control_risk: Optional[float] = None
    acr_source: str = ""
    acr_display_unit: Literal["per_1000", "percent"] = "per_1000"
    acr_strata: list[dict[str, Any]] = Field(default_factory=list)
    median_control_survival: Optional[float] = None
    acr_efs: Optional[float] = None
    smd_reference_sd: Optional[float] = None
    outcome_sd_reference: Optional[float] = None
    scale_min: Optional[float] = None
    scale_max: Optional[float] = None
    lower_is_better: bool = True
    narrative_summary: str = ""
    study_weights: list[float] = Field(default_factory=list)
    rob_tool: Optional[str] = None
    total_events: Optional[int] = None
    chi2_p_value: Optional[float] = None
    tau2: Optional[float] = None
    poor_ci_overlap: bool = False
    subgroup_credibility: Optional[SubgroupCredibilityAssessment] = None
    indirectness_matrix: Optional[IndirectnessMatrix] = None
    random_effects_model: bool = False
    publication_bias_concerns: int = 0  # optional 0, -1, or 2 (maps to -2)
    publication_bias_notes: str = ""
    holistic_override_certainty: Optional[CertaintyLabel] = None
    holistic_override_justification: str = ""
    deduplicate_double_counting: bool = False
    inspect_sensitivity_mode: Literal["strict_primary", "inclusive_primary"] = "strict_primary"
    intervention_name: str = "Intervention"
    comparator_name: str = "Comparator"


class GRADEOutcomeProfile(BaseModel):
    outcome: str
    study_design: StudyDesignClass
    num_studies: int
    total_participants: int
    effect_summary: str
    i2_percent: Optional[float] = None
    starting_score: int
    starting_certainty: CertaintyLabel
    downgrades: dict[str, GRADEDomainJudgment]
    upgrades: dict[str, GRADEDomainJudgment]
    final_score: int
    certainty: CertaintyLabel
    inspect_sr_quarantined_studies: list[str] = Field(default_factory=list)
    inspect_sr_concern_studies: list[str] = Field(default_factory=list)
    robins_i_critical_excluded_studies: list[str] = Field(default_factory=list)
    sof_footnote: str = ""
    human_verified: bool = False
    human_override: str = ""
    # Phase 5C GRADE Book 2026 & SoF extensions
    importance_score: int = 8
    importance_class: Literal["Critical", "Important", "Limited"] = "Critical"
    outcome_category: Literal["desirable", "undesirable", "burden"] = "desirable"
    timeframe: str = ""
    no_data_available: bool = False
    zero_event: bool = False
    certainty_symbol: str = "⊕⊕⊕⊕"
    certainty_letter: str = "A"
    nrsi_pathway: NRSIPathway = "traditional"
    decision_thresholds: Optional[DecisionThresholdSet] = None
    target_of_certainty_range: str = ""
    effect_measure: str = "OR"
    effect_estimate: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    absolute_effects: list[dict[str, Any]] = Field(default_factory=list)
    time_to_event_summary: Optional[dict[str, Any]] = None
    continuous_backtransform: Optional[dict[str, Any]] = None
    narrative_summary: str = ""
    indirectness_matrix: Optional[IndirectnessMatrix] = None
    ois_result: dict[str, Any] = Field(default_factory=dict)
    double_counting_warnings: list[str] = Field(default_factory=list)
    informative_statement: str = ""
    plain_language_summary: str = ""
    footnote_letters: list[str] = Field(default_factory=list)
    domain_justifications: dict[str, str] = Field(default_factory=dict)
    holistic_override_justification: str = ""
    rob_weighted_summary: dict[str, Any] = Field(default_factory=dict)
    inspect_sr_sensitivity_mode: str = "strict_primary"


class GRADESummaryOfFindingsTable(BaseModel):
    """Complete comparison-level GRADE Summary of Findings + Evidence Profile container."""

    mode: Literal["systematic_review", "guideline"] = "systematic_review"
    pico: GRADEPicoHeader
    outcomes: list[GRADEOutcomeProfile] = Field(default_factory=list)
    excluded_limited_importance_outcomes: list[str] = Field(default_factory=list)
    overall_certainty_across_outcomes: Optional[CertaintyLabel] = None
    overall_certainty_exception: Optional[Literal["not_relevant", "not_necessary"]] = None
    overall_certainty_exception_justification: str = ""
    etd: Optional[EtDRecord] = None
    good_practice_statements: list[GoodPracticeStatement] = Field(default_factory=list)
    compiled_footnotes: dict[str, str] = Field(default_factory=dict)
    footnote_lint_issues: list[dict[str, str]] = Field(default_factory=list)


def _infer_null_value(effect_measure: str, explicit_null: Optional[float]) -> float:
    if explicit_null is not None:
        return float(explicit_null)
    if (effect_measure or "").strip().upper() in {"RR", "OR", "HR", "IRR"}:
        return 1.0
    return 0.0


def load_locked_rob_ratings(
    meta_dir: Optional[Path | str],
    outcome: str,
    study_ids: Sequence[str] = (),
) -> list[str]:
    """Read aggregated outcome-level Risk of Bias ratings from locked Stage 2 ``meta/*.json``."""
    records, _ = load_locked_rob_weighted_records(meta_dir, outcome, study_ids)
    return [r["rating"] for r in records]


def load_locked_rob_weighted_records(
    meta_dir: Optional[Path | str],
    outcome: str,
    study_ids: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read RoB 2 / ROBINS-I V2 / JBI-NOS records with weights + Phase 5B weighted summaries."""
    if meta_dir is None:
        return [], {}
    mdir = Path(meta_dir)
    if not mdir.is_dir():
        return [], {}

    target_out = (outcome or "").strip().lower()
    target_studies = {s.strip() for s in study_ids if s.strip()}
    records: list[dict[str, Any]] = []
    weighted_summaries: dict[str, Any] = {}

    for fname, tlabel in (
        ("rob2_results.json", "rob2"),
        ("robins_i_results.json", "robins_i"),
        ("jbi_nos_results.json", "jbi_nos"),
    ):
        fpath = mdir / fname
        if not fpath.is_file():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8-sig"))
        matched_raw: list[dict[str, Any]] = []
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("study_id") or "")
            item_out = str(item.get("outcome") or "").strip().lower()
            if target_studies and sid not in target_studies:
                continue
            if target_out and item_out and item_out not in {target_out, "primary outcome", "all"}:
                continue
            override = str(item.get("human_override") or "").strip()
            rating = override if override else str(item.get("assessor_overall") or item.get("overall_rating") or "")
            if rating:
                w = float(item.get("weight") or 1.0)
                records.append({"study_id": sid, "rating": rating, "weight": w, "tool": tlabel})
                matched_raw.append(item)

        if matched_raw and all(isinstance(m.get("domains"), dict) and m.get("domains") for m in matched_raw):
            try:
                if tlabel == "rob2":
                    from meddraft_ai.appraisal.rob2 import RoB2Result, compute_rob2_weighted_summary

                    typed = [RoB2Result.model_validate(m) for m in matched_raw]
                    weighted_summaries["rob2"] = compute_rob2_weighted_summary(typed)
                elif tlabel == "robins_i":
                    from meddraft_ai.appraisal.robins_i import RobinsIResult, compute_robins_i_weighted_summary

                    typed_ri = [RobinsIResult.model_validate(m) for m in matched_raw]
                    weighted_summaries["robins_i"] = compute_robins_i_weighted_summary(typed_ri)
            except Exception:
                pass
    return records, weighted_summaries


def load_robins_i_critical_studies(
    meta_dir: Optional[Path | str],
    outcome: str,
    study_ids: Sequence[str] = (),
) -> list[str]:
    """Return study IDs rated ``Critical`` in ``robins_i_results.json`` for synthesis exclusion/sensitivity."""
    if meta_dir is None:
        return []
    fpath = Path(meta_dir) / "robins_i_results.json"
    if not fpath.is_file():
        return []

    target_out = (outcome or "").strip().lower()
    target_studies = {s.strip() for s in study_ids if s.strip()}
    data = json.loads(fpath.read_text(encoding="utf-8-sig"))
    critical_ids: list[str] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("study_id") or "").strip()
        item_out = str(item.get("outcome") or "").strip().lower()
        if target_studies and sid not in target_studies:
            continue
        if target_out and item_out and item_out not in {target_out, "primary outcome", "all"}:
            continue
        override = str(item.get("human_override") or "").strip()
        rating = (override or str(item.get("assessor_overall") or item.get("overall_rating") or "")).strip().lower()
        if rating == "critical" or bool(item.get("early_critical_stop")):
            if sid and sid not in critical_ids:
                critical_ids.append(sid)
    return critical_ids


def load_inspect_sr_statuses(
    meta_dir: Optional[Path | str],
    study_ids: Sequence[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(all_statuses, quarantined_study_ids, concern_study_ids)`` from ``inspect_sr_results.json``."""
    if meta_dir is None:
        return [], [], []
    fpath = Path(meta_dir) / "inspect_sr_results.json"
    if not fpath.is_file():
        return [], [], []

    target_studies = {s.strip() for s in study_ids if s.strip()}
    data = json.loads(fpath.read_text(encoding="utf-8-sig"))
    statuses: list[str] = []
    quarantined: list[str] = []
    concerned: list[str] = []

    _v112_map = {
        "NO CONCERNS": "PASS",
        "SOME CONCERNS": "CONCERN",
        "SERIOUS CONCERNS": "QUARANTINE",
    }

    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("study_id") or "")
        if target_studies and sid not in target_studies:
            continue
        override = str(item.get("human_override") or "").strip().upper()
        raw_st = (
            override
            or str(item.get("overall_judgement") or "").strip().upper()
            or str(item.get("status") or "").strip().upper()
        )
        st = _v112_map.get(raw_st, raw_st)
        if not st:
            continue
        statuses.append(st)
        if st == "QUARANTINE" or item.get("exclude_in_primary_sensitivity"):
            quarantined.append(sid)
        elif st == "CONCERN" or item.get("exclude_in_sensitivity_analysis"):
            concerned.append(sid)
    return statuses, quarantined, concerned


def score_grade_risk_of_bias(
    rob_ratings: Sequence[str],
    inspect_statuses: Sequence[str],
    *,
    sensitivity_excludes_change_conclusion: Optional[bool] = None,
    critical_excluded_studies: Sequence[str] = (),
    study_weights: Sequence[float] = (),
    rob_tool: Optional[str] = None,
    nrsi_pathway: NRSIPathway = "traditional",
    nrsi_mitigation_rationale: str = "",
) -> GRADEDomainJudgment:
    """Weighted Cochrane Table 14.2.a aggregation of RoB 2 / ROBINS-I V2 + INSPECT-SR status."""
    high_terms = {"high", "critical", "serious", "high risk of bias (low quality)", "poor"}
    mod_terms = {"some concerns", "moderate", "moderate risk of bias (moderate quality)", "fair"}
    low_terms = {
        "low",
        "low risk of bias",
        "low risk of bias (except for concerns about uncontrolled confounding)",
        "low risk of bias except for concerns about uncontrolled confounding",
    }

    total = len(rob_ratings)
    weights = (
        [max(0.0, float(w)) for w in study_weights]
        if len(study_weights) == total and total > 0
        else [1.0] * total
    )
    total_w = sum(weights)

    high_cnt = 0
    mod_cnt = 0
    crit_cnt = 0
    high_w = 0.0
    mod_w = 0.0
    crit_w = 0.0
    for r, w in zip(rob_ratings, weights):
        rl = r.strip().lower()
        if rl in low_terms or rl.startswith("low risk of bias"):
            continue
        if rl in high_terms:
            high_cnt += 1
            high_w += w
            if rl == "critical":
                crit_cnt += 1
                crit_w += w
        elif rl in mod_terms:
            mod_cnt += 1
            mod_w += w

    v112_map = {"no concerns": "PASS", "some concerns": "CONCERN", "serious concerns": "QUARANTINE"}
    norm_inspect = [v112_map.get(s.strip().lower(), s.strip().upper()) for s in inspect_statuses]
    q_cnt = sum(1 for s in norm_inspect if s == "QUARANTINE")
    c_cnt = sum(1 for s in norm_inspect if s == "CONCERN")

    adj = 0
    reasons: list[str] = []
    is_robins = (rob_tool or "").strip().lower().replace("-", "_") == "robins_i"

    if total > 0 and total_w > 0:
        high_prop = high_w / total_w
        concern_prop = (high_w + mod_w) / total_w
        crit_prop = crit_w / total_w
        if (is_robins or nrsi_pathway == "robins_i_integrated") and (crit_prop >= 0.5 or (crit_cnt > 0 and nrsi_pathway == "robins_i_integrated" and high_prop >= 0.5)):
            adj = -3
            reasons.append(
                f"ROBINS-I Critical risk of bias dominates weighted information ({crit_cnt}/{total} studies; {crit_prop * 100:.1f}% weight)."
            )
        elif high_prop >= 0.5:
            adj = -2
            reasons.append(f"{high_cnt}/{total} included studies ({high_prop * 100:.1f}% weight) rated High/Serious/Critical risk of bias.")
        elif high_cnt >= 1 or concern_prop >= 0.5:
            adj = -1
            reasons.append(f"{high_cnt} High/Serious and {mod_cnt} Moderate/Some-concerns studies among {total} ({concern_prop * 100:.1f}% weighted concern).")

    if nrsi_pathway == "robins_i_integrated":
        if crit_cnt > 0 or critical_excluded_studies:
            adj = min(adj, -3)
        elif not (nrsi_mitigation_rationale or "").strip() and adj > -2:
            adj = -2
            reasons.append(
                "NRSI assessed under ROBINS-I integrated pathway (starting High=4): standard 2-level confounding/selection "
                "limitation downgrade applied (no mitigation rationale provided to downgrade <2 levels)."
            )
        elif (nrsi_mitigation_rationale or "").strip():
            reasons.append(f"ROBINS-I NRSI confounding mitigation noted: {nrsi_mitigation_rationale.strip()}")

    if critical_excluded_studies or crit_cnt > 0:
        crit_ids_str = ", ".join(critical_excluded_studies)
        suffix = f" ({crit_ids_str})" if crit_ids_str else ""
        reasons.append(
            f"ROBINS-I V2 rated Critical risk of bias{suffix}; flagged for exclusion from primary synthesis / sensitivity analyses."
        )

    if sensitivity_excludes_change_conclusion:
        adj = min(adj - 1, -2) if adj == -1 else (adj - 1 if adj == 0 else adj)
        reasons.append("INSPECT-SR sensitivity exclusion of trustworthiness-flagged studies alters the conclusion.")
    elif q_cnt > 0:
        if adj == 0:
            adj = -1
        elif q_cnt >= max(1, (len(norm_inspect) + 1) // 2):
            adj = max(-2, adj - 1)
        reasons.append(f"INSPECT-SR flagged {q_cnt} Serious-concerns/QUARANTINE study(ies).")
    elif c_cnt > 0 and c_cnt >= max(2, len(norm_inspect) // 2) and adj == 0:
        adj = -1
        reasons.append(f"INSPECT-SR flagged {c_cnt} Some-concerns/CONCERN study(ies) without sensitivity confirmation.")

    min_floor = -3 if (is_robins or nrsi_pathway == "robins_i_integrated" or crit_cnt > 0) else -2
    adj = max(min_floor, min(0, adj))
    rating_lbl = {
        0: "Not serious",
        -1: "Serious",
        -2: "Very serious",
        -3: "Extremely serious",
    }[adj]
    return GRADEDomainJudgment(
        domain="risk_of_bias",
        adjustment=adj,
        rating=rating_lbl,
        reason=" ".join(reasons) or "Low risk of bias and clean INSPECT-SR status across contributing studies.",
    )


def score_grade_inconsistency(
    i2_percent: Optional[float],
    *,
    num_studies: int,
    inconsistent_directions: bool = False,
    chi2_p_value: Optional[float] = None,
    tau2: Optional[float] = None,
    poor_ci_overlap: bool = False,
    subgroup_credibility: Optional[SubgroupCredibilityAssessment] = None,
) -> GRADEDomainJudgment:
    """Score GRADE Inconsistency (single study = 'None', never 'Not applicable' per Cochrane Table 14.2)."""
    if num_studies <= 1:
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=0,
            rating="None",
            reason="Single-study evidence base (none; inconsistency cannot be evaluated across a single study).",
        )
    i2 = float(i2_percent) if i2_percent is not None else 0.0
    sub_note = ""
    if subgroup_credibility is not None:
        lvl = subgroup_credibility.credibility_level()
        sub_note = f" Subgroup analysis ({subgroup_credibility.subgroup_variable or 'prespecified'}) credibility={lvl} ({subgroup_credibility.score()}/7)."
        if lvl == "High":
            return GRADEDomainJudgment(
                domain="inconsistency",
                adjustment=0,
                rating="Not serious",
                reason=f"Heterogeneity (I^2={i2:.1f}%) plausibly explained by high-credibility subgroup analysis.{sub_note}",
            )

    chi_txt = f", Chi^2 p={chi2_p_value:.3f}" if chi2_p_value is not None else ""
    tau_txt = f", Tau^2={tau2:.3f}" if tau2 is not None else ""
    stat_sig_het = chi2_p_value is not None and chi2_p_value < 0.10

    if i2 >= 75.0 and (inconsistent_directions or poor_ci_overlap):
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=-2,
            rating="Very serious",
            reason=f"Considerable unexplained heterogeneity (I^2={i2:.1f}%{chi_txt}{tau_txt}) with conflicting directions / non-overlapping CIs.{sub_note}",
        )
    if i2 >= 75.0 or (i2 >= 50.0 and (inconsistent_directions or poor_ci_overlap or stat_sig_het)) or (inconsistent_directions and poor_ci_overlap):
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=-1,
            rating="Serious",
            reason=f"Substantial unexplained heterogeneity (I^2={i2:.1f}%{chi_txt}{tau_txt}).{sub_note}",
        )
    return GRADEDomainJudgment(
        domain="inconsistency",
        adjustment=0,
        rating="Not serious",
        reason=f"Heterogeneity might not be important (I^2={i2:.1f}%{chi_txt}{tau_txt}).{sub_note}",
    )


def score_grade_indirectness(
    concerns_level: int,
    notes: str = "",
    *,
    matrix: Optional[IndirectnessMatrix] = None,
) -> GRADEDomainJudgment:
    """Evaluate indirectness via Cochrane Table 14.2.b matrix (or explicit 0/1/2 level)."""
    if matrix is None:
        lvl = max(0, min(2, int(concerns_level)))
        rating_lbl = "Not serious" if lvl == 0 else ("Serious" if lvl == 1 else "Very serious")
        return GRADEDomainJudgment(
            domain="indirectness",
            adjustment=-lvl,
            rating=rating_lbl,
            reason=notes or ("Direct PICO applicability." if lvl == 0 else "PICO indirectness concern noted."),
        )

    dims = {
        "Population": matrix.population,
        "Intervention": matrix.intervention,
        "Comparator": matrix.comparator,
        "Direct comparison": matrix.direct_comparison,
        "Outcome/timeframe": matrix.outcome_surrogate_timeframe,
    }
    no_cnt = sum(1 for v in dims.values() if v == "No")
    pno_cnt = sum(1 for v in dims.values() if v == "Probably no")
    flags = [f"{k}={v}" for k, v in dims.items() if v in {"Probably no", "No"}]

    lvl = 0
    if no_cnt >= 2 or (no_cnt >= 1 and pno_cnt >= 1):
        lvl = 2
    elif no_cnt == 1 or pno_cnt >= 1:
        lvl = 1

    if matrix.baseline_risk_uncertainty == "High":
        lvl = max(lvl, 1)
        flags.append("baseline_risk_uncertainty=High")
    elif matrix.baseline_risk_uncertainty == "Moderate":
        flags.append("baseline_risk_uncertainty=Moderate")

    if matrix.nma_transitivity_concerns or (matrix.nma_incoherence_p is not None and matrix.nma_incoherence_p < 0.05):
        lvl = min(2, max(lvl, 1))
        if matrix.nma_transitivity_concerns:
            flags.append("NMA transitivity concern")
        if matrix.nma_incoherence_p is not None and matrix.nma_incoherence_p < 0.05:
            flags.append(f"NMA incoherence p={matrix.nma_incoherence_p:.3f}")

    lvl = max(lvl, max(0, min(2, int(concerns_level))))
    rating_lbl = "Not serious" if lvl == 0 else ("Serious" if lvl == 1 else "Very serious")
    detail = matrix.notes or notes or ("Direct PICO applicability across Cochrane Table 14.2.b domains." if not flags else f"Indirectness identified in: {', '.join(flags)}.")
    return GRADEDomainJudgment(
        domain="indirectness",
        adjustment=-lvl,
        rating=rating_lbl,
        reason=detail,
    )


def score_grade_imprecision(outcome: GRADEOutcomeInput) -> GRADEDomainJudgment:
    """Score GRADE Imprecision using Guidance 42 decision thresholds, OIS, or default fallback."""
    adj = 0
    reasons: list[str] = []
    null_val = _infer_null_value(outcome.effect_measure, outcome.null_value)
    measure = (outcome.effect_measure or "").strip().upper()

    # Compute OIS automatically when sufficient parameters exist and not explicitly overridden
    ois_target = outcome.optimal_information_size
    if ois_target is None and measure in {"RR", "OR"} and outcome.assumed_control_risk and (0.0 < outcome.assumed_control_risk < 1.0):
        ois_target = compute_ois_dichotomous(outcome.assumed_control_risk)["ois_total_participants"]
    elif ois_target is None and measure in {"MD", "SMD"} and outcome.outcome_sd_reference and outcome.minimal_important_difference:
        ois_target = compute_ois_continuous(outcome.outcome_sd_reference, outcome.minimal_important_difference)["ois_total_participants"]

    # Path A: Step 1-2 Threshold-Anchored Imprecision (GRADE Book 2026 / Guidance 42)
    if outcome.decision_thresholds is not None and outcome.ci_lower is not None and outcome.ci_upper is not None:
        thresh = outcome.decision_thresholds
        abs_lo = abs_hi = None
        if measure in {"RR", "OR"} and outcome.assumed_control_risk and (0.0 < outcome.assumed_control_risk < 1.0):
            abs_res = compute_dichotomous_absolute_effect(
                effect_measure="OR" if measure == "OR" else "RR",
                estimate=outcome.effect_estimate,
                ci_lower=outcome.ci_lower,
                ci_upper=outcome.ci_upper,
                acr=outcome.assumed_control_risk,
            )
            abs_lo, abs_hi = abs_res.ard_ci_lower, abs_res.ard_ci_upper
        elif measure in {"MD", "RD", "SMD"}:
            abs_lo, abs_hi = float(outcome.ci_lower), float(outcome.ci_upper)
            if measure == "SMD" and outcome.smd_reference_sd:
                abs_lo *= float(outcome.smd_reference_sd)
                abs_hi *= float(outcome.smd_reference_sd)

        if abs_lo is not None and abs_hi is not None:
            crossed_cnt, spans_both = count_thresholds_crossed_by_ci(abs_lo, abs_hi, thresh)
            large_sample_exception = (outcome.total_participants >= 2000) and (crossed_cnt == 0) and (not spans_both)
            if large_sample_exception:
                reasons.append(
                    f"Large-sample exception applied (N={outcome.total_participants} >= 2000 with narrow absolute CI "
                    f"[{abs_lo:.4f}, {abs_hi:.4f}] crossing 0 thresholds)."
                )
            elif crossed_cnt >= 2 or spans_both:
                adj = -2
                reasons.append(
                    f"Absolute 95% CI [{abs_lo:.4f}, {abs_hi:.4f}] crosses {crossed_cnt} decision threshold(s)"
                    + (" and spans appreciable benefit and harm." if spans_both else ".")
                )
            elif crossed_cnt == 1:
                adj = -1
                reasons.append(f"Absolute 95% CI [{abs_lo:.4f}, {abs_hi:.4f}] crosses 1 decision threshold.")

            if ois_target and outcome.total_participants > 0 and outcome.total_participants < ois_target and not large_sample_exception:
                if adj == 0:
                    adj = -1
                reasons.append(f"Total participants (n={outcome.total_participants}) falls short of OIS ({ois_target}).")

            adj = max(-2, min(0, adj))
            rating_lbl = "Not serious" if adj == 0 else ("Serious" if adj == -1 else "Very serious")
            return GRADEDomainJudgment(
                domain="imprecision",
                adjustment=adj,
                rating=rating_lbl,
                reason=" ".join(reasons) or f"Absolute 95% CI falls entirely within one threshold range ({thresh.timeframe}).",
            )

    # Path B: Standard OIS + CI evaluation (and Phase 3 backward-compatible behavior)
    crosses_null = False
    if outcome.ci_lower is not None and outcome.ci_upper is not None:
        lo, hi = min(outcome.ci_lower, outcome.ci_upper), max(outcome.ci_lower, outcome.ci_upper)
        if lo <= null_val <= hi:
            crosses_null = True
            if null_val == 1.0 and outcome.decision_thresholds is None and outcome.minimal_important_difference is None:
                # Default threshold fallback: RR < 0.75 or RR > 1.25 when CI crosses null
                fails_default = (lo < 0.75) or (hi > 1.25)
                if fails_default or (not ois_target) or (outcome.total_participants < ois_target):
                    adj -= 1
                    reasons.append(
                        f"95% CI [{lo}, {hi}] includes no effect ({null_val}) and fails to exclude appreciable benefit or harm (0.75–1.25)."
                    )
            else:
                adj -= 1
                reasons.append(f"95% CI [{lo}, {hi}] includes no effect ({null_val}).")

        if null_val == 1.0 and lo > 0 and (hi / lo) >= 4.0:
            adj -= 1
            reasons.append(f"Very wide ratio confidence interval (upper/lower = {hi / lo:.2f}).")
        elif outcome.minimal_important_difference is not None and (hi - lo) >= 2.0 * abs(outcome.minimal_important_difference):
            adj -= 1
            reasons.append("Confidence interval spans beyond both clinically important benefit and harm thresholds.")

    large_sample_ok = outcome.total_participants >= 2000 and not crosses_null
    if ois_target and outcome.total_participants > 0:
        if outcome.total_participants < ois_target and not large_sample_ok:
            if not crosses_null or outcome.total_participants < 0.5 * ois_target:
                adj -= 1
            reasons.append(
                f"Total sample size ({outcome.total_participants}) falls short of OIS ({ois_target})."
            )
    elif outcome.total_participants > 0 and outcome.total_participants < 100 and adj == 0:
        adj -= 1
        reasons.append(f"Small total sample size (n={outcome.total_participants}).")
    elif measure in {"MD", "SMD"} and 0 < outcome.total_participants < 400 and adj == 0:
        reasons.append(f"Continuous outcome sample size (n={outcome.total_participants}) below 400-participant rule of thumb.")

    adj = max(-2, min(0, adj))
    rating_lbl = "Not serious" if adj == 0 else ("Serious" if adj == -1 else "Very serious")
    return GRADEDomainJudgment(
        domain="imprecision",
        adjustment=adj,
        rating=rating_lbl,
        reason=" ".join(reasons) or "Confidence intervals exclude null and sample size / OIS is adequate.",
    )


def score_grade_publication_bias(outcome: GRADEOutcomeInput) -> GRADEDomainJudgment:
    notes: list[str] = []
    if outcome.num_studies < 10 and (outcome.egger_p_value is not None or outcome.funnel_asymmetry_suspected):
        notes.append(f"Funnel plot / Egger test interpreted cautiously because k={outcome.num_studies} (<10 studies required for adequate power).")

    if outcome.publication_bias_concerns >= 2:
        return GRADEDomainJudgment(
            domain="publication_bias",
            adjustment=-2,
            rating="Strongly suspected",
            reason=outcome.publication_bias_notes or "Strong empirical evidence of missing syntheses / non-dissemination.",
        )

    if outcome.publication_bias_concerns == 1 or outcome.funnel_asymmetry_suspected or (
        outcome.egger_p_value is not None and outcome.egger_p_value < 0.10
    ):
        reason = outcome.publication_bias_notes or "Suspected dissemination / publication bias"
        if outcome.egger_p_value is not None:
            reason += f" (Egger's test p={outcome.egger_p_value:.3f})"
        return GRADEDomainJudgment(
            domain="publication_bias",
            adjustment=-1,
            rating="Suspected",
            reason=(reason + ". " + " ".join(notes)).strip(),
        )
    return GRADEDomainJudgment(
        domain="publication_bias",
        adjustment=0,
        rating="Undetected",
        reason=(outcome.publication_bias_notes or "No strong evidence of dissemination bias detected.")
        + (f" (Funnel plot asymmetry tests not performed because k={outcome.num_studies} < 10.)" if outcome.num_studies < 10 else ""),
    )


def score_grade_observational_upgrades(
    outcome: GRADEOutcomeInput,
    *,
    has_any_downgrade: bool,
    imprecision_downgraded: bool = False,
) -> dict[str, GRADEDomainJudgment]:
    """Evaluate 3 GRADE observational upgrade domains (+1/+2) strictly after downgrading."""
    upgrades: dict[str, GRADEDomainJudgment] = {
        "large_magnitude": GRADEDomainJudgment(domain="large_magnitude", adjustment=0, rating="None"),
        "dose_response": GRADEDomainJudgment(domain="dose_response", adjustment=0, rating="None"),
        "plausible_confounding": GRADEDomainJudgment(domain="plausible_confounding", adjustment=0, rating="None"),
    }
    if outcome.study_design != "observational" or has_any_downgrade or imprecision_downgraded:
        return upgrades

    measure = (outcome.effect_measure or "").strip().upper()
    est = outcome.effect_estimate
    rr_for_upgrade = est
    or_converted_note = ""
    if measure == "OR" and est is not None and outcome.assumed_control_risk and (0.0 < outcome.assumed_control_risk < 1.0):
        rr_for_upgrade = convert_or_to_rr(est, outcome.assumed_control_risk)
        or_converted_note = f" (OR {est:.2f} converted to RR={rr_for_upgrade:.2f} at ACR={outcome.assumed_control_risk:.3f})"

    if measure in {"RR", "OR", "HR", "IRR"} and rr_for_upgrade is not None and rr_for_upgrade > 0:
        ci_clear = True
        if outcome.ci_lower is not None and outcome.ci_upper is not None:
            ci_clear = not (min(outcome.ci_lower, outcome.ci_upper) <= 1.0 <= max(outcome.ci_lower, outcome.ci_upper))
        if ci_clear and (rr_for_upgrade >= 5.0 or rr_for_upgrade <= 0.2):
            upgrades["large_magnitude"] = GRADEDomainJudgment(
                domain="large_magnitude",
                adjustment=2,
                rating="Very large (+2)",
                reason=f"Very large magnitude of effect (RR={rr_for_upgrade:.2f}{or_converted_note}) without serious bias or imprecision.",
            )
        elif ci_clear and (rr_for_upgrade >= 2.0 or rr_for_upgrade <= 0.5):
            upgrades["large_magnitude"] = GRADEDomainJudgment(
                domain="large_magnitude",
                adjustment=1,
                rating="Large (+1)",
                reason=f"Large magnitude of effect (RR={rr_for_upgrade:.2f}{or_converted_note}).",
            )

    if outcome.dose_response_gradient:
        upgrades["dose_response"] = GRADEDomainJudgment(
            domain="dose_response",
            adjustment=1,
            rating="Present (+1)",
            reason="Consistent dose-response gradient demonstrated across exposure/intervention levels.",
        )

    if outcome.plausible_confounding_reduces_effect:
        upgrades["plausible_confounding"] = GRADEDomainJudgment(
            domain="plausible_confounding",
            adjustment=1,
            rating="Present (+1)",
            reason="All plausible residual confounders would reduce a demonstrated effect or suggest a spurious effect when null.",
        )

    return upgrades


def check_grade_double_counting(
    outcome: GRADEOutcomeInput,
    downgrades: dict[str, GRADEDomainJudgment],
    upgrades: dict[str, GRADEDomainJudgment],
) -> list[str]:
    """Detect random-effects Inconsistency+Imprecision and Dose-response+Large-effect overlaps."""
    warnings: list[str] = []
    if (
        outcome.random_effects_model
        and downgrades["inconsistency"].adjustment < 0
        and downgrades["imprecision"].adjustment < 0
    ):
        warnings.append(
            "Potential double-counting warning: under a random-effects meta-analysis, heterogeneity widens the pooled 95% CI; "
            "verify whether downgrading BOTH Inconsistency and Imprecision counts the same variance twice."
        )
    if upgrades["large_magnitude"].adjustment > 0 and upgrades["dose_response"].adjustment > 0:
        warnings.append(
            "Potential double-upgrading warning: Dose-response gradient and Large magnitude at extreme categories often reflect "
            "the same underlying signal (GRADE Book 2026)."
        )
    return warnings


def _compute_target_range_label(
    outcome_input: GRADEOutcomeInput,
    abs_effects: list[dict[str, Any]],
) -> str:
    thresh = outcome_input.decision_thresholds
    if thresh is None:
        return ""
    pt_val: Optional[float] = None
    if abs_effects and abs_effects[0].get("ard") is not None:
        pt_val = float(abs_effects[0]["ard"])
    elif (outcome_input.effect_measure or "").strip().upper() in {"MD", "RD", "SMD"} and outcome_input.effect_estimate is not None:
        pt_val = float(outcome_input.effect_estimate)
        if outcome_input.effect_measure.upper() == "SMD" and outcome_input.smd_reference_sd:
            pt_val *= float(outcome_input.smd_reference_sd)
    if pt_val is None:
        return ""
    mag = classify_magnitude_against_thresholds(pt_val, thresh)
    if mag == "trivial":
        return f"Trivial / little to no effect (|eff| < {thresh.trivial_small:g} over {thresh.timeframe})"
    direction = "harm" if ((pt_val > 0 and outcome_input.lower_is_better) or (pt_val < 0 and not outcome_input.lower_is_better)) else "benefit"
    return f"{mag.title()} {direction} threshold band ({thresh.timeframe})"


def generate_santesso_statement(
    profile: GRADEOutcomeProfile,
    *,
    intervention: str = "Intervention",
    comparator: str = "Comparator",
) -> tuple[str, str]:
    """Generate Cochrane Ch. 15.6 / Santesso et al. Table 15.6.b informative statement & PLS sentence."""
    if profile.no_data_available:
        stmt = f"No studies reported data for {profile.outcome}; the effect of {intervention} compared with {comparator} is unknown."
        return stmt, stmt
    if profile.zero_event:
        stmt = f"No events occurred for {profile.outcome}; the effect of {intervention} compared with {comparator} is not estimable."
        return stmt, stmt

    mag = "effect"
    if profile.target_of_certainty_range:
        low_tr = profile.target_of_certainty_range.lower()
        if "trivial" in low_tr or "little to no" in low_tr:
            mag = "little to no difference in"
        elif "large" in low_tr:
            mag = "a large change in"
        elif "moderate" in low_tr:
            mag = "a moderate change in"
        elif "small" in low_tr:
            mag = "a slight change in"
    elif profile.effect_estimate is not None and profile.effect_measure.upper() in {"RR", "OR", "HR"} and profile.ci_lower is not None and profile.ci_upper is not None:
        lo, hi = min(profile.ci_lower, profile.ci_upper), max(profile.ci_lower, profile.ci_upper)
        if lo <= 1.0 <= hi:
            mag = "little to no difference in"
        elif profile.effect_estimate < 1.0:
            mag = "a reduction in"
        else:
            mag = "an increase in"
    elif profile.effect_estimate is not None and profile.effect_measure.upper() in {"MD", "RD", "SMD"}:
        if profile.ci_lower is not None and profile.ci_upper is not None and min(profile.ci_lower, profile.ci_upper) <= 0.0 <= max(profile.ci_lower, profile.ci_upper):
            mag = "little to no difference in"
        elif profile.effect_estimate < 0:
            mag = "a reduction in"
        else:
            mag = "an increase in"

    cert = profile.certainty
    out_l = profile.outcome
    if cert == "High":
        sof_c = f"{intervention} results in {mag} {out_l}."
    elif cert == "Moderate":
        sof_c = f"{intervention} probably results in {mag} {out_l}."
    elif cert == "Low":
        sof_c = f"{intervention} may result in {mag} {out_l}."
    else:
        sof_c = f"The evidence is very uncertain about the effect of {intervention} on {out_l}."

    pls = f"Compared with {comparator}, {sof_c[0].lower() + sof_c[1:]}" if cert != "Very Low" else f"Compared with {comparator}, {sof_c[0].lower() + sof_c[1:]}"
    return sof_c, pls


def compute_grade_profile(
    outcome_input: GRADEOutcomeInput,
    *,
    meta_dir: Optional[Path | str] = None,
) -> GRADEOutcomeProfile:
    """Deterministically compute full GRADE domain judgements and certainty level for one outcome."""
    if outcome_input.decision_thresholds is not None and outcome_input.decision_thresholds.rationale:
        if validate_no_deprecated_contextualization_labels(outcome_input.decision_thresholds.rationale):
            raise ValueError("Deprecated contextualization labels are not allowed in GRADE Book 2026 thresholds.")

    if outcome_input.study_design == "rct":
        start_score = 4
    else:
        start_score = 4 if outcome_input.nrsi_pathway == "robins_i_integrated" else 2
    start_label = _LEVEL_TO_LABEL[start_score]

    rob_weighted_summary: dict[str, Any] = {}
    eff_rob_tool = outcome_input.rob_tool
    eff_weights = list(outcome_input.study_weights)

    if outcome_input.rob_ratings_override:
        rob_ratings = list(outcome_input.rob_ratings_override)
        robins_i_critical = [
            f"study_{i}" for i, r in enumerate(rob_ratings) if r.strip().lower() == "critical"
        ]
    else:
        records, rob_weighted_summary = load_locked_rob_weighted_records(
            meta_dir, outcome_input.outcome, outcome_input.study_ids
        )
        rob_ratings = [r["rating"] for r in records]
        if not eff_weights and records:
            eff_weights = [r["weight"] for r in records]
        if not eff_rob_tool and records and all(r["tool"] == "robins_i" for r in records):
            eff_rob_tool = "robins_i"
        robins_i_critical = load_robins_i_critical_studies(
            meta_dir, outcome_input.outcome, outcome_input.study_ids
        )

    if outcome_input.inspect_statuses_override:
        insp_statuses = list(outcome_input.inspect_statuses_override)
        quarantined = [
            f"study_{i}" for i, s in enumerate(insp_statuses) if s.strip().upper() in {"QUARANTINE", "SERIOUS CONCERNS"}
        ]
        concerned = [
            f"study_{i}" for i, s in enumerate(insp_statuses) if s.strip().upper() in {"CONCERN", "SOME CONCERNS"}
        ]
    else:
        insp_statuses, quarantined, concerned = load_inspect_sr_statuses(
            meta_dir, outcome_input.study_ids
        )

    downgrades = {
        "risk_of_bias": score_grade_risk_of_bias(
            rob_ratings,
            insp_statuses,
            sensitivity_excludes_change_conclusion=outcome_input.sensitivity_excludes_change_conclusion,
            critical_excluded_studies=robins_i_critical,
            study_weights=eff_weights,
            rob_tool=eff_rob_tool,
            nrsi_pathway=outcome_input.nrsi_pathway,
            nrsi_mitigation_rationale=outcome_input.nrsi_mitigation_rationale,
        ),
        "inconsistency": score_grade_inconsistency(
            outcome_input.i2_percent,
            num_studies=outcome_input.num_studies,
            inconsistent_directions=outcome_input.inconsistent_directions,
            chi2_p_value=outcome_input.chi2_p_value,
            tau2=outcome_input.tau2,
            poor_ci_overlap=outcome_input.poor_ci_overlap,
            subgroup_credibility=outcome_input.subgroup_credibility,
        ),
        "indirectness": score_grade_indirectness(
            outcome_input.indirectness_concerns,
            outcome_input.indirectness_notes,
            matrix=outcome_input.indirectness_matrix,
        ),
        "imprecision": score_grade_imprecision(outcome_input),
        "publication_bias": score_grade_publication_bias(outcome_input),
    }

    total_downgrade = sum(d.adjustment for d in downgrades.values())
    upgrades = score_grade_observational_upgrades(
        outcome_input,
        has_any_downgrade=(total_downgrade < 0),
        imprecision_downgraded=(downgrades["imprecision"].adjustment < 0),
    )

    dc_warnings = check_grade_double_counting(outcome_input, downgrades, upgrades)
    if outcome_input.deduplicate_double_counting:
        if outcome_input.random_effects_model and downgrades["inconsistency"].adjustment < 0 and downgrades["imprecision"].adjustment < 0:
            downgrades["imprecision"] = downgrades["imprecision"].model_copy(
                update={
                    "adjustment": 0,
                    "rating": "Not serious",
                    "reason": downgrades["imprecision"].reason + " [Deduplicated against random-effects Inconsistency.]",
                }
            )
            total_downgrade = sum(d.adjustment for d in downgrades.values())
        if upgrades["large_magnitude"].adjustment > 0 and upgrades["dose_response"].adjustment > 0:
            upgrades["dose_response"] = upgrades["dose_response"].model_copy(
                update={
                    "adjustment": 0,
                    "rating": "None",
                    "reason": "Dose-response signal not double-counted alongside large magnitude.",
                }
            )

    total_upgrade = sum(u.adjustment for u in upgrades.values())
    raw_score = start_score + total_downgrade + total_upgrade

    if outcome_input.holistic_override_certainty is not None:
        if not outcome_input.holistic_override_justification.strip():
            raise ValueError("Non-mechanistic holistic certainty override requires non-empty holistic_override_justification.")
        final_score = _LABEL_TO_LEVEL[outcome_input.holistic_override_certainty.lower()]
    else:
        final_score = max(1, min(4, raw_score))
    certainty = _LEVEL_TO_LABEL[final_score]

    # Compute absolute risk / time-to-event / SMD conversions
    abs_effects: list[dict[str, Any]] = []
    tte_summary: Optional[dict[str, Any]] = None
    cont_bt: Optional[dict[str, Any]] = None
    ois_res: dict[str, Any] = {}
    measure = (outcome_input.effect_measure or "").strip().upper()

    if outcome_input.zero_event or outcome_input.acr_strata or (
        measure in {"RR", "OR"} and outcome_input.assumed_control_risk is not None
    ):
        if outcome_input.acr_strata:
            strat_objs = compute_stratified_dichotomous_effects(
                effect_measure="OR" if measure == "OR" else "RR",
                estimate=outcome_input.effect_estimate,
                ci_lower=outcome_input.ci_lower,
                ci_upper=outcome_input.ci_upper,
                strata=outcome_input.acr_strata,
                display_unit=outcome_input.acr_display_unit,
                zero_event=outcome_input.zero_event,
            )
            abs_effects = [s.model_dump(mode="json") for s in strat_objs]
        elif outcome_input.assumed_control_risk is not None:
            single_abs = compute_dichotomous_absolute_effect(
                effect_measure="OR" if measure == "OR" else "RR",
                estimate=outcome_input.effect_estimate,
                ci_lower=outcome_input.ci_lower,
                ci_upper=outcome_input.ci_upper,
                acr=outcome_input.assumed_control_risk,
                display_unit=outcome_input.acr_display_unit,
                zero_event=outcome_input.zero_event,
                acr_source=outcome_input.acr_source,
            )
            abs_effects = [single_abs.model_dump(mode="json")]
        elif outcome_input.zero_event:
            zero_abs = compute_dichotomous_absolute_effect(
                effect_measure="OR" if measure == "OR" else "RR",
                estimate=None,
                acr=0.01,
                zero_event=True,
                acr_source=outcome_input.acr_source,
            )
            abs_effects = [zero_abs.model_dump(mode="json")]

        if outcome_input.assumed_control_risk and 0 < outcome_input.assumed_control_risk < 1:
            ois_res = compute_ois_dichotomous(outcome_input.assumed_control_risk)

    if measure == "HR" and outcome_input.effect_estimate is not None and (
        outcome_input.acr_efs is not None
        or outcome_input.acr_event is not None
        or outcome_input.median_control_survival is not None
    ):
        tte_summary = compute_time_to_event_absolute_effect(
            hr=outcome_input.effect_estimate,
            ci_lower=outcome_input.ci_lower,
            ci_upper=outcome_input.ci_upper,
            acr_efs=outcome_input.acr_efs,
            acr_event=outcome_input.acr_event,
            median_control=outcome_input.median_control_survival,
            timepoint_label=outcome_input.timeframe or "at follow-up",
        ).model_dump(mode="json")

    if measure in {"SMD", "MD"} and outcome_input.effect_estimate is not None:
        if measure == "SMD":
            cont_bt = compute_continuous_smd_backtransform(
                smd=outcome_input.effect_estimate,
                ci_lower=outcome_input.ci_lower,
                ci_upper=outcome_input.ci_upper,
                sd_ref=outcome_input.smd_reference_sd,
                mid=outcome_input.minimal_important_difference,
                scale_min=outcome_input.scale_min,
                scale_max=outcome_input.scale_max,
                lower_is_better=outcome_input.lower_is_better,
            ).model_dump(mode="json")
        if outcome_input.outcome_sd_reference and outcome_input.minimal_important_difference:
            ois_res = compute_ois_continuous(outcome_input.outcome_sd_reference, outcome_input.minimal_important_difference)

    if outcome_input.no_data_available:
        eff_summary = "No studies / no data reported"
    elif outcome_input.zero_event:
        eff_summary = "Not estimable (0 events)"
    elif outcome_input.effect_estimate is not None:
        ci_str = (
            f" (95% CI {outcome_input.ci_lower} to {outcome_input.ci_upper})"
            if outcome_input.ci_lower is not None and outcome_input.ci_upper is not None
            else ""
        )
        eff_summary = f"{outcome_input.effect_measure} = {outcome_input.effect_estimate}{ci_str}"
    else:
        eff_summary = outcome_input.narrative_summary or "Narrative / unpooled outcome"

    dom_justs = {
        k: d.reason
        for k, d in {**downgrades, **upgrades}.items()
        if d.adjustment != 0 or (k == "inconsistency" and outcome_input.num_studies <= 1)
    }

    target_rng = _compute_target_range_label(outcome_input, abs_effects)

    profile = GRADEOutcomeProfile(
        outcome=outcome_input.outcome,
        study_design=outcome_input.study_design,
        num_studies=outcome_input.num_studies,
        total_participants=outcome_input.total_participants,
        effect_summary=eff_summary,
        i2_percent=outcome_input.i2_percent,
        starting_score=start_score,
        starting_certainty=start_label,
        downgrades=downgrades,
        upgrades=upgrades,
        final_score=final_score,
        certainty=certainty,
        inspect_sr_quarantined_studies=quarantined,
        inspect_sr_concern_studies=concerned,
        robins_i_critical_excluded_studies=robins_i_critical,
        importance_score=outcome_input.importance_score,
        importance_class=classify_outcome_importance(outcome_input.importance_score),
        outcome_category=outcome_input.outcome_category,
        timeframe=outcome_input.timeframe,
        no_data_available=outcome_input.no_data_available,
        zero_event=outcome_input.zero_event,
        certainty_symbol=GRADE_CERTAINTY_SYMBOLS[final_score],
        certainty_letter=GRADE_CERTAINTY_LETTERS[final_score],
        nrsi_pathway=outcome_input.nrsi_pathway,
        decision_thresholds=outcome_input.decision_thresholds,
        target_of_certainty_range=target_rng,
        effect_measure=outcome_input.effect_measure,
        effect_estimate=outcome_input.effect_estimate,
        ci_lower=outcome_input.ci_lower,
        ci_upper=outcome_input.ci_upper,
        absolute_effects=abs_effects,
        time_to_event_summary=tte_summary,
        continuous_backtransform=cont_bt,
        narrative_summary=outcome_input.narrative_summary,
        indirectness_matrix=outcome_input.indirectness_matrix,
        ois_result=ois_res,
        double_counting_warnings=dc_warnings,
        domain_justifications=dom_justs,
        holistic_override_justification=outcome_input.holistic_override_justification,
        rob_weighted_summary=rob_weighted_summary,
        inspect_sr_sensitivity_mode=outcome_input.inspect_sensitivity_mode,
    )
    sof_c, pls = generate_santesso_statement(
        profile,
        intervention=outcome_input.intervention_name,
        comparator=outcome_input.comparator_name,
    )
    return profile.model_copy(update={"informative_statement": sof_c, "plain_language_summary": pls})


def compile_sof_footnotes(profiles: list[GRADEOutcomeProfile]) -> dict[str, str]:
    """Deduplicate identical domain/ACR explanations into sequential lettered footnotes (a, b, c...)."""
    text_to_letter: dict[str, str] = {}
    compiled: dict[str, str] = {}
    letters = "abcdefghijklmnopqrstuvwxyz"

    def _next_letter(idx: int) -> str:
        if idx < len(letters):
            return letters[idx]
        return f"a{letters[idx % len(letters)]}{idx // len(letters)}"

    for idx, prof in enumerate(profiles):
        assigned: list[str] = []
        notes_for_prof: list[str] = []
        for ae in prof.absolute_effects:
            src = str(ae.get("acr_source") or "").strip()
            if src:
                notes_for_prof.append(f"Assumed comparator risk source: {src}.")
        for dk, dj in {**prof.downgrades, **prof.upgrades}.items():
            if dj.adjustment != 0 and dj.reason.strip():
                notes_for_prof.append(dj.reason.strip())
        if not notes_for_prof and prof.sof_footnote.strip():
            notes_for_prof.append(prof.sof_footnote.strip())

        for note in notes_for_prof:
            if note not in text_to_letter:
                ltr = _next_letter(len(text_to_letter))
                text_to_letter[note] = ltr
                compiled[ltr] = note
            ltr = text_to_letter[note]
            if ltr not in assigned:
                assigned.append(ltr)
        profiles[idx] = prof.model_copy(update={"footnote_letters": assigned})

    return compiled


_FORBIDDEN_IMPRECISION_RE = re.compile(
    r"\b(?:statistically\s+(?:significant|non[- ]significant)|not\s+statistically\s+significant|non[- ]significant)\b",
    re.IGNORECASE,
)
_FORBIDDEN_NUM_STUDIES_RE = re.compile(
    r"\b(?:small\s+number\s+of\s+studies|few\s+studies|only\s+\d+\s+stud(?:y|ies)|number\s+of\s+studies)\b",
    re.IGNORECASE,
)
_BOILERPLATE_METHODS_RE = re.compile(
    r"\b(?:random[- ]effects\s+meta[- ]analysis\s+was\s+performed|revman\s+version|search\s+was\s+conducted\s+in\s+medline)\b",
    re.IGNORECASE,
)


def lint_grade_footnotes(
    profiles: Sequence[GRADEOutcomeProfile],
    compiled_footnotes: Optional[dict[str, str]] = None,
) -> list[dict[str, str]]:
    """Enforce MECIR C75 / Cochrane Table 14.1.a footnote quality rules."""
    issues: list[dict[str, str]] = []
    for prof in profiles:
        for dom_k, dom_j in {**prof.downgrades, **prof.upgrades}.items():
            if dom_j.adjustment != 0 and not (dom_j.reason or "").strip():
                issues.append(
                    {
                        "outcome": prof.outcome,
                        "code": "MECIR_C75_MISSING_EXPLANATION",
                        "message": f"Domain {dom_k} adjusted ({dom_j.adjustment:+d}) without explanation.",
                    }
                )
        imp_reason = (prof.downgrades.get("imprecision") or GRADEDomainJudgment(domain="imprecision")).reason
        combined_imp = f"{imp_reason} {prof.sof_footnote}"
        if _FORBIDDEN_IMPRECISION_RE.search(combined_imp):
            issues.append(
                {
                    "outcome": prof.outcome,
                    "code": "FORBIDDEN_STAT_SIG_IMPRECISION",
                    "message": "Imprecision explanation mentions 'statistically significant/non-significant' (Cochrane Table 14.1.a).",
                }
            )
        if _FORBIDDEN_NUM_STUDIES_RE.search(imp_reason):
            issues.append(
                {
                    "outcome": prof.outcome,
                    "code": "FORBIDDEN_STUDY_COUNT_IMPRECISION",
                    "message": "Imprecision explanation cites number of studies instead of OIS, events, or CI bounds.",
                }
            )
        inc_j = prof.downgrades.get("inconsistency")
        if prof.num_studies <= 1 and inc_j and "not applicable" in f"{inc_j.rating} {inc_j.reason}".lower():
            issues.append(
                {
                    "outcome": prof.outcome,
                    "code": "SINGLE_STUDY_NOT_APPLICABLE",
                    "message": "Single-study inconsistency must say 'None', never 'not applicable'.",
                }
            )
        for ae in prof.absolute_effects:
            if not ae.get("zero_event") and ae.get("acr") is not None and not str(ae.get("acr_source") or "").strip():
                issues.append(
                    {
                        "outcome": prof.outcome,
                        "code": "MISSING_ACR_SOURCE",
                        "message": "Dichotomous ACR lacks documented acr_source footnote.",
                    }
                )
        if _BOILERPLATE_METHODS_RE.search(prof.sof_footnote or ""):
            issues.append(
                {
                    "outcome": prof.outcome,
                    "code": "REVIEW_METHODS_BOILERPLATE",
                    "message": "SoF footnote repeats review methods boilerplate.",
                }
            )

    for ltr, txt in (compiled_footnotes or {}).items():
        if _BOILERPLATE_METHODS_RE.search(txt or ""):
            issues.append(
                {
                    "outcome": f"footnote_{ltr}",
                    "code": "REVIEW_METHODS_BOILERPLATE",
                    "message": f"Footnote {ltr} repeats review methods boilerplate.",
                }
            )
    return issues


def build_grade_sof_table(
    pico: GRADEPicoHeader,
    outcomes: Sequence[GRADEOutcomeInput],
    *,
    meta_dir: Optional[Path | str] = None,
    mode: Literal["systematic_review", "guideline"] = "systematic_review",
    enforce_seven_outcome_cap: bool = True,
    overall_certainty_exception: Optional[Literal["not_relevant", "not_necessary"]] = None,
    overall_certainty_exception_justification: str = "",
    etd: Optional[EtDRecord] = None,
    good_practice_statements: Sequence[GoodPracticeStatement] = (),
) -> GRADESummaryOfFindingsTable:
    """Assemble comparison-level SoF & Evidence Profile enforcing Review vs Guideline rules & <=7 outcome cap."""
    if mode == "systematic_review" and (etd is not None or overall_certainty_exception is not None):
        raise ValueError(
            "Systematic Review mode forbids cross-outcome overall certainty ratings and EtD clinical recommendations; "
            "switch to mode='guideline' if developing clinical recommendations."
        )

    validated_gps = [validate_good_practice_statement(g) for g in good_practice_statements]
    excluded_limited: list[str] = []
    kept_inputs: list[GRADEOutcomeInput] = []
    for o in outcomes:
        if classify_outcome_importance(o.importance_score) == "Limited":
            excluded_limited.append(o.outcome)
        else:
            kept_inputs.append(o)

    kept_inputs.sort(key=lambda x: (-int(x.importance_score), 0 if x.outcome_category == "desirable" else 1))
    if enforce_seven_outcome_cap and len(kept_inputs) > 7:
        raise ValueError(
            f"Cochrane Summary of Findings tables allow at most 7 critical/important outcomes; got {len(kept_inputs)}."
        )

    profiles = [
        compute_grade_profile(
            o.model_copy(
                update={
                    "intervention_name": o.intervention_name if o.intervention_name != "Intervention" else pico.intervention,
                    "comparator_name": o.comparator_name if o.comparator_name != "Comparator" else pico.comparator,
                }
            ),
            meta_dir=meta_dir,
        )
        for o in kept_inputs
    ]
    compiled = compile_sof_footnotes(profiles)
    lint_issues = lint_grade_footnotes(profiles, compiled)

    overall_cert: Optional[CertaintyLabel] = None
    if mode == "guideline":
        crit_profiles = [p for p in profiles if p.importance_class == "Critical" and not p.no_data_available]
        if crit_profiles:
            min_lvl = min(p.final_score for p in crit_profiles)
            overall_cert = _LEVEL_TO_LABEL[min_lvl]
        if overall_certainty_exception is not None:
            if not (overall_certainty_exception_justification or "").strip():
                raise ValueError(
                    f"Guideline overall certainty exception {overall_certainty_exception!r} requires a non-empty justification."
                )
            non_excluded_crit = [p for p in crit_profiles if overall_certainty_exception == "not_necessary"]
            if overall_certainty_exception == "not_relevant" and len(crit_profiles) > 1:
                max_lvl = max(p.final_score for p in crit_profiles)
                overall_cert = _LEVEL_TO_LABEL[max_lvl]
            elif overall_certainty_exception == "not_necessary" and non_excluded_crit:
                max_lvl = max(p.final_score for p in non_excluded_crit)
                overall_cert = _LEVEL_TO_LABEL[max_lvl]

    return GRADESummaryOfFindingsTable(
        mode=mode,
        pico=pico,
        outcomes=profiles,
        excluded_limited_importance_outcomes=excluded_limited,
        overall_certainty_across_outcomes=overall_cert,
        overall_certainty_exception=overall_certainty_exception,
        overall_certainty_exception_justification=overall_certainty_exception_justification,
        etd=etd,
        good_practice_statements=validated_gps,
        compiled_footnotes=compiled,
        footnote_lint_issues=lint_issues,
    )


def compare_grade_reviewers(
    reviewer_1: Sequence[GRADEOutcomeProfile | dict[str, Any]],
    reviewer_2: Sequence[GRADEOutcomeProfile | dict[str, Any]],
    *,
    out_csv: Optional[Path | str] = None,
) -> Any:
    """Compare dual-reviewer GRADE Evidence Profiles (agreement %, weighted kappa, #FF9696 conflicts)."""
    from meddraft_ai.appraisal.common import compare_appraisal_reviewers

    return compare_appraisal_reviewers(reviewer_1, reviewer_2, tool="grade", out_csv=out_csv)


def adjudicate_grade_consensus(
    report: Any,
    resolutions: Sequence[dict[str, Any]],
    *,
    adjudicator: str = "Reviewer 3",
    out_consensus_json: Optional[Path | str] = None,
    out_audit_csv: Optional[Path | str] = None,
) -> Any:
    """Resolve dual-reviewer GRADE discrepancies and emit locked consensus JSON + audit CSV."""
    from meddraft_ai.appraisal.common import adjudicate_appraisal_conflicts

    return adjudicate_appraisal_conflicts(
        report,
        resolutions,
        adjudicator=adjudicator,
        out_consensus_json=out_consensus_json,
        out_audit_csv=out_audit_csv,
    )


def check_prefinalization_pipeline_gate(
    project_dir: Path | str,
    *,
    meta_analysis_completed: bool = True,
    require_human_verified: bool = True,
    conflicts_reports: Sequence[Any] = (),
) -> dict[str, Any]:
    """Unified pre-finalization gate verifying INSPECT-SR re-checks, MECIR C74/C75, and 0 unresolved conflicts."""
    from meddraft_ai.appraisal.inspect_sr import InspectSRStudyResult, check_inspect_sr_prefinalization_gate

    proj = Path(project_dir)
    meta_dir = proj / "meta"
    blocking: list[str] = []
    warnings: list[str] = []

    insp_path = meta_dir / "inspect_sr_results.json"
    if insp_path.is_file():
        insp_data = json.loads(insp_path.read_text(encoding="utf-8-sig"))
        insp_objs = [
            InspectSRStudyResult.model_validate(r)
            for r in (insp_data.get("results") or [])
            if isinstance(r, dict)
        ]
        insp_gate = check_inspect_sr_prefinalization_gate(
            insp_objs,
            meta_analysis_completed=meta_analysis_completed,
            require_human_verified=require_human_verified,
        )
        blocking.extend(insp_gate["blocking_issues"])
        warnings.extend(insp_gate["warnings"])

    grade_path = meta_dir / "grade_evidence_profile.json"
    if grade_path.is_file():
        g_data = json.loads(grade_path.read_text(encoding="utf-8-sig"))
        raw_profs = [p for p in (g_data.get("profiles") or []) if isinstance(p, dict)]
        if len(raw_profs) > 7:
            blocking.append(f"MECIR C74 / SoF limit exceeded: {len(raw_profs)} outcomes (>7).")
        if require_human_verified:
            unver = [p.get("outcome", "?") for p in raw_profs if not p.get("human_verified")]
            if unver:
                blocking.append(f"GRADE outcome(s) unverified: {', '.join(unver)}.")
        try:
            typed_profs = [GRADEOutcomeProfile.model_validate(p) for p in raw_profs]
            for issue in lint_grade_footnotes(typed_profs):
                blocking.append(f"MECIR C75 ({issue['outcome']}): {issue['message']}")
        except Exception as exc:
            blocking.append(f"GRADE profile schema error: {exc}")

    for rep in conflicts_reports:
        if hasattr(rep, "unresolved_conflict_count") and rep.unresolved_conflict_count > 0:
            blocking.append(
                f"Dual-reviewer tool '{rep.tool}' has {rep.unresolved_conflict_count} unresolved conflict(s)."
            )
        elif isinstance(rep, dict) and int(rep.get("unresolved_conflict_count", rep.get("conflict_count", 0))) > 0:
            blocking.append(
                f"Dual-reviewer report has {rep.get('unresolved_conflict_count', rep.get('conflict_count'))} unresolved conflict(s)."
            )

    return {
        "passed": len(blocking) == 0,
        "blocking_issues": blocking,
        "warnings": warnings,
        "project_dir": str(proj),
    }


class GRADEEngine:
    """Coordinates deterministic GRADE scoring and ``WRITING_MODEL`` SoF footnote drafting."""

    def __init__(
        self,
        *,
        llm_client: Optional[LLMClient] = None,
        meta_dir: Optional[Path | str] = None,
    ) -> None:
        self.llm = llm_client or LLMClient(default_stage="writing")
        self.meta_dir = Path(meta_dir) if meta_dir is not None else None
        prompt_path = resolve_prompt_path("grade-sof-writer", "SKILL.md")
        if prompt_path and prompt_path.is_file():
            self._system_prompt = prompt_path.read_text(encoding="utf-8-sig")
        else:
            self._system_prompt = (
                "You are a GRADE Summary of Findings (SoF) Footnote Writer routed to WRITING_MODEL.\n"
                "Draft crisp, journal-ready explanatory footnotes explaining ONLY the deterministic GRADE domain "
                "downgrades/upgrades and INSPECT-SR sensitivity findings provided.\n"
                "Do NOT modify the certainty level or invent numbers."
            )

    def evaluate_outcome(
        self,
        outcome_input: GRADEOutcomeInput,
        *,
        draft_footnote: bool = True,
    ) -> GRADEOutcomeProfile:
        profile = compute_grade_profile(outcome_input, meta_dir=self.meta_dir)
        if draft_footnote:
            active_reasons = [
                f"{k} ({d.adjustment:+d}): {d.reason}"
                for k, d in {**profile.downgrades, **profile.upgrades}.items()
                if d.adjustment != 0
            ]
            prompt = (
                f"Outcome: {profile.outcome}\n"
                f"Design: {profile.study_design} ({profile.num_studies} studies, n={profile.total_participants})\n"
                f"Effect: {profile.effect_summary} | I^2={profile.i2_percent}\n"
                f"Final GRADE Certainty: {profile.certainty} {profile.certainty_symbol} (start={profile.starting_certainty})\n"
                f"INSPECT-SR quarantined={profile.inspect_sr_quarantined_studies}, concerns={profile.inspect_sr_concern_studies}\n"
                f"Active Adjustments:\n" + ("\n".join(active_reasons) or "None (no downgrades or upgrades).")
                + "\n\nWrite 1-2 concise GRADE Summary of Findings footnote sentences following MECIR C75."
            )
            profile = profile.model_copy(
                update={"sof_footnote": self.llm.query(self._system_prompt, prompt, stage="writing").strip()}
            )
        else:
            active_labels = [
                f"{k}: {d.reason}"
                for k, d in {**profile.downgrades, **profile.upgrades}.items()
                if d.adjustment != 0
            ]
            profile = profile.model_copy(
                update={"sof_footnote": " ".join(active_labels) or "No serious limitations detected across GRADE domains."}
            )
        return profile

    def evaluate_all(
        self,
        outcomes: Sequence[GRADEOutcomeInput],
        *,
        draft_footnotes: bool = True,
    ) -> list[GRADEOutcomeProfile]:
        profiles = [self.evaluate_outcome(o, draft_footnote=draft_footnotes) for o in outcomes]
        compile_sof_footnotes(profiles)
        return profiles


GRADE_REVIEW_COLUMNS: tuple[str, ...] = (
    "outcome",
    "study_design",
    "num_studies",
    "total_participants",
    "effect_summary",
    "starting_certainty",
    "risk_of_bias_adj",
    "inconsistency_adj",
    "indirectness_adj",
    "imprecision_adj",
    "publication_bias_adj",
    "upgrade_adj",
    "ai_certainty",
    "sof_footnote",
    "human_verified",
    "human_override",
    "reviewer_notes",
)


def export_grade_outputs(
    profiles: Sequence[GRADEOutcomeProfile],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/grade_evidence_profile.json`` and ``audit_exports/grade_review.csv``."""
    meta_out = Path(meta_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "2.0",
        "tool": "grade",
        "locked": bool(locked),
        "outcome_count": len(profiles),
        "profiles": [p.model_dump(mode="json") for p in profiles],
    }
    meta_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(GRADE_REVIEW_COLUMNS))
        writer.writeheader()
        for prof in profiles:
            up_total = sum(u.adjustment for u in prof.upgrades.values())
            writer.writerow(
                {
                    "outcome": prof.outcome,
                    "study_design": prof.study_design,
                    "num_studies": prof.num_studies,
                    "total_participants": prof.total_participants,
                    "effect_summary": prof.effect_summary,
                    "starting_certainty": prof.starting_certainty,
                    "risk_of_bias_adj": prof.downgrades["risk_of_bias"].adjustment,
                    "inconsistency_adj": prof.downgrades["inconsistency"].adjustment,
                    "indirectness_adj": prof.downgrades["indirectness"].adjustment,
                    "imprecision_adj": prof.downgrades["imprecision"].adjustment,
                    "publication_bias_adj": prof.downgrades["publication_bias"].adjustment,
                    "upgrade_adj": up_total,
                    "ai_certainty": prof.certainty,
                    "sof_footnote": prof.sof_footnote,
                    "human_verified": "true" if prof.human_verified else "false",
                    "human_override": prof.human_override,
                    "reviewer_notes": "",
                }
            )
    return meta_out, csv_out
