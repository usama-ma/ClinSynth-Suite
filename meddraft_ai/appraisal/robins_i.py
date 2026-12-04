"""Outcome-level ROBINS-I V2 (20 November 2025) & legacy V1 critical appraisal for non-randomized studies.

Implements the official 6-domain ROBINS-I V2 follow-up assessment tool
(Sterne JAC, Higgins JPT, et al., 2025; ``riskofbias.info``):
- Preliminary considerations ``P1`` (pre-specified confounders from ``study_spec.json``),
  ``A1-A3`` (numeric result, location/context, outcome), ``B1-B3`` (early-exit
  Critical stop), ``C1-C4`` (target trial & ITT Variant A vs Per-Protocol Variant B),
  and ``D`` (information sources checklist).
- Structured Confounding Factors Evaluation Table (pre-specified & study-specific).
- Exact 6-domain V2 signalling questions with graded responses (``WN``/``SN`` and
  ``WY``/``SY``), conditional ``NA`` gating, and official decision trees.
- Separate ``algorithm_judgement`` vs ``assessor_judgement`` + mandatory
  ``override_justification``, optional ``predicted_direction_of_bias``, and optional
  additive multi-domain escalation.
- Backward-compatible legacy ROBINS-I V1 (7-domain) fallback when legacy question
  IDs (``1.6``, ``7.1-7.3``) or ``version="v1"`` are passed.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from meddraft_ai.core.async_runner import (
    resolve_max_concurrency,
    run_bounded_async,
    run_coro_sync,
)
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.study_router import StudySpec
from meddraft_ai.extraction.parse_cache import CachedPDFParse, DoclingParseCache, resolve_cache_db_path
from .common import (
    ROB_EXTENDED_REVIEW_COLUMNS,
    CochraneAnswer,
    RobinsIV2Answer,
    SignalingAnswer,
    SignalingBatchResponse,
    aquery_structured_compat,
    build_appraisal_context,
    export_appraisal_review_csv,
    load_appraisal_prompt,
    normalize_cochrane_answer,
    normalize_robins_v2_answer,
    save_appraisal_meta,
    verify_signaling_answers,
)


ROBINS_I_V2_LOW_CONFOUNDING = "Low risk of bias (except for concerns about uncontrolled confounding)"
ROBINS_I_V2_SKIPPED = "SKIPPED_EARLY_CRITICAL"

RobinsIRating = Literal[
    "Low",
    "Low risk of bias (except for concerns about uncontrolled confounding)",
    "Moderate",
    "Serious",
    "Critical",
    "SKIPPED_EARLY_CRITICAL",
    "No information",
]

ROBINS_I_V2_DOMAINS: tuple[str, ...] = (
    "D1_confounding",
    "D2_classification",
    "D3_selection",
    "D4_missing_data",
    "D5_measurement",
    "D6_reported_result",
)

ROBINS_I_V2_DOMAIN_LABELS: dict[str, str] = {
    "D1_confounding": "Domain 1: Bias due to confounding",
    "D2_classification": "Domain 2: Bias in classification of interventions",
    "D3_selection": "Domain 3: Bias in selection of participants into the study (or into the analysis)",
    "D4_missing_data": "Domain 4: Bias due to missing data",
    "D5_measurement": "Domain 5: Bias in measurement of the outcome",
    "D6_reported_result": "Domain 6: Bias in selection of the reported result",
}

ROBINS_I_V2_INFORMATION_SOURCES: tuple[str, ...] = (
    "Journal article(s)",
    "Study protocol",
    "Statistical analysis plan (SAP)",
    "Non-commercial registry record",
    "Company-owned registry record",
    "Grey literature / thesis",
    "Conference abstract(s)",
    "Regulatory document",
    "Individual participant data",
    "Research ethics application",
    "Grant database summary",
    "Personal communication with investigator",
    "Personal communication with sponsor",
)

ROBINS_I_V2_BIAS_DIRECTIONS: tuple[str, ...] = (
    "Upward bias (overestimate the effect)",
    "Downward bias (underestimate the effect)",
    "Favours intervention",
    "Favours comparator",
    "Towards null",
    "Away from null",
    "Unpredictable",
    "NA",
)

# Concise operational questions for V2 Variant A (ITT: Domain 1 uses 1.1-1.4)
ROBINS_I_V2_QUESTIONS_A: tuple[tuple[str, str, str], ...] = (
    # Domain 1 Variant A (ITT / baseline confounding only)
    ("1.1", "D1_confounding", "Did the authors control for all important baseline confounding factors requiring adjustment? (Y/PY/WN/SN/NI)"),
    ("1.2", "D1_confounding", "If Y/PY/WN to 1.1: Were those controlled confounding factors measured validly and reliably? (NA/Y/PY/WN/SN/NI)"),
    ("1.3", "D1_confounding", "If Y/PY/WN to 1.1: Did the authors control for post-intervention variables affected by the intervention? (NA/Y/PY/PN/N/NI)"),
    ("1.4", "D1_confounding", "Did negative controls, quantitative bias analysis, or other considerations indicate serious uncontrolled confounding? (Y/PY/PN/N)"),
    # Domain 2 Classification of interventions
    ("2.1", "D2_classification", "Were the intervention strategies distinguishable when target-trial follow-up would start? (Y/PY/PN/N/NI)"),
    ("2.2", "D2_classification", "If N/PN/NI to 2.1: Did almost all outcome events occur after strategies became distinguishable? (NA/Y/PY/PN/N/NI)"),
    ("2.3", "D2_classification", "If N/PN/NI to 2.2: Did the analysis avoid immortal-time bias via clone-censor-weight, g-formula, or landmark methods? (NA/SY/WY/PN/N/NI)"),
    ("2.4", "D2_classification", "Was classification of intervention status influenced by outcome knowledge or outcome risk? (SY/WY/PN/N/NI)"),
    ("2.5", "D2_classification", "Were non-differential classification errors of intervention status likely? (Y/PY/PN/N/NI)"),
    # Domain 3 Selection of participants into the study or analysis
    ("3.1", "D3_selection", "Did follow-up in the analysis begin at the start of the compared intervention strategies? (Y/PY/WN/SN/NI)"),
    ("3.2", "D3_selection", "If Y/PY to 3.1: Were outcome events during a post-start period excluded from analysis? (NA/Y/PY/PN/N/NI)"),
    ("3.3", "D3_selection", "Was selection into the study or analysis based on post-intervention characteristics? (Y/PY/PN/N/NI)"),
    ("3.4", "D3_selection", "If Y/PY to 3.3: Were those post-intervention selection variables associated with intervention? (NA/Y/PY/PN/N/NI)"),
    ("3.5", "D3_selection", "If Y/PY to 3.4: Were those post-intervention selection variables influenced by outcome or outcome causes? (NA/Y/PY/PN/N/NI)"),
    ("3.6", "D3_selection", "If Part A or Part B Serious: Did the analysis likely correct for all identified selection biases? (NA/Y/PY/PN/N/NI)"),
    ("3.7", "D3_selection", "If N/PN/NI to 3.6: Did sensitivity analyses show minimal impact of identified selection biases? (NA/Y/PY/PN/N/NI)"),
    ("3.8", "D3_selection", "If N/PN/NI to 3.7: Were the selection biases severe enough to exclude from quantitative synthesis? (NA/Y/PY/PN/N/NI)"),
    # Domain 4 Missing data
    ("4.1", "D4_missing_data", "Were complete data on intervention status available for all or nearly all participants? (Y/PY/PN/N/NI)"),
    ("4.2", "D4_missing_data", "Were complete data on the outcome available for all or nearly all participants? (Y/PY/PN/N/NI)"),
    ("4.3", "D4_missing_data", "Were complete data on important confounders available for all or nearly all participants? (Y/PY/PN/N/NI)"),
    ("4.4", "D4_missing_data", "If N/PN/NI to 4.1, 4.2, or 4.3: Was the result based on a complete-case analysis? (NA/Y/PY/PN/N/NI)"),
    ("4.5", "D4_missing_data", "If Y/PY/NI to 4.4: Was complete-case exclusion likely related to the true outcome value? (NA/Y/PY/PN/N/NI)"),
    ("4.6", "D4_missing_data", "If Y/PY/NI to 4.5: Was the outcome-missingness relation explained by analysis model variables? (NA/Y/PY/WN/SN/NI)"),
    ("4.7", "D4_missing_data", "If N/PN to 4.4: Was the analysis based on imputing missing values? (NA/Y/PY/PN/N/NI)"),
    ("4.8", "D4_missing_data", "If Y/PY to 4.7: Was a MAR or MCAR assumption reasonable? (NA/Y/PY/PN/N/NI)"),
    ("4.9", "D4_missing_data", "If Y/PY to 4.8: Was imputation performed appropriately (multivariate models with auxiliary predictors)? (NA/Y/PY/WN/SN/NI)"),
    ("4.10", "D4_missing_data", "If N/PN/NI to 4.7: Was an appropriate alternative missing-data method used (e.g., IPW or FIML)? (NA/Y/PY/WN/SN/NI)"),
    ("4.11", "D4_missing_data", "If missing-data concern remains: Is there sensitivity/analytic evidence the result is unbiased? (NA/Y/PY/PN/N)"),
    # Domain 5 Measurement of the outcome
    ("5.1", "D5_measurement", "Could outcome measurement or ascertainment have differed between intervention groups? (Y/PY/PN/N/NI)"),
    ("5.2", "D5_measurement", "Were outcome assessors (or participants for self-report) aware of intervention received? (Y/PY/PN/N/NI)"),
    ("5.3", "D5_measurement", "If Y/PY/NI to 5.2: Could outcome assessment be influenced by intervention knowledge? (NA/SY/WY/PN/N/NI)"),
    # Domain 6 Selection of the reported result
    ("6.1", "D6_reported_result", "Was the result reported in accordance with an available pre-determined analysis plan? (Y/PY/PN/N/NI)"),
    ("6.2", "D6_reported_result", "Is the numeric result likely selected from multiple outcome measurements within the domain? (Y/PY/PN/N/NI)"),
    ("6.3", "D6_reported_result", "Is the numeric result likely selected from multiple analyses of the data? (Y/PY/PN/N/NI)"),
    ("6.4", "D6_reported_result", "Is the numeric result likely selected from multiple subgroups? (Y/PY/PN/N/NI)"),
)

# Variant B (Per-Protocol: Domain 1 uses 1.1-1.5; Domains 2-6 identical to Variant A)
ROBINS_I_V2_QUESTIONS_B: tuple[tuple[str, str, str], ...] = (
    ("1.1", "D1_confounding", "Did the authors use an appropriate g-method (e.g., IPW, g-formula) for time-varying and baseline confounding? (Y/PY/PN/N/NI)"),
    ("1.2", "D1_confounding", "If Y/PY to 1.1: Did the authors control for all important baseline and time-varying confounders? (NA/Y/PY/WN/SN/NI)"),
    ("1.3", "D1_confounding", "If Y/PY/WN to 1.2: Were controlled confounding factors measured validly and reliably? (NA/Y/PY/WN/SN/NI)"),
    ("1.4", "D1_confounding", "If N/PN/NI to 1.1: Did standard models condition on time-varying or post-baseline variables? (NA/Y/PY/PN/N/NI)"),
    ("1.5", "D1_confounding", "Did negative controls, quantitative bias analysis, or other considerations indicate serious uncontrolled confounding? (Y/PY/PN/N)"),
    *ROBINS_I_V2_QUESTIONS_A[4:],
)

# Legacy ROBINS-I V1 (2016) 7-domain catalog kept intact for backward compatibility
ROBINS_I_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("1.1", "D1_confounding", "Is there potential for confounding of the effect of intervention in this study (relative to the pre-specified confounders)?"),
    ("1.4", "D1_confounding", "If Y/PY to 1.1: Did the authors use an appropriate analysis method that controlled for all the important pre-specified confounding domains?"),
    ("1.6", "D1_confounding", "Did the authors control for any post-intervention variables that could have been affected by the intervention?"),
    ("2.1", "D2_selection", "Was selection of participants into the study (or into the analysis) based on participant characteristics observed after the start of intervention?"),
    ("2.4", "D2_selection", "Do start of follow-up and start of intervention coincide for most participants?"),
    ("3.1", "D3_classification", "Were intervention groups clearly defined?"),
    ("3.2", "D3_classification", "Was the information used to define intervention groups recorded at the start of the intervention?"),
    ("3.3", "D3_classification", "Could classification of intervention status have been affected by knowledge of the outcome or risk of the outcome?"),
    ("4.1", "D4_deviations", "Were there deviations from the intended intervention beyond what would be expected in usual practice?"),
    ("4.3", "D4_deviations", "Were important co-interventions balanced across intervention groups?"),
    ("5.1", "D5_missing_data", "Were outcome data available for all, or nearly all, participants?"),
    ("5.3", "D5_missing_data", "Were participants excluded due to missing data on intervention status or other variables needed for the analysis?"),
    ("5.4", "D5_missing_data", "Are the proportion of participants and reasons for missing data similar across interventions?"),
    ("6.1", "D6_measurement", "Could the outcome measure have been influenced by knowledge of the intervention received?"),
    ("6.2", "D6_measurement", "Were outcome assessors aware of the intervention received by study participants?"),
    ("6.3", "D6_measurement", "Were the methods of outcome assessment comparable across intervention groups?"),
    ("7.1", "D7_reported_result", "Is the reported effect estimate likely to be selected, on the basis of the results, from multiple outcome measurements within the outcome domain?"),
    ("7.2", "D7_reported_result", "Is the reported effect estimate likely to be selected from multiple analyses of the intervention-outcome relationship?"),
    ("7.3", "D7_reported_result", "Is the reported effect estimate likely to be selected from different subgroups?"),
)

_YES = frozenset({"Y", "PY"})
_NO = frozenset({"N", "PN"})


class RobinsIPreliminaryConsiderations(BaseModel):
    """Official ROBINS-I V2 Preliminary Considerations (P1, A, B, C, D)."""

    pre_specified_confounders: list[str] = Field(default_factory=list)
    numerical_result: str = ""
    result_details: str = ""
    outcome: str = "Primary Outcome"
    b1_attempted_confounding_control: str = "Y"
    b2_sufficient_confounding_concern: str = "NA"
    b3_inappropriate_outcome_measurement: str = "N"
    c1_participants_eligibility: str = ""
    c2_intervention_strategy: str = ""
    c3_comparator_strategy: str = ""
    c4_accounts_for_switches_deviations: bool = False
    information_sources: list[str] = Field(default_factory=list)
    additional_sources: str = ""


class ConfounderEvaluationRecord(BaseModel):
    """One row in the ROBINS-I V2 Confounding Factors Evaluation Table."""

    category: Literal["pre_specified", "study_specific"] = "pre_specified"
    confounding_factor: str
    measured_variables: str = ""
    controlled: Literal["Y", "N"] = "N"
    measured_validly_reliably: Literal["NA", "Y", "PY", "PN", "N", "NI"] = "NA"
    evidence_unnecessary: Literal["NA", "Y", "PY", "PN", "N"] = "NA"
    optional_bias_direction: str = ""
    verbatim_quote: str = ""
    page: Optional[int] = None
    comments: str = ""


class RobinsIDomainRating(BaseModel):
    domain: str
    rating: RobinsIRating
    algorithm_judgement: str = ""
    assessor_judgement: str = ""
    override_justification: str = ""
    predicted_direction_of_bias: str = ""
    domain_note: str = ""
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class RobinsIStudyInput(BaseModel):
    unique_id: str = ""
    study_id: str
    assessor: str = ""
    reference: str = ""
    outcome: str = "Primary Outcome"
    pdf_path: Optional[str] = None
    weight: float = 1.0
    version: Literal["v2", "v1"] = "v2"
    variant: Literal["A", "B"] = "A"
    pre_specified_confounders: list[str] = Field(default_factory=list)
    co_interventions: list[str] = Field(default_factory=list)
    preliminary: Optional[RobinsIPreliminaryConsiderations] = None
    confounding_factors: list[ConfounderEvaluationRecord] = Field(default_factory=list)

    @field_validator("weight")
    @classmethod
    def _validate_weight(cls, v: Any) -> float:
        num = float(v if v not in (None, "") else 1.0)
        if num < 0:
            raise ValueError("weight must be non-negative")
        return num


class RobinsIResult(BaseModel):
    unique_id: str = ""
    study_id: str
    assessor: str = ""
    reference: str = ""
    outcome: str
    weight: float = 1.0
    version: Literal["v2", "v1"] = "v2"
    variant: Literal["A", "B"] = "A"
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%Y/%m/%d %H.%M"))
    pre_specified_confounders: list[str] = Field(default_factory=list)
    co_interventions: list[str] = Field(default_factory=list)
    preliminary: RobinsIPreliminaryConsiderations = Field(default_factory=RobinsIPreliminaryConsiderations)
    confounding_factors: list[ConfounderEvaluationRecord] = Field(default_factory=list)
    early_critical_stop: bool = False
    early_critical_reason: str = ""
    domains: dict[str, RobinsIDomainRating]
    overall_rating: RobinsIRating
    algorithm_overall: str = ""
    assessor_overall: str = ""
    override_justification: str = ""
    predicted_direction_of_bias: str = ""
    additive_escalation_note: str = ""
    human_verified: bool = False
    human_override: str = ""


class _RobinsV2ExtractionResponse(BaseModel):
    """Extended structured payload for V2 extraction including preliminary B/C + confounders."""

    preliminary_b1: Optional[str] = None
    preliminary_b2: Optional[str] = None
    preliminary_b3: Optional[str] = None
    c1_participants: str = ""
    c2_intervention: str = ""
    c3_comparator: str = ""
    c4_accounts_for_switches_deviations: Optional[bool] = None
    confounding_factors: list[ConfounderEvaluationRecord] = Field(default_factory=list)
    answers: list[SignalingAnswer] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Early-Exit Gate & Conditional NA Gating (ROBINS-I V2)
# ---------------------------------------------------------------------------


def check_robins_i_v2_early_critical(
    prelim: Optional[RobinsIPreliminaryConsiderations],
) -> tuple[bool, str]:
    """Official Stage B screening gate short-circuiting to Critical risk of bias."""
    if prelim is None:
        return False, ""
    b1 = normalize_cochrane_answer(prelim.b1_attempted_confounding_control, allow_na=True)
    b2 = normalize_cochrane_answer(prelim.b2_sufficient_confounding_concern, allow_na=True)
    b3 = normalize_cochrane_answer(prelim.b3_inappropriate_outcome_measurement, allow_na=True)

    reasons: list[str] = []
    if b1 in _NO and b2 in _YES:
        reasons.append(
            f"B1={b1} (no attempt to control confounding) and B2={b2} (sufficient potential for confounding)."
        )
    if b3 in _YES:
        reasons.append(
            f"B3={b3} (method of measuring the outcome was inappropriate)."
        )
    if reasons:
        return True, " ".join(reasons)
    return False, ""


def apply_robins_i_v2_conditional_skips(
    variant: Literal["A", "B"],
    raw_answers: dict[str, str],
) -> dict[str, RobinsIV2Answer]:
    """Apply exact ROBINS-I V2 conditional ``NA`` gating and graded normalization."""
    var = "B" if str(variant).strip().upper() == "B" else "A"
    a: dict[str, RobinsIV2Answer] = {
        k: normalize_robins_v2_answer(v, question_id=k, variant=var)
        for k, v in (raw_answers or {}).items()
    }

    # Domain 1
    if var == "A":
        if a.get("1.1", "NI") in {"SN", "NI"}:
            a["1.2"] = "NA"
            a["1.3"] = "NA"
    else:
        if a.get("1.1", "NI") in _YES:
            a["1.4"] = "NA"
            if a.get("1.2", "NI") in {"SN", "NI"}:
                a["1.3"] = "NA"
        else:
            a["1.2"] = "NA"
            a["1.3"] = "NA"

    # Domain 2
    if a.get("2.1", "NI") in _YES:
        a["2.2"] = "NA"
        a["2.3"] = "NA"
    elif a.get("2.2", "NI") in _YES:
        a["2.3"] = "NA"

    # Domain 3
    if a.get("3.1", "NI") not in _YES:
        a["3.2"] = "NA"
    if a.get("3.3", "NI") not in _YES:
        a["3.4"] = "NA"
        a["3.5"] = "NA"
    elif a.get("3.4", "NI") not in _YES:
        a["3.5"] = "NA"

    part_a = _score_robins_v2_d3_part_a(a)
    part_b = _score_robins_v2_d3_part_b(a)
    if part_a != "Serious" and part_b != "Serious":
        a["3.6"] = "NA"
        a["3.7"] = "NA"
        a["3.8"] = "NA"
    elif a.get("3.6", "NI") in _YES:
        a["3.7"] = "NA"
        a["3.8"] = "NA"
    elif a.get("3.7", "NI") in _YES:
        a["3.8"] = "NA"

    # Domain 4
    q41 = a.get("4.1", "NI")
    q42 = a.get("4.2", "NI")
    q43 = a.get("4.3", "NI")
    if q41 in _YES and q42 in _YES and q43 in _YES:
        for qid in ("4.4", "4.5", "4.6", "4.7", "4.8", "4.9", "4.10", "4.11"):
            a[qid] = "NA"
    else:
        q44 = a.get("4.4", "NI")
        if q44 in {"Y", "PY", "NI"}:
            for qid in ("4.7", "4.8", "4.9", "4.10"):
                a[qid] = "NA"
            if a.get("4.5", "NI") in _NO:
                a["4.6"] = "NA"
                a["4.11"] = "NA"
        else:
            a["4.5"] = "NA"
            a["4.6"] = "NA"
            if a.get("4.7", "NI") in _YES:
                a["4.10"] = "NA"
                if a.get("4.8", "NI") in {"N", "PN", "NI"}:
                    a["4.9"] = "NA"
                    a["4.11"] = "NA"
                elif a.get("4.9", "NI") in _YES:
                    a["4.11"] = "NA"
            else:
                a["4.8"] = "NA"
                a["4.9"] = "NA"
                if a.get("4.10", "NI") in _YES:
                    a["4.11"] = "NA"

    # Domain 5
    if a.get("5.1", "NI") in _YES or a.get("5.2", "NI") in _NO:
        a["5.3"] = "NA"

    return a


# ---------------------------------------------------------------------------
# Exact ROBINS-I V2 Decision Trees (Nov 2025 Flowcharts)
# ---------------------------------------------------------------------------


def _v2_ans(answers: dict[str, str], qid: str, variant: str = "A") -> RobinsIV2Answer:
    return normalize_robins_v2_answer(answers.get(qid, "NI"), question_id=qid, variant=variant)


def score_robins_v2_domain1_variant_a(answers: dict[str, str]) -> RobinsIRating:
    """Domain 1 Variant A (ITT / baseline confounding only, 1.1-1.4)."""
    q11 = _v2_ans(answers, "1.1", "A")
    q12 = _v2_ans(answers, "1.2", "A")
    q13 = _v2_ans(answers, "1.3", "A")
    q14 = _v2_ans(answers, "1.4", "A")

    if q11 in {"SN", "NI"}:
        return "Critical" if q14 in _YES else "Serious"

    if q11 in _YES:
        if q13 in _YES:
            if q14 in _YES:
                return "Critical"
            return "Serious" if q12 in _YES else "Critical"
        # q13 in N/PN/NI
        if q12 in _YES:
            return "Serious" if q14 in _YES else ROBINS_I_V2_LOW_CONFOUNDING
        if q12 == "WN":
            return "Serious" if q14 in _YES else "Moderate"
        return "Serious"  # q12 in SN/NI

    # q11 == WN
    if q13 in _YES:
        if q14 in _YES:
            return "Critical"
        return "Serious" if q12 in _YES else "Critical"
    # q13 in N/PN/NI
    if q12 in {"Y", "PY", "WN"}:
        return "Serious" if q14 in _YES else "Moderate"
    return "Serious"


def score_robins_v2_domain1_variant_b(answers: dict[str, str]) -> RobinsIRating:
    """Domain 1 Variant B (Per-protocol / baseline + time-varying confounding, 1.1-1.5)."""
    q11 = _v2_ans(answers, "1.1", "B")
    q12 = _v2_ans(answers, "1.2", "B")
    q13 = _v2_ans(answers, "1.3", "B")
    q14 = _v2_ans(answers, "1.4", "B")
    q15 = _v2_ans(answers, "1.5", "B")

    if q11 not in _YES:
        if q14 in _YES:
            return "Critical"
        return "Critical" if q15 in _YES else "Serious"

    # q11 in Y/PY
    if q12 in {"SN", "NI"}:
        return "Critical" if q15 in _YES else "Serious"

    if q12 in _YES:
        if q13 in _YES:
            return "Serious" if q15 in _YES else ROBINS_I_V2_LOW_CONFOUNDING
        if q13 == "WN":
            return "Serious" if q15 in _YES else "Moderate"
        return "Serious"

    # q12 == WN
    if q13 in {"Y", "PY", "WN"}:
        return "Serious" if q15 in _YES else "Moderate"
    return "Serious"


def score_robins_v2_domain2(answers: dict[str, str]) -> RobinsIRating:
    """Domain 2: Bias in classification of interventions (2.1-2.5)."""
    q21 = _v2_ans(answers, "2.1")
    q22 = _v2_ans(answers, "2.2")
    q23 = _v2_ans(answers, "2.3")
    q24 = _v2_ans(answers, "2.4")
    q25 = _v2_ans(answers, "2.5")

    if q21 in _YES or q22 in _YES or q23 == "SY":
        tier = 0
    elif q23 in {"WY", "NI"}:
        tier = 1
    else:  # N/PN
        tier = 2

    if tier == 0:
        if q24 in _NO:
            stage = 0
        elif q24 in {"WY", "NI"}:
            stage = 1
        else:  # SY
            stage = 2
    elif tier == 1:
        if q24 in _NO:
            stage = 1
        elif q24 in {"WY", "NI"}:
            stage = 2
        else:  # SY
            return "Critical"
    else:  # tier == 2
        if q24 in _NO:
            stage = 2
        else:  # SY/WY/NI
            return "Critical"

    further_err = q25 not in _NO  # Y/PY/NI -> risk step up
    if stage == 0:
        return "Moderate" if further_err else "Low"
    if stage == 1:
        return "Serious" if further_err else "Moderate"
    return "Critical" if further_err else "Serious"


def _score_robins_v2_d3_part_a(answers: dict[str, str]) -> Literal["Low", "Moderate", "Serious"]:
    q31 = _v2_ans(answers, "3.1")
    q32 = _v2_ans(answers, "3.2")
    if q31 in _YES:
        return "Moderate" if q32 in _YES else "Low"
    if q31 in {"WN", "NI"}:
        return "Moderate"
    return "Serious"


def _score_robins_v2_d3_part_b(answers: dict[str, str]) -> Literal["Low", "Moderate", "Serious"]:
    q33 = _v2_ans(answers, "3.3")
    q34 = _v2_ans(answers, "3.4")
    q35 = _v2_ans(answers, "3.5")
    if q33 in _NO:
        return "Low"
    if q33 == "NI":
        return "Moderate"
    # q33 in Y/PY
    if q34 in _NO:
        return "Low"
    if q34 == "NI":
        return "Moderate"
    return "Serious" if q35 in _YES else "Moderate"


def score_robins_v2_domain3(answers: dict[str, str]) -> RobinsIRating:
    """Domain 3: Bias in selection of participants into the study or analysis (3.1-3.8)."""
    part_a = _score_robins_v2_d3_part_a(answers)
    part_b = _score_robins_v2_d3_part_b(answers)
    if part_a == "Low" and part_b == "Low":
        return "Low"
    if part_a != "Serious" and part_b != "Serious":
        return "Moderate"

    # At least one Serious -> Part C (3.6-3.8)
    q36 = _v2_ans(answers, "3.6")
    q37 = _v2_ans(answers, "3.7")
    q38 = _v2_ans(answers, "3.8")
    if q36 in _YES or q37 in _YES:
        return "Moderate"
    if q38 in _YES:
        return "Critical"
    return "Serious"


def score_robins_v2_domain4(answers: dict[str, str]) -> RobinsIRating:
    """Domain 4: Bias due to missing data (4.1-4.11)."""
    q41 = _v2_ans(answers, "4.1")
    q42 = _v2_ans(answers, "4.2")
    q43 = _v2_ans(answers, "4.3")
    if q41 in _YES and q42 in _YES and q43 in _YES:
        return "Low"

    q44 = _v2_ans(answers, "4.4")
    q45 = _v2_ans(answers, "4.5")
    q46 = _v2_ans(answers, "4.6")
    q47 = _v2_ans(answers, "4.7")
    q48 = _v2_ans(answers, "4.8")
    q49 = _v2_ans(answers, "4.9")
    q410 = _v2_ans(answers, "4.10")
    q411 = _v2_ans(answers, "4.11")
    has_evidence = q411 in _YES

    if q44 in {"Y", "PY", "NI"}:
        # Complete-case analysis branch
        if q45 in _NO:
            return "Low"
        if q46 in _YES:
            return "Low" if has_evidence else "Moderate"
        if q46 in {"WN", "NI"}:
            return "Moderate" if has_evidence else "Serious"
        return "Serious" if has_evidence else "Critical"

    # Non-complete-case analysis
    if q47 in _YES:
        # Imputation branch
        if q48 not in _YES:
            return "Serious"
        if q49 in _YES:
            return "Low"
        if q49 in {"WN", "NI"}:
            return "Moderate" if has_evidence else "Serious"
        return "Serious" if has_evidence else "Critical"

    # Alternative appropriate method branch (IPW / FIML)
    if q410 in _YES:
        return "Low"
    if q410 in {"WN", "NI"}:
        return "Moderate" if has_evidence else "Serious"
    return "Serious" if has_evidence else "Critical"


def score_robins_v2_domain5(answers: dict[str, str]) -> RobinsIRating:
    """Domain 5: Bias in measurement of the outcome (5.1-5.3)."""
    q51 = _v2_ans(answers, "5.1")
    q52 = _v2_ans(answers, "5.2")
    q53 = _v2_ans(answers, "5.3")

    if q51 in _YES:
        return "Serious"
    if q51 in _NO:
        if q52 in _NO:
            return "Low"
        if q53 in _NO:
            return "Low"
        if q53 == "SY":
            return "Serious"
        return "Moderate"  # WY/NI

    # q51 == NI
    if q52 in _NO:
        return "Moderate"
    return "Serious" if q53 == "SY" else "Moderate"


def score_robins_v2_domain6(answers: dict[str, str]) -> RobinsIRating:
    """Domain 6: Bias in selection of the reported result (6.1-6.4)."""
    q61 = _v2_ans(answers, "6.1")
    if q61 in _YES:
        return "Low"

    items = (_v2_ans(answers, "6.2"), _v2_ans(answers, "6.3"), _v2_ans(answers, "6.4"))
    n_yes = sum(1 for q in items if q in _YES)
    n_ni = sum(1 for q in items if q == "NI")
    if n_yes >= 2:
        return "Critical"
    if n_yes == 1 or n_ni == 3:
        return "Serious"
    if n_ni >= 1:
        return "Moderate"
    return "Low"


def score_robins_v2_overall(
    domain_ratings: dict[str, RobinsIRating | str],
    *,
    escalate_additive: bool = False,
) -> tuple[RobinsIRating, str]:
    """Official ROBINS-I V2 overall aggregation with optional additive escalation."""
    vals = [str(domain_ratings.get(d, "")) for d in ROBINS_I_V2_DOMAINS if domain_ratings.get(d)]
    if not vals:
        vals = [str(v) for v in domain_ratings.values() if v]
    if not vals:
        return "No information", ""

    if any(v == "Critical" for v in vals) or any(v == ROBINS_I_V2_SKIPPED for v in vals):
        return "Critical", ""

    n_serious = sum(1 for v in vals if v == "Serious")
    if n_serious >= 1:
        if n_serious >= 2:
            if escalate_additive:
                return "Critical", f"Escalated to Critical: {n_serious} Serious domains compound overall bias."
            return "Serious", f"Additive review candidate: {n_serious} Serious domains."
        return "Serious", ""

    if any(v == "No information" for v in vals):
        return "No information", ""

    n_mod = sum(1 for v in vals if v == "Moderate")
    if n_mod >= 1:
        if n_mod >= 2:
            if escalate_additive:
                return "Serious", f"Escalated to Serious: {n_mod} Moderate domains compound overall bias."
            return "Moderate", f"Additive review candidate: {n_mod} Moderate domains."
        return "Moderate", ""

    d1 = str(domain_ratings.get("D1_confounding", ""))
    others_low = all(
        str(domain_ratings.get(d, "Low")) == "Low"
        for d in ROBINS_I_V2_DOMAINS[1:]
        if domain_ratings.get(d)
    )
    if d1 == ROBINS_I_V2_LOW_CONFOUNDING and others_low:
        return ROBINS_I_V2_LOW_CONFOUNDING, ""
    if d1 == "Low" and others_low:
        return "Low", ""
    return ROBINS_I_V2_LOW_CONFOUNDING, ""


# ---------------------------------------------------------------------------
# Legacy ROBINS-I V1 (2016) Scoring Functions (Preserved for Compat)
# ---------------------------------------------------------------------------


def _ans(answers: dict[str, CochraneAnswer], qid: str) -> str:
    return normalize_cochrane_answer(answers.get(qid, "NI"))


def score_robins_domain1(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 1: Bias due to confounding."""
    q11 = _ans(answers, "1.1")
    q14 = _ans(answers, "1.4")
    q16 = _ans(answers, "1.6")
    if q11 in _NO and q16 in _NO:
        return "Low"
    if q14 in _NO:
        return "Critical" if q16 in _YES else "Serious"
    if q14 == "NI":
        return "No information" if q16 in _NO else "Serious"
    return "Serious" if q16 in _YES else "Moderate"


def score_robins_domain2(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 2: Bias in selection of participants."""
    q21 = _ans(answers, "2.1")
    q24 = _ans(answers, "2.4")
    if q21 in _NO and q24 in _YES:
        return "Low"
    if q21 in _YES and q24 in _NO:
        return "Serious"
    if q21 == "NI" and q24 == "NI":
        return "No information"
    if q21 in _YES or q24 in _NO:
        return "Moderate"
    return "No information"


def score_robins_domain3(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 3: Bias in classification of interventions."""
    q31 = _ans(answers, "3.1")
    q32 = _ans(answers, "3.2")
    q33 = _ans(answers, "3.3")
    if q31 in _YES and q32 in _YES and q33 in _NO:
        return "Low"
    if q33 in _YES:
        return "Critical" if q31 in _NO else "Serious"
    if q31 == "NI" or q32 == "NI" or q33 == "NI":
        return "No information" if q31 == "NI" else "Moderate"
    return "Moderate"


def score_robins_domain4(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 4: Bias due to deviations from intended interventions."""
    q41 = _ans(answers, "4.1")
    q43 = _ans(answers, "4.3")
    if q41 in _NO and q43 in _YES:
        return "Low"
    if q41 in _YES and q43 in _NO:
        return "Serious"
    if q41 == "NI" and q43 == "NI":
        return "No information"
    if q43 in _NO or q41 in _YES:
        return "Moderate"
    return "Low" if (q41 in _NO and q43 == "NI") else "Moderate"


def score_robins_domain5(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 5: Bias due to missing data."""
    q51 = _ans(answers, "5.1")
    q53 = _ans(answers, "5.3")
    q54 = _ans(answers, "5.4")
    if q51 in _YES and q53 in _NO:
        return "Low"
    if q51 in _NO and q54 in _NO:
        return "Serious"
    if q51 == "NI" and q53 == "NI":
        return "No information"
    if q53 in _YES or q54 in _NO:
        return "Serious" if q51 in _NO else "Moderate"
    return "Moderate"


def score_robins_domain6(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 6: Bias in measurement of outcomes."""
    q61 = _ans(answers, "6.1")
    q62 = _ans(answers, "6.2")
    q63 = _ans(answers, "6.3")
    if q63 in _NO:
        return "Serious"
    if q61 in _NO and q63 in _YES:
        return "Low"
    if q61 in _YES and q62 in _YES:
        return "Serious"
    if q61 == "NI" or q62 == "NI" or q63 == "NI":
        return "No information" if (q61 == "NI" and q63 == "NI") else "Moderate"
    return "Moderate"


def score_robins_domain7(answers: dict[str, Any]) -> RobinsIRating:
    """Legacy V1 Domain 7: Bias in selection of the reported result."""
    q71 = _ans(answers, "7.1")
    q72 = _ans(answers, "7.2")
    q73 = _ans(answers, "7.3")
    if sum(1 for q in (q71, q72, q73) if q in _YES) >= 2:
        return "Serious"
    if any(q in _YES for q in (q71, q72, q73)):
        return "Moderate"
    if all(q in _NO for q in (q71, q72, q73)):
        return "Low"
    if all(q == "NI" for q in (q71, q72, q73)):
        return "No information"
    return "Moderate"


def score_robins_overall(domain_ratings: dict[str, Any]) -> RobinsIRating:
    """Overall ROBINS-I rating supporting both V1 and V2 domain rating dicts."""
    keys = set(domain_ratings.keys())
    if keys & {"D2_classification", "D3_selection", "D4_missing_data", "D5_measurement", "D6_reported_result"} or (
        "D7_reported_result" not in keys and str(domain_ratings.get("D1_confounding", "")) == ROBINS_I_V2_LOW_CONFOUNDING
    ):
        overall, _ = score_robins_v2_overall(domain_ratings)
        return overall
    vals = [str(v) for v in domain_ratings.values()]
    if any(v == "Critical" for v in vals) or any(v == ROBINS_I_V2_SKIPPED for v in vals):
        return "Critical"
    if any(v == "Serious" for v in vals):
        return "Serious"
    if any(v == "No information" for v in vals):
        return "No information"
    if any(v == "Moderate" for v in vals):
        return "Moderate"
    if any(v == ROBINS_I_V2_LOW_CONFOUNDING for v in vals):
        return ROBINS_I_V2_LOW_CONFOUNDING
    return "Low"


# ---------------------------------------------------------------------------
# Unified Computation Entrypoint (V2 Default + Legacy V1 Auto-Compat)
# ---------------------------------------------------------------------------

_V2_ONLY_QIDS = frozenset(
    {
        "1.5",
        "2.2",
        "2.3",
        "2.5",
        "3.4",
        "3.5",
        "3.6",
        "3.7",
        "3.8",
        "4.2",
        "4.4",
        "4.5",
        "4.6",
        "4.7",
        "4.8",
        "4.9",
        "4.10",
        "4.11",
        "6.4",
    }
)
_V1_ONLY_QIDS = frozenset({"1.6", "7.1", "7.2", "7.3"})


def _should_use_v1_compat(
    version: Optional[str],
    answers: Sequence[SignalingAnswer],
    preliminary: Optional[RobinsIPreliminaryConsiderations],
    variant: Optional[str],
    confounding_factors: Sequence[ConfounderEvaluationRecord],
) -> bool:
    if version == "v1":
        return True
    qids = {a.question_id for a in answers}
    doms = {a.domain for a in answers if a.domain}
    has_v2_signals = bool(
        preliminary is not None
        or confounding_factors
        or (variant and variant.upper() == "B")
        or (qids & _V2_ONLY_QIDS)
        or (doms & {"D2_classification", "D6_reported_result"})
    )
    if has_v2_signals:
        return False
    if (qids & _V1_ONLY_QIDS) or ("D7_reported_result" in doms):
        return True
    return False


def compute_robins_i_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    outcome: str = "Primary Outcome",
    unique_id: str = "",
    assessor: str = "",
    reference: str = "",
    weight: float = 1.0,
    version: Literal["v2", "v1"] = "v2",
    variant: Literal["A", "B"] = "A",
    pre_specified_confounders: Sequence[str] = (),
    co_interventions: Sequence[str] = (),
    preliminary: Optional[RobinsIPreliminaryConsiderations] = None,
    confounding_factors: Sequence[ConfounderEvaluationRecord] = (),
    assessor_domain_overrides: Optional[dict[str, str]] = None,
    domain_override_justifications: Optional[dict[str, str]] = None,
    domain_directions: Optional[dict[str, str]] = None,
    domain_notes: Optional[dict[str, str]] = None,
    assessor_overall: str = "",
    override_justification: str = "",
    predicted_direction_of_bias: str = "",
    escalate_additive: bool = False,
    require_override_justification: bool = True,
) -> RobinsIResult:
    """Compute domain & overall ROBINS-I ratings deterministically (V2 default + V1 compat)."""
    uid = (unique_id or "").strip() or f"{study_id}__{outcome}"
    if preliminary is not None and preliminary.c4_accounts_for_switches_deviations:
        eff_variant: Literal["A", "B"] = "B"
    else:
        eff_variant = "B" if str(variant).strip().upper() == "B" else "A"

    prelim_obj = (
        preliminary.model_copy(
            update={
                "pre_specified_confounders": list(preliminary.pre_specified_confounders or pre_specified_confounders),
                "outcome": preliminary.outcome or outcome,
                "c4_accounts_for_switches_deviations": (eff_variant == "B"),
            }
        )
        if preliminary is not None
        else RobinsIPreliminaryConsiderations(
            pre_specified_confounders=list(pre_specified_confounders),
            outcome=outcome,
            c4_accounts_for_switches_deviations=(eff_variant == "B"),
        )
    )

    if _should_use_v1_compat(version, answers, preliminary, None if preliminary is None else eff_variant, confounding_factors):
        return _compute_legacy_v1(
            answers,
            unique_id=uid,
            study_id=study_id,
            assessor=assessor,
            reference=reference,
            outcome=outcome,
            weight=weight,
            pre_specified_confounders=pre_specified_confounders,
            co_interventions=co_interventions,
            preliminary=prelim_obj,
        )

    # Check Stage B Early-Exit Critical gate before scoring D1-D6
    early_stop, early_reason = check_robins_i_v2_early_critical(prelim_obj)
    if early_stop:
        domains = {
            dom: RobinsIDomainRating(
                domain=dom,
                rating=ROBINS_I_V2_SKIPPED,
                algorithm_judgement=ROBINS_I_V2_SKIPPED,
                assessor_judgement=ROBINS_I_V2_SKIPPED,
                domain_note=f"Skipped due to Stage B early Critical stop: {early_reason}",
                signaling_answers=[],
            )
            for dom in ROBINS_I_V2_DOMAINS
        }
        ov_clean = assessor_overall.strip()
        ov_just = override_justification.strip()
        if ov_clean and ov_clean != "Critical" and require_override_justification and not ov_just:
            raise ValueError(
                f"ROBINS-I V2 overall override (Critical -> {ov_clean}) requires a non-empty override_justification."
            )
        final_early_overall: Any = ov_clean if ov_clean else "Critical"
        return RobinsIResult(
            unique_id=uid,
            study_id=study_id,
            assessor=assessor,
            reference=reference,
            outcome=outcome,
            weight=float(weight),
            version="v2",
            variant=eff_variant,
            pre_specified_confounders=list(prelim_obj.pre_specified_confounders),
            co_interventions=list(co_interventions),
            preliminary=prelim_obj,
            confounding_factors=list(confounding_factors),
            early_critical_stop=True,
            early_critical_reason=early_reason,
            domains=domains,
            overall_rating=final_early_overall,
            algorithm_overall="Critical",
            assessor_overall=final_early_overall,
            override_justification=ov_just,
            predicted_direction_of_bias=predicted_direction_of_bias,
        )

    catalog = ROBINS_I_V2_QUESTIONS_B if eff_variant == "B" else ROBINS_I_V2_QUESTIONS_A
    raw_map: dict[str, str] = {}
    ans_by_qid: dict[str, SignalingAnswer] = {}
    for ans in answers:
        qid = str(ans.question_id).strip()
        raw_map[qid] = ans.answer
        ans_by_qid[qid] = ans

    gated_answers = apply_robins_i_v2_conditional_skips(eff_variant, raw_map)

    by_dom: dict[str, list[SignalingAnswer]] = {d: [] for d in ROBINS_I_V2_DOMAINS}
    for qid, dom, _qtext in catalog:
        norm_val = gated_answers.get(qid, "NI")
        orig = ans_by_qid.get(qid)
        if orig is not None:
            by_dom[dom].append(orig.model_copy(update={"answer": norm_val, "domain": dom}))
        elif norm_val == "NA":
            by_dom[dom].append(SignalingAnswer(question_id=qid, domain=dom, answer="NA"))

    d1_score = (
        score_robins_v2_domain1_variant_b(gated_answers)
        if eff_variant == "B"
        else score_robins_v2_domain1_variant_a(gated_answers)
    )
    algo_scores: dict[str, RobinsIRating] = {
        "D1_confounding": d1_score,
        "D2_classification": score_robins_v2_domain2(gated_answers),
        "D3_selection": score_robins_v2_domain3(gated_answers),
        "D4_missing_data": score_robins_v2_domain4(gated_answers),
        "D5_measurement": score_robins_v2_domain5(gated_answers),
        "D6_reported_result": score_robins_v2_domain6(gated_answers),
    }

    dom_overrides = assessor_domain_overrides or {}
    dom_justs = domain_override_justifications or {}
    dom_dirs = domain_directions or {}
    dom_notes = domain_notes or {}

    domains: dict[str, RobinsIDomainRating] = {}
    eff_scores: dict[str, str] = {}
    for dom in ROBINS_I_V2_DOMAINS:
        algo = algo_scores[dom]
        ovr = str(dom_overrides.get(dom, "") or "").strip()
        just = str(dom_justs.get(dom, "") or "").strip()
        if ovr and ovr != algo and require_override_justification and not just:
            raise ValueError(
                f"ROBINS-I V2 domain override on {dom} ({algo} -> {ovr}) requires a non-empty justification."
            )
        eff: Any = ovr if ovr else algo
        eff_scores[dom] = eff
        domains[dom] = RobinsIDomainRating(
            domain=dom,
            rating=eff,
            algorithm_judgement=algo,
            assessor_judgement=eff,
            override_justification=just,
            predicted_direction_of_bias=str(dom_dirs.get(dom, "") or ""),
            domain_note=str(dom_notes.get(dom, "") or ""),
            signaling_answers=by_dom[dom],
        )

    algo_overall, add_note = score_robins_v2_overall(eff_scores, escalate_additive=escalate_additive)
    ov_clean = assessor_overall.strip()
    ov_just = override_justification.strip()
    if ov_clean and ov_clean != algo_overall and require_override_justification and not ov_just:
        raise ValueError(
            f"ROBINS-I V2 overall override ({algo_overall} -> {ov_clean}) requires a non-empty override_justification."
        )
    final_overall: Any = ov_clean if ov_clean else algo_overall

    # Auto-populate confounding evaluation table stubs from pre_specified_confounders if empty
    cf_rows = list(confounding_factors)
    if not cf_rows and prelim_obj.pre_specified_confounders:
        cf_rows = [
            ConfounderEvaluationRecord(category="pre_specified", confounding_factor=cf)
            for cf in prelim_obj.pre_specified_confounders
        ]

    return RobinsIResult(
        unique_id=uid,
        study_id=study_id,
        assessor=assessor,
        reference=reference,
        outcome=outcome,
        weight=float(weight),
        version="v2",
        variant=eff_variant,
        pre_specified_confounders=list(prelim_obj.pre_specified_confounders),
        co_interventions=list(co_interventions),
        preliminary=prelim_obj,
        confounding_factors=cf_rows,
        early_critical_stop=False,
        early_critical_reason="",
        domains=domains,
        overall_rating=final_overall,
        algorithm_overall=algo_overall,
        assessor_overall=final_overall,
        override_justification=override_justification,
        predicted_direction_of_bias=predicted_direction_of_bias,
        additive_escalation_note=add_note,
    )


def _compute_legacy_v1(
    answers: Sequence[SignalingAnswer],
    *,
    unique_id: str,
    study_id: str,
    assessor: str,
    reference: str,
    outcome: str,
    weight: float,
    pre_specified_confounders: Sequence[str],
    co_interventions: Sequence[str],
    preliminary: RobinsIPreliminaryConsiderations,
) -> RobinsIResult:
    ans_map: dict[str, CochraneAnswer] = {}
    q_to_dom = {qid: dom for qid, dom, _ in ROBINS_I_QUESTIONS}
    by_dom: dict[str, list[SignalingAnswer]] = {
        "D1_confounding": [],
        "D2_selection": [],
        "D3_classification": [],
        "D4_deviations": [],
        "D5_missing_data": [],
        "D6_measurement": [],
        "D7_reported_result": [],
    }
    for ans in answers:
        norm: Any = normalize_cochrane_answer(ans.answer)
        ans_map[ans.question_id] = norm
        dom = ans.domain or q_to_dom.get(ans.question_id, "")
        cleaned = ans.model_copy(update={"answer": norm, "domain": dom})
        if dom in by_dom:
            by_dom[dom].append(cleaned)

    d_scores: dict[str, RobinsIRating] = {
        "D1_confounding": score_robins_domain1(ans_map),
        "D2_selection": score_robins_domain2(ans_map),
        "D3_classification": score_robins_domain3(ans_map),
        "D4_deviations": score_robins_domain4(ans_map),
        "D5_missing_data": score_robins_domain5(ans_map),
        "D6_measurement": score_robins_domain6(ans_map),
        "D7_reported_result": score_robins_domain7(ans_map),
    }
    overall = score_robins_overall(d_scores)
    domains = {
        dom: RobinsIDomainRating(
            domain=dom,
            rating=d_scores[dom],
            algorithm_judgement=d_scores[dom],
            assessor_judgement=d_scores[dom],
            signaling_answers=by_dom[dom],
        )
        for dom in d_scores
    }
    return RobinsIResult(
        unique_id=unique_id,
        study_id=study_id,
        assessor=assessor,
        reference=reference,
        outcome=outcome,
        weight=float(weight),
        version="v1",
        variant="A",
        pre_specified_confounders=list(pre_specified_confounders),
        co_interventions=list(co_interventions),
        preliminary=preliminary,
        domains=domains,
        overall_rating=overall,
        algorithm_overall=overall,
        assessor_overall=overall,
    )


def compute_robins_i_weighted_summary(
    results: Sequence[RobinsIResult],
    *,
    variant_filter: Optional[Literal["A", "B"]] = None,
) -> dict[str, dict[str, float]]:
    """Compute weight-adjusted 1-decimal percentages per domain + overall (Variant A / B)."""
    subset = [
        r for r in results
        if variant_filter is None or r.variant == variant_filter
    ]
    total_w = sum(float(r.weight) for r in subset)
    buckets = ("Low", "Moderate", "Serious", "Critical", "No information")
    summary: dict[str, dict[str, float]] = {}

    cols = [*ROBINS_I_V2_DOMAINS, "Overall"]
    for col in cols:
        if total_w <= 0:
            summary[col] = {b: 0.0 for b in buckets}
            summary[col]["n"] = 0
            summary[col]["total_weight"] = 0.0
            continue
        counts = {b: 0.0 for b in buckets}
        for r in subset:
            w = float(r.weight)
            if col == "Overall":
                raw_val = str(r.assessor_overall or r.overall_rating)
            else:
                dom_obj = r.domains.get(col)
                raw_val = str(dom_obj.assessor_judgement or dom_obj.rating) if dom_obj else ""
            if raw_val in {"Low", ROBINS_I_V2_LOW_CONFOUNDING}:
                counts["Low"] += w
            elif raw_val == ROBINS_I_V2_SKIPPED:
                counts["Critical"] += w
            elif raw_val in counts:
                counts[raw_val] += w
        summary[col] = {b: round((counts[b] / total_w) * 100.0, 1) for b in buckets}
        summary[col]["n"] = len(subset)
        summary[col]["total_weight"] = round(total_w, 4)
    return summary


# ---------------------------------------------------------------------------
# LLM Assessor Wrapper
# ---------------------------------------------------------------------------


class RobinsIAssessor:
    """Outcome-level ROBINS-I V2 assessor injecting protocol confounders & estimand routing."""

    def __init__(
        self,
        *,
        llm_client: Optional[LLMClient] = None,
        parse_cache: Optional[DoclingParseCache] = None,
        project_dir: Optional[Path | str] = None,
        study_spec: Optional[StudySpec] = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> None:
        self.llm = llm_client or LLMClient(default_stage="appraisal")
        self.parse_cache = parse_cache or DoclingParseCache(resolve_cache_db_path(project_dir))
        self.study_spec = study_spec
        self.parser_fn = parser_fn
        fallback = (
            "You are a ROBINS-I V2 (Nov 2025) signaling extractor routed to EXTRACTION_MODEL.\n"
            "Evaluate Preliminary Considerations B1-B3 & C1-C4, extract confounding factor evidence against "
            "the PRE-SPECIFIED CONFOUNDERS from study_spec.json, and answer each 6-domain signalling question.\n"
            "Use WN/SN where indicated on Domain 1/3/4 and SY/WY where indicated on Domain 2/5.\n"
            "Never compute domain or overall bias judgements; cite exact verbatim_quote and integer page."
        )
        self._system_prompt = load_appraisal_prompt("robins-i-appraisal", fallback)

    def resolve_confounders_and_cointerventions(
        self, study: RobinsIStudyInput
    ) -> tuple[list[str], list[str]]:
        confounders = list(study.pre_specified_confounders)
        if not confounders and study.preliminary is not None:
            confounders = list(study.preliminary.pre_specified_confounders)
        if not confounders and self.study_spec is not None:
            confounders = list(self.study_spec.pre_specified_confounders)

        co_int = list(study.co_interventions)
        if not co_int and self.study_spec is not None:
            co_int = list(self.study_spec.co_interventions)
        return confounders, co_int

    def _build_user_prompt(
        self,
        study: RobinsIStudyInput,
        parsed: CachedPDFParse,
    ) -> tuple[str, list[str], list[str]]:
        confounders, co_int = self.resolve_confounders_and_cointerventions(study)
        conf_str = ", ".join(confounders) if confounders else "None specified in protocol"
        co_str = ", ".join(co_int) if co_int else "None specified in protocol"
        variant = "B" if (
            study.variant == "B"
            or (study.preliminary is not None and study.preliminary.c4_accounts_for_switches_deviations)
        ) else "A"
        catalog = ROBINS_I_V2_QUESTIONS_B if variant == "B" else ROBINS_I_V2_QUESTIONS_A
        q_lines = "\n".join(f"- [{dom}] {qid}: {qtext}" for qid, dom, qtext in catalog)
        extra = [
            (
                "PROTOCOL DOMAIN 1 PRE-SPECIFIED CONFOUNDERS & CO-INTERVENTIONS",
                f"pre_specified_confounders: {conf_str}\nco_interventions: {co_str}",
            )
        ]
        context = build_appraisal_context(parsed, extra_sections=extra)
        prompt = (
            f"=== ROBINS-I V2 APPRAISAL ({study.version.upper()} Variant {variant}): "
            f"{study.study_id} | OUTCOME: {study.outcome} ===\n"
            f"MANDATORY DOMAIN 1 CONFOUNDERS TO CHECK: {conf_str}\n"
            f"CO-INTERVENTIONS / PROTOCOL DEVIATIONS TO NOTE: {co_str}\n\n"
            f"Return one SignalingAnswer per question_id:\n{q_lines}\n\n"
            + context
        )
        return prompt, confounders, co_int

    async def aassess_study(
        self,
        study: RobinsIStudyInput,
        *,
        parsed: Optional[CachedPDFParse] = None,
    ) -> RobinsIResult:
        # Allow immediate Stage B short-circuit without calling LLM if prelim already triggers Critical
        confounders, co_int = self.resolve_confounders_and_cointerventions(study)
        early_stop, _ = check_robins_i_v2_early_critical(study.preliminary)
        if early_stop and study.version == "v2":
            return compute_robins_i_from_signaling(
                [],
                unique_id=study.unique_id,
                study_id=study.study_id,
                assessor=study.assessor,
                reference=study.reference,
                outcome=study.outcome,
                weight=study.weight,
                version="v2",
                variant=study.variant,
                pre_specified_confounders=confounders,
                co_interventions=co_int,
                preliminary=study.preliminary,
                confounding_factors=study.confounding_factors,
            )

        if parsed is None:
            if not study.pdf_path:
                raise ValueError(f"RobinsIStudyInput for {study.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(study.pdf_path, parser_fn=self.parser_fn)

        user_prompt, confounders, co_int = self._build_user_prompt(study, parsed)
        resp = await aquery_structured_compat(
            self.llm,
            self._system_prompt,
            user_prompt,
            SignalingBatchResponse,
            stage="appraisal",
        )
        verified = verify_signaling_answers(resp.answers, parsed)
        return compute_robins_i_from_signaling(
            verified,
            unique_id=study.unique_id,
            study_id=study.study_id,
            assessor=study.assessor,
            reference=study.reference,
            outcome=study.outcome,
            weight=study.weight,
            version=study.version,
            variant=study.variant,
            pre_specified_confounders=confounders,
            co_interventions=co_int,
            preliminary=study.preliminary,
            confounding_factors=study.confounding_factors,
        )

    async def aassess_batch(
        self,
        studies: Sequence[RobinsIStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[RobinsIResult]:
        limit = resolve_max_concurrency(max_concurrency)
        prepared: list[tuple[RobinsIStudyInput, Optional[CachedPDFParse]]] = []
        for st in studies:
            early_stop, _ = check_robins_i_v2_early_critical(st.preliminary)
            if early_stop and st.version == "v2" and not st.pdf_path:
                prepared.append((st, None))
                continue
            if not st.pdf_path:
                raise ValueError(f"RobinsIStudyInput for {st.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(st.pdf_path, parser_fn=self.parser_fn)
            prepared.append((st, parsed))

        async def _worker(item: tuple[RobinsIStudyInput, Optional[CachedPDFParse]]) -> RobinsIResult:
            st, parsed = item
            return await self.aassess_study(st, parsed=parsed)

        return await run_bounded_async(prepared, _worker, max_concurrency=limit)

    def assess_batch(
        self,
        studies: Sequence[RobinsIStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[RobinsIResult]:
        return run_coro_sync(self.aassess_batch(studies, max_concurrency=max_concurrency))


def export_robins_i_outputs(
    results: Sequence[RobinsIResult],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/robins_i_results.json`` and extended ``audit_exports/robins_i_review.csv``."""
    v_str = "v1" if results and all(r.version == "v1" for r in results) else "v2"
    weighted = {
        "variant_a": compute_robins_i_weighted_summary(results, variant_filter="A"),
        "variant_b": compute_robins_i_weighted_summary(results, variant_filter="B"),
        "all": compute_robins_i_weighted_summary(results),
    }
    meta_payload = {
        "schema_version": "2.0" if v_str == "v2" else "1.0",
        "tool": "robins_i",
        "version": v_str,
        "locked": bool(locked),
        "study_count": len(results),
        "weighted_summary": weighted,
        "results": [r.model_dump(mode="json") for r in results],
    }
    saved_meta = save_appraisal_meta(meta_payload, meta_path)

    rows: list[dict[str, Any]] = []
    for res in results:
        uid = res.unique_id or f"{res.study_id}__{res.outcome}"
        for dom_key, dom_obj in res.domains.items():
            sig_summary = "; ".join(f"{a.question_id}={a.answer}" for a in dom_obj.signaling_answers)
            first_q = next((a for a in dom_obj.signaling_answers if a.verbatim_quote), None)
            algo_r = dom_obj.algorithm_judgement or dom_obj.rating
            ass_r = dom_obj.assessor_judgement or dom_obj.rating
            rows.append(
                {
                    "unique_id": uid,
                    "study_id": res.study_id,
                    "outcome": res.outcome,
                    "tool": "robins_i",
                    "effect_or_variant": f"Variant_{res.variant}",
                    "weight": res.weight,
                    "domain_or_item": dom_key,
                    "ai_rating": ass_r,
                    "algorithm_rating": algo_r,
                    "assessor_override": ass_r if ass_r != algo_r else "",
                    "overall_rating": res.assessor_overall or res.overall_rating,
                    "predicted_direction": dom_obj.predicted_direction_of_bias or res.predicted_direction_of_bias,
                    "signaling_summary": sig_summary,
                    "verbatim_quote": first_q.verbatim_quote if first_q else "",
                    "page": "" if (first_q is None or first_q.page is None) else first_q.page,
                    "human_verified": "true" if res.human_verified else "false",
                    "human_override": res.human_override,
                    "override_justification": dom_obj.override_justification or res.override_justification,
                    "reviewer_notes": dom_obj.domain_note,
                }
            )
    saved_csv = export_appraisal_review_csv(rows, csv_path, fieldnames=ROB_EXTENDED_REVIEW_COLUMNS)
    return saved_meta, saved_csv
