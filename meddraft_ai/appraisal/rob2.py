"""Outcome-level Cochrane RoB 2 critical appraisal with ``ROB2_IRPG_beta_v9.xlsm`` parity.

Implements the official Revised Cochrane risk-of-bias tool for randomized
trials (Higgins JPT, Savovic J, Page MJ, Sterne JAC, 2019; ``riskofbias.info``)
with complete VBA macro / workbook parity for individually randomized
parallel-group trials:
- Preliminary metadata matching ``Results`` cols A-M (``unique_id`` case-insensitive
  key, ``assessor``, ``study_design``, ``experimental``, ``comparator``, ``outcome``,
  ``effect_of_interest`` ITT vs Per-Protocol + ``adhering_deviations``, numeric
  ``weight``, ``sources``, ``timestamp``).
- Automatic conditional ``NA`` gating (``apply_rob2_conditional_skips``).
- Exact decision trees for D1, D2-ITT (2.1-2.7), D2-PP (2.1-2.6), D3, D4, D5,
  and Overall (with separate ``algorithm_judgement`` vs ``assessor_judgement``,
  ``override_justification``, optional multi-domain escalation, and predicted
  direction of bias).
- 85-column ``ROB2_IRPG_beta_v9.xlsm`` importer (``import_rob2_xlsm``) and
  weight-adjusted 1-decimal ITT / PP percentage summary computation.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

import openpyxl
from pydantic import BaseModel, Field, field_validator

from meddraft_ai.core.async_runner import (
    resolve_max_concurrency,
    run_bounded_async,
    run_coro_sync,
)
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.extraction.parse_cache import CachedPDFParse, DoclingParseCache, resolve_cache_db_path
from meddraft_ai.search.clinicaltrials import get_study as fetch_ctg_study
from .common import (
    ROB_EXTENDED_REVIEW_COLUMNS,
    RoB2Answer,
    SignalingAnswer,
    SignalingBatchResponse,
    aquery_structured_compat,
    build_appraisal_context,
    export_appraisal_review_csv,
    load_appraisal_prompt,
    normalize_cochrane_answer,
    save_appraisal_meta,
    verify_signaling_answers,
)


RoB2Judgement = Literal["Low", "Some concerns", "High"]
RoB2EffectType = Literal["assignment", "adhering"]
RoB2StudyDesign = Literal["parallel", "cluster", "crossover"]

AIM_ITT = "assignment to intervention (the 'intention-to-treat' effect)"
AIM_PP = "adhering to intervention (the 'per-protocol' effect)"

ROB2_DOMAINS: tuple[str, ...] = (
    "D1_randomization",
    "D2_deviations",
    "D3_missing_data",
    "D4_measurement",
    "D5_reported_result",
)

ROB2_DOMAIN_LABELS: dict[str, str] = {
    "D1_randomization": "Domain 1: Risk of bias arising from the randomization process",
    "D2_deviations": "Domain 2: Risk of bias due to deviations from the intended interventions",
    "D3_missing_data": "Domain 3: Risk of bias due to missing outcome data",
    "D4_measurement": "Domain 4: Risk of bias in measurement of the outcome",
    "D5_reported_result": "Domain 5: Risk of bias in selection of the reported result",
}

ROB2_ADHERING_DEVIATIONS: tuple[str, ...] = (
    "occurrence of non-protocol interventions",
    "failures in implementing the intervention",
    "non-adherence to assigned intervention",
)

ROB2_BIAS_DIRECTIONS: tuple[str, ...] = (
    "NA",
    "Favours experimental",
    "Favours comparator",
    "Towards null",
    "Away from null",
    "Unpredictable",
)

# Exact 1-based column map matching `ROB2_IRPG_beta_v9.xlsm` `Results` sheet (Cols A..CG)
ROB2_XLSM_COLUMNS_85: dict[int, str] = {
    1: "time", 2: "unique_id", 3: "assessor", 4: "study_id", 5: "reference",
    6: "experimental", 7: "comparator", 8: "outcome", 9: "results_text",
    10: "aim", 11: "adhering_deviations", 12: "weight", 13: "sources",
    # Domain 1: Randomization process (Cols N..W)
    14: "q1_1", 15: "q1_2", 16: "note_1_1_2", 17: "q1_3", 18: "note_1_3",
    19: "d1_algorithm", 20: "d1_judgement", 21: "d1_note",
    22: "d1_direction", 23: "d1_direction_note",
    # Domain 2: Deviations from intended interventions (Cols X..AO)
    24: "q2_1", 25: "q2_2", 26: "note_2_1_2", 27: "q2_3", 28: "note_2_3",
    29: "q2_4", 30: "note_2_4", 31: "q2_5", 32: "note_2_5", 33: "q2_6",
    34: "note_2_6", 35: "q2_7", 36: "note_2_7", 37: "d2_algorithm",
    38: "d2_judgement", 39: "d2_note", 40: "d2_direction", 41: "d2_direction_note",
    # Domain 3: Missing outcome data (Cols AP..BB)
    42: "q3_1", 43: "note_3_1", 44: "q3_2", 45: "note_3_2", 46: "q3_3",
    47: "note_3_3_4", 48: "q3_4", 49: "note_3_4_unused", 50: "d3_algorithm",
    51: "d3_judgement", 52: "d3_note", 53: "d3_direction", 54: "d3_direction_note",
    # Domain 4: Measurement of the outcome (Cols BC..BQ)
    55: "q4_1", 56: "note_4_1", 57: "q4_2", 58: "note_4_2", 59: "q4_3",
    60: "note_4_3", 61: "q4_4", 62: "note_4_4_5", 63: "q4_5",
    64: "note_4_5_unused", 65: "d4_algorithm", 66: "d4_judgement", 67: "d4_note",
    68: "d4_direction", 69: "d4_direction_note",
    # Domain 5: Selection of the reported result (Cols BR..CB)
    70: "q5_1", 71: "note_5_1", 72: "q5_2", 73: "note_5_2", 74: "q5_3",
    75: "note_5_3", 76: "d5_algorithm", 77: "d5_judgement", 78: "d5_note",
    79: "d5_direction", 80: "d5_direction_note",
    # Overall Bias (Cols CC..CG)
    81: "overall_algorithm", 82: "overall_judgement", 83: "overall_note",
    84: "overall_direction", 85: "overall_direction_note",
}

ROB2_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("1.1", "D1_randomization", "Was the allocation sequence random?"),
    ("1.2", "D1_randomization", "Was the allocation sequence concealed until participants were enrolled and assigned to interventions?"),
    ("1.3", "D1_randomization", "Did baseline differences between intervention groups suggest a problem with the randomization process?"),
    ("2.1", "D2_deviations", "Were participants aware of their assigned intervention during the trial?"),
    ("2.2", "D2_deviations", "Were carers and people delivering the interventions aware of participants' assigned intervention during the trial?"),
    ("2.3", "D2_deviations", "If Y/PY/NI to 2.1 or 2.2: Were there deviations from the intended intervention that arose because of the trial context?"),
    ("2.4", "D2_deviations", "If Y/PY to 2.3: Were these deviations likely to have affected the outcome?"),
    ("2.5", "D2_deviations", "If Y/PY/NI to 2.4: Were these deviations from intended intervention balanced between groups?"),
    ("2.6", "D2_deviations", "Was an appropriate analysis used to estimate the effect of assignment to intervention (e.g., intention-to-treat)?"),
    ("2.7", "D2_deviations", "If N/PN/NI to 2.6: Was there potential for a substantial impact (on the result) of the failure to analyse participants in the group to which they were randomized?"),
    ("3.1", "D3_missing_data", "Were data for this outcome available for all, or nearly all, participants randomized?"),
    ("3.2", "D3_missing_data", "If N/PN/NI to 3.1: Is there evidence that the result was not biased by missing outcome data?"),
    ("3.3", "D3_missing_data", "If N/PN to 3.2: Could missingness in the outcome depend on its true value?"),
    ("3.4", "D3_missing_data", "If Y/PY/NI to 3.3: Is it likely that missingness in the outcome depended on its true value?"),
    ("4.1", "D4_measurement", "Was the method of measuring the outcome inappropriate?"),
    ("4.2", "D4_measurement", "Could measurement or ascertainment of the outcome have differed between intervention groups?"),
    ("4.3", "D4_measurement", "If N/PN/NI to 4.1 and 4.2: Were outcome assessors aware of the intervention received by study participants?"),
    ("4.4", "D4_measurement", "If Y/PY/NI to 4.3: Could assessment of the outcome have been influenced by knowledge of intervention received?"),
    ("4.5", "D4_measurement", "If Y/PY/NI to 4.4: Is it likely that assessment of the outcome was influenced by knowledge of intervention received?"),
    ("5.1", "D5_reported_result", "Were the data that produced this result analysed in accordance with a pre-specified analysis plan that was finalized before unblinded outcome data were available for analysis?"),
    ("5.2", "D5_reported_result", "Is the numerical result being assessed likely to have been selected, on the basis of the results, from multiple eligible outcome measurements within the outcome domain?"),
    ("5.3", "D5_reported_result", "Is the numerical result being assessed likely to have been selected, on the basis of the results, from multiple eligible analyses of the data?"),
)

ROB2_QUESTIONS_PP: tuple[tuple[str, str, str], ...] = (
    *ROB2_QUESTIONS[:3],
    ("2.1", "D2_deviations", "Were participants aware of their assigned intervention during the trial?"),
    ("2.2", "D2_deviations", "Were carers and people delivering the interventions aware of participants' assigned intervention during the trial?"),
    ("2.3", "D2_deviations", "[If applicable] If Y/PY/NI to 2.1 or 2.2: Were important non-protocol interventions balanced across intervention groups?"),
    ("2.4", "D2_deviations", "[If applicable] Were there failures in implementing the intervention that could have affected the outcome?"),
    ("2.5", "D2_deviations", "[If applicable] Was there non-adherence to the assigned intervention regimen that could have affected participants' outcomes?"),
    ("2.6", "D2_deviations", "If N/PN/NI to 2.3, or Y/PY/NI to 2.4 or 2.5: Was an appropriate analysis used to estimate the effect of adhering to the intervention?"),
    *ROB2_QUESTIONS[10:],
)


def normalize_rob2_aim(raw: Any) -> RoB2EffectType:
    """Normalize ITT / per-protocol aim labels into ``'assignment'`` or ``'adhering'``."""
    low = str(raw or "").strip().lower()
    if any(tok in low for tok in ("adher", "per-protocol", "per protocol", "pp")):
        return "adhering"
    return "assignment"


def _aim_display_text(effect_of_interest: RoB2EffectType) -> str:
    return AIM_PP if effect_of_interest == "adhering" else AIM_ITT


class RoB2DomainRating(BaseModel):
    domain: str
    rating: RoB2Judgement
    algorithm_judgement: str = ""
    assessor_judgement: str = ""
    override_justification: str = ""
    domain_note: str = ""
    predicted_direction_of_bias: str = ""
    direction_note: str = ""
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class RoB2StudyInput(BaseModel):
    unique_id: str = ""
    study_id: str
    assessor: str = ""
    reference: str = ""
    study_design: RoB2StudyDesign = "parallel"
    experimental: str = ""
    comparator: str = ""
    outcome: str = "Primary Outcome"
    results_text: str = ""
    pdf_path: Optional[str] = None
    nct_id: Optional[str] = None
    effect_type: str = "assignment"
    effect_of_interest: Optional[str] = None
    adhering_deviations: list[str] = Field(default_factory=list)
    weight: float = 1.0
    sources: list[str] = Field(default_factory=list)

    @field_validator("weight")
    @classmethod
    def _validate_weight(cls, v: Any) -> float:
        num = float(v if v not in (None, "") else 1.0)
        if num < 0:
            raise ValueError("weight must be non-negative")
        return num

    def resolved_effect(self) -> RoB2EffectType:
        return normalize_rob2_aim(self.effect_of_interest or self.effect_type)


class RoB2Result(BaseModel):
    unique_id: str = ""
    study_id: str
    assessor: str = ""
    reference: str = ""
    study_design: RoB2StudyDesign = "parallel"
    experimental: str = ""
    comparator: str = ""
    outcome: str
    results_text: str = ""
    effect_of_interest: RoB2EffectType = "assignment"
    aim: str = AIM_ITT
    adhering_deviations: list[str] = Field(default_factory=list)
    weight: float = 1.0
    sources: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%Y/%m/%d %H.%M"))
    domains: dict[str, RoB2DomainRating]
    overall_rating: RoB2Judgement
    algorithm_overall: str = ""
    assessor_overall: str = ""
    overall_note: str = ""
    override_justification: str = ""
    predicted_direction_of_bias: str = ""
    overall_direction_note: str = ""
    multiple_some_concerns_note: bool = False
    protocol_linked: bool = False
    protocol_summary: str = ""
    human_verified: bool = False
    human_override: str = ""


_YES = frozenset({"Y", "PY"})
_NO = frozenset({"N", "PN"})
_RISK_ORDER = {"Low": 0, "Some concerns": 1, "High": 2}


def _worst_rob2(a: RoB2Judgement, b: RoB2Judgement) -> RoB2Judgement:
    return a if _RISK_ORDER[a] >= _RISK_ORDER[b] else b


def _normalize_qid(qid: str) -> str:
    s = str(qid or "").strip()
    if s.lower().startswith("q"):
        s = s[1:]
    return s.replace("_", ".")


def _get_ans(answers: dict[str, Any], qid: str, *, allow_na: bool = True) -> str:
    val = answers.get(qid)
    if val is None:
        val = answers.get("q" + qid.replace(".", "_"), "NI")
    return normalize_cochrane_answer(val, allow_na=allow_na)


# ---------------------------------------------------------------------------
# Conditional NA Gating (UserForm3.Ans21_Change..Ans44_Change)
# ---------------------------------------------------------------------------


def apply_rob2_conditional_skips(
    effect_of_interest: str,
    raw_answers: dict[str, Any],
) -> dict[str, RoB2Answer]:
    """Deterministically set inapplicable downstream signalling items to ``NA``."""
    eff = normalize_rob2_aim(effect_of_interest)
    a: dict[str, str] = {}
    for k, v in (raw_answers or {}).items():
        nk = _normalize_qid(k)
        a[nk] = normalize_cochrane_answer(v, allow_na=True)

    # Domain 2 conditional skips
    if eff == "assignment":
        if a.get("2.1", "NI") in _NO and a.get("2.2", "NI") in _NO:
            a["2.3"] = a["2.4"] = a["2.5"] = "NA"
        elif a.get("2.3", "NI") not in _YES:
            a["2.4"] = a["2.5"] = "NA"
        elif a.get("2.4", "NI") in _NO:
            a["2.5"] = "NA"
        if a.get("2.6", "NI") in _YES:
            a["2.7"] = "NA"
    else:
        # Per-protocol: 2.7 hidden / NA
        a["2.7"] = "NA"
        if a.get("2.1", "NI") in _NO and a.get("2.2", "NI") in _NO:
            a["2.3"] = "NA"
        q23 = a.get("2.3", "NI")
        q24 = a.get("2.4", "NI")
        q25 = a.get("2.5", "NI")
        needs_2_6 = (
            q23 in {"N", "PN", "NI"}
            or q24 in {"Y", "PY", "NI"}
            or q25 in {"Y", "PY", "NI"}
        )
        if not needs_2_6 and q24 in {"N", "PN", "NA"} and q25 in {"N", "PN", "NA"}:
            a["2.6"] = "NA"

    # Domain 3 conditional skips
    if a.get("3.1", "NI") in _YES:
        a["3.2"] = a["3.3"] = a["3.4"] = "NA"
    elif a.get("3.2", "NI") in _YES:
        a["3.3"] = a["3.4"] = "NA"
    elif a.get("3.3", "NI") in _NO:
        a["3.4"] = "NA"

    # Domain 4 conditional skips
    if a.get("4.1", "NI") in _YES or a.get("4.2", "NI") in _YES:
        a["4.3"] = a["4.4"] = a["4.5"] = "NA"
    elif a.get("4.3", "NI") in _NO:
        a["4.4"] = a["4.5"] = "NA"
    elif a.get("4.4", "NI") in _NO:
        a["4.5"] = "NA"

    return a  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Exact RoB 2.0 Decision Trees (UserForm3.SugButton1_Click..6_Click)
# ---------------------------------------------------------------------------


def score_rob2_domain1(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 1 (Randomization process) decision tree."""
    q11 = _get_ans(answers, "1.1", allow_na=False)
    q12 = _get_ans(answers, "1.2", allow_na=False)
    q13 = _get_ans(answers, "1.3", allow_na=False)

    if q12 in _NO:
        return "High"
    if q12 in _YES:
        if q11 in {"Y", "PY", "NI"}:
            return "Some concerns" if q13 in _YES else "Low"
        # q11 in N/PN
        return "Some concerns"
    # q12 == NI
    return "High" if q13 in _YES else "Some concerns"


def score_rob2_domain2_itt(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 2 (Effect of assignment — ITT, 2.1-2.7)."""
    q21 = _get_ans(answers, "2.1")
    q22 = _get_ans(answers, "2.2")
    q23 = _get_ans(answers, "2.3")
    q24 = _get_ans(answers, "2.4")
    q25 = _get_ans(answers, "2.5")
    q26 = _get_ans(answers, "2.6")
    q27 = _get_ans(answers, "2.7")

    if q21 in _NO and q22 in _NO:
        part1: RoB2Judgement = "Low"
    elif q23 in _NO:
        part1 = "Low"
    elif q23 == "NI":
        part1 = "Some concerns"
    else:
        if q24 in _NO:
            part1 = "Some concerns"
        else:
            part1 = "Some concerns" if q25 in _YES else "High"

    if q26 in _YES:
        part2: RoB2Judgement = "Low"
    elif q27 in _NO:
        part2 = "Some concerns"
    else:
        part2 = "High"

    return _worst_rob2(part1, part2)


def score_rob2_domain2_pp(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 2 (Effect of adhering — Per-protocol, 2.1-2.6)."""
    q21 = _get_ans(answers, "2.1")
    q22 = _get_ans(answers, "2.2")
    q23 = _get_ans(answers, "2.3")
    q24 = _get_ans(answers, "2.4")
    q25 = _get_ans(answers, "2.5")
    q26 = _get_ans(answers, "2.6")

    def _eval_24_25_26() -> RoB2Judgement:
        if q24 in {"N", "PN", "NA"} and q25 in {"N", "PN", "NA"}:
            return "Low"
        return "Some concerns" if q26 in _YES else "High"

    if q21 in _NO and q22 in _NO:
        return _eval_24_25_26()

    if q23 in {"Y", "PY", "NA"}:
        return _eval_24_25_26()
    return "Some concerns" if q26 in _YES else "High"


def score_rob2_domain2(
    answers: dict[str, Any],
    effect_of_interest: str = "assignment",
) -> RoB2Judgement:
    """Route Domain 2 scoring to ITT or Per-protocol algorithm."""
    if normalize_rob2_aim(effect_of_interest) == "adhering":
        return score_rob2_domain2_pp(answers)
    return score_rob2_domain2_itt(answers)


def score_rob2_domain3(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 3 (Missing outcome data) decision tree."""
    q31 = _get_ans(answers, "3.1")
    q32 = _get_ans(answers, "3.2")
    q33 = _get_ans(answers, "3.3")
    q34 = _get_ans(answers, "3.4")

    if q31 in _YES or q32 in _YES or q33 in _NO:
        return "Low"
    if q34 in _NO:
        return "Some concerns"
    return "High"


def score_rob2_domain4(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 4 (Measurement of the outcome) decision tree."""
    q41 = _get_ans(answers, "4.1")
    q42 = _get_ans(answers, "4.2")
    q43 = _get_ans(answers, "4.3")
    q44 = _get_ans(answers, "4.4")
    q45 = _get_ans(answers, "4.5")

    if q41 in _YES or q42 in _YES:
        return "High"
    if q42 in _NO:
        if q43 in _NO or q44 in _NO:
            return "Low"
        if q45 in _NO:
            return "Some concerns"
        return "High"
    # q42 == NI
    if q43 in _NO or q44 in _NO or q45 in _NO:
        return "Some concerns"
    return "High"


def score_rob2_domain5(answers: dict[str, Any]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 5 (Selection of the reported result) decision tree."""
    q51 = _get_ans(answers, "5.1")
    q52 = _get_ans(answers, "5.2")
    q53 = _get_ans(answers, "5.3")

    if q52 in _YES or q53 in _YES:
        return "High"
    if q51 in _YES and q52 in _NO and q53 in _NO:
        return "Low"
    return "Some concerns"


def score_rob2_overall(
    domain_ratings: dict[str, Any],
    *,
    escalate_multiple_some_concerns: bool = False,
) -> tuple[RoB2Judgement, bool]:
    """Compute overall Cochrane RoB 2 judgement and flag if >=3 domains have 'Some concerns'."""
    vals = [str(v) for v in domain_ratings.values() if v]
    some_cnt = sum(1 for v in vals if v == "Some concerns")
    multi_flag = some_cnt >= 3
    if any(v == "High" for v in vals):
        return "High", multi_flag
    if vals and all(v == "Low" for v in vals):
        return "Low", False
    if escalate_multiple_some_concerns and multi_flag:
        return "High", True
    return "Some concerns", multi_flag


# ---------------------------------------------------------------------------
# Unified Computation & Weighted Summary
# ---------------------------------------------------------------------------


def compute_rob2_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    outcome: str = "Primary Outcome",
    unique_id: str = "",
    assessor: str = "",
    reference: str = "",
    study_design: RoB2StudyDesign = "parallel",
    experimental: str = "",
    comparator: str = "",
    results_text: str = "",
    effect_of_interest: str = "assignment",
    adhering_deviations: Sequence[str] = (),
    weight: float = 1.0,
    sources: Sequence[str] = (),
    protocol_linked: bool = False,
    protocol_summary: str = "",
    assessor_domain_overrides: Optional[dict[str, RoB2Judgement]] = None,
    domain_override_justifications: Optional[dict[str, str]] = None,
    domain_notes: Optional[dict[str, str]] = None,
    domain_directions: Optional[dict[str, str]] = None,
    assessor_overall: str = "",
    override_justification: str = "",
    overall_note: str = "",
    predicted_direction_of_bias: str = "",
    escalate_multiple_some_concerns: bool = False,
) -> RoB2Result:
    """Deterministically compute all 5 RoB 2 domain ratings and overall judgement."""
    eff = normalize_rob2_aim(effect_of_interest)
    uid = (unique_id or "").strip() or f"{study_id}__{outcome}"
    catalog = ROB2_QUESTIONS_PP if eff == "adhering" else ROB2_QUESTIONS
    q_to_dom = {qid: dom for qid, dom, _ in catalog}

    raw_map: dict[str, str] = {}
    ans_by_qid: dict[str, SignalingAnswer] = {}
    for ans in answers:
        qid = _normalize_qid(ans.question_id)
        raw_map[qid] = ans.answer
        ans_by_qid[qid] = ans

    gated = apply_rob2_conditional_skips(eff, raw_map)

    by_domain: dict[str, list[SignalingAnswer]] = {d: [] for d in ROB2_DOMAINS}
    for qid, dom, _qtext in catalog:
        norm_val = gated.get(qid, "NI")
        orig = ans_by_qid.get(qid)
        if orig is not None:
            by_domain[dom].append(orig.model_copy(update={"question_id": qid, "answer": norm_val, "domain": dom}))
        elif norm_val == "NA":
            by_domain[dom].append(SignalingAnswer(question_id=qid, domain=dom, answer="NA"))

    algo_scores: dict[str, RoB2Judgement] = {
        "D1_randomization": score_rob2_domain1(gated),
        "D2_deviations": score_rob2_domain2(gated, eff),
        "D3_missing_data": score_rob2_domain3(gated),
        "D4_measurement": score_rob2_domain4(gated),
        "D5_reported_result": score_rob2_domain5(gated),
    }

    dom_overrides = assessor_domain_overrides or {}
    dom_justs = domain_override_justifications or {}
    dom_notes_map = domain_notes or {}
    dom_dirs = domain_directions or {}

    domains: dict[str, RoB2DomainRating] = {}
    eff_scores: dict[str, RoB2Judgement] = {}
    for dom in ROB2_DOMAINS:
        algo = algo_scores[dom]
        ovr = dom_overrides.get(dom)
        eff_val: RoB2Judgement = ovr if ovr in {"Low", "Some concerns", "High"} else algo  # type: ignore[assignment]
        eff_scores[dom] = eff_val
        domains[dom] = RoB2DomainRating(
            domain=dom,
            rating=eff_val,
            algorithm_judgement=algo,
            assessor_judgement=eff_val,
            override_justification=str(dom_justs.get(dom, "") or ""),
            domain_note=str(dom_notes_map.get(dom, "") or ""),
            predicted_direction_of_bias=str(dom_dirs.get(dom, "") or ""),
            signaling_answers=by_domain[dom],
        )

    algo_overall, multi_flag = score_rob2_overall(
        eff_scores,
        escalate_multiple_some_concerns=escalate_multiple_some_concerns,
    )
    final_overall: RoB2Judgement = (
        assessor_overall.strip()  # type: ignore[assignment]
        if assessor_overall.strip() in {"Low", "Some concerns", "High"}
        else algo_overall
    )

    return RoB2Result(
        unique_id=uid,
        study_id=study_id,
        assessor=assessor,
        reference=reference,
        study_design=study_design,
        experimental=experimental,
        comparator=comparator,
        outcome=outcome,
        results_text=results_text,
        effect_of_interest=eff,
        aim=_aim_display_text(eff),
        adhering_deviations=list(adhering_deviations),
        weight=float(weight),
        sources=list(sources),
        domains=domains,
        overall_rating=final_overall,
        algorithm_overall=algo_overall,
        assessor_overall=final_overall,
        overall_note=overall_note,
        override_justification=override_justification,
        predicted_direction_of_bias=predicted_direction_of_bias,
        multiple_some_concerns_note=multi_flag,
        protocol_linked=protocol_linked,
        protocol_summary=protocol_summary,
    )


def dedupe_unique_ids(results: Sequence[RoB2Result]) -> list[str]:
    """Case-insensitive unique ID listing mirroring ``Module14.CheckForDupe``."""
    seen: set[str] = set()
    ordered: list[str] = []
    for rec in results:
        uid = (rec.unique_id or f"{rec.study_id}__{rec.outcome}").strip()
        low = uid.lower()
        if low not in seen:
            seen.add(low)
            ordered.append(uid)
    return ordered


def upsert_rob2_result(results: list[RoB2Result], updated: RoB2Result) -> list[RoB2Result]:
    """Update existing record matching case-insensitive ``unique_id`` or append."""
    key = (updated.unique_id or f"{updated.study_id}__{updated.outcome}").strip().lower()
    for idx, rec in enumerate(results):
        rec_key = (rec.unique_id or f"{rec.study_id}__{rec.outcome}").strip().lower()
        if rec_key == key:
            results[idx] = updated
            return results
    results.append(updated)
    return results


def compute_rob2_weighted_summary(
    results: Sequence[RoB2Result],
    *,
    effect_of_interest: Optional[str] = None,
) -> dict[str, dict[str, float]]:
    """Compute weight-adjusted 1-decimal percentages (Low / Some concerns / High) per domain + Overall."""
    eff_filter = normalize_rob2_aim(effect_of_interest) if effect_of_interest is not None else None
    subset = [
        r for r in results
        if eff_filter is None or normalize_rob2_aim(r.effect_of_interest or r.aim) == eff_filter
    ]
    total_w = sum(float(r.weight) for r in subset)
    cols = [*ROB2_DOMAINS, "Overall"]
    summary: dict[str, dict[str, float]] = {}

    for col in cols:
        if total_w <= 0:
            summary[col] = {
                "Low": 0.0,
                "Some concerns": 0.0,
                "High": 0.0,
                "n": 0,
                "total_weight": 0.0,
            }
            continue
        low_w = sc_w = hi_w = 0.0
        for r in subset:
            w = float(r.weight)
            if col == "Overall":
                val = str(r.assessor_overall or r.overall_rating)
            else:
                d_obj = r.domains.get(col)
                val = str(d_obj.assessor_judgement or d_obj.rating) if d_obj else ""
            if val == "Low":
                low_w += w
            elif val == "Some concerns":
                sc_w += w
            elif val == "High":
                hi_w += w
        summary[col] = {
            "Low": round((low_w / total_w) * 100.0, 1),
            "Some concerns": round((sc_w / total_w) * 100.0, 1),
            "High": round((hi_w / total_w) * 100.0, 1),
            "n": len(subset),
            "total_weight": round(total_w, 4),
        }
    return summary


# ---------------------------------------------------------------------------
# Cochrane ROB2_IRPG_beta_v9.xlsm Importer (Module1.GetData Parity)
# ---------------------------------------------------------------------------


def _split_list_cell(val: Any) -> list[str]:
    if not val:
        return []
    return [p.strip() for p in re.split(r"[;\n]+", str(val)) if p.strip()]


def import_rob2_xlsm(
    xlsm_path: Path | str,
    *,
    sheet_name: str = "Results",
    save_meta_path: Optional[Path | str] = None,
) -> list[RoB2Result]:
    """Import filled Cochrane ``ROB2_IRPG_beta_v9.xlsm`` ``Results`` sheet (Row 3+, A-CG)."""
    wb = openpyxl.load_workbook(xlsm_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Sheet {sheet_name!r} not found in {xlsm_path}. Available: {wb.sheetnames}")
    ws = wb[sheet_name]
    imported: list[RoB2Result] = []

    dom_prefix_map = {
        "D1_randomization": "d1",
        "D2_deviations": "d2",
        "D3_missing_data": "d3",
        "D4_measurement": "d4",
        "D5_reported_result": "d5",
    }

    for r in range(3, ws.max_row + 1):
        uid_val = ws.cell(r, 2).value
        if uid_val is None or str(uid_val).strip() == "":
            continue
        raw = {col_name: ws.cell(r, col_idx).value for col_idx, col_name in ROB2_XLSM_COLUMNS_85.items()}
        uid = str(raw["unique_id"]).strip()
        study_id = str(raw["study_id"] or uid).strip()
        outcome = str(raw["outcome"] or "Primary Outcome").strip() or "Primary Outcome"
        eff = normalize_rob2_aim(raw["aim"])
        weight_raw = raw["weight"]
        weight_val = float(weight_raw) if weight_raw not in (None, "") else 1.0

        sig_answers: list[SignalingAnswer] = []
        note_by_qid = {
            "1.1": str(raw["note_1_1_2"] or ""),
            "1.2": str(raw["note_1_1_2"] or ""),
            "1.3": str(raw["note_1_3"] or ""),
            "2.1": str(raw["note_2_1_2"] or ""),
            "2.2": str(raw["note_2_1_2"] or ""),
            "2.3": str(raw["note_2_3"] or ""),
            "2.4": str(raw["note_2_4"] or ""),
            "2.5": str(raw["note_2_5"] or ""),
            "2.6": str(raw["note_2_6"] or ""),
            "2.7": str(raw["note_2_7"] or ""),
            "3.1": str(raw["note_3_1"] or ""),
            "3.2": str(raw["note_3_2"] or ""),
            "3.3": str(raw["note_3_3_4"] or ""),
            "3.4": str(raw["note_3_3_4"] or raw["note_3_4_unused"] or ""),
            "4.1": str(raw["note_4_1"] or ""),
            "4.2": str(raw["note_4_2"] or ""),
            "4.3": str(raw["note_4_3"] or ""),
            "4.4": str(raw["note_4_4_5"] or ""),
            "4.5": str(raw["note_4_4_5"] or raw["note_4_5_unused"] or ""),
            "5.1": str(raw["note_5_1"] or ""),
            "5.2": str(raw["note_5_2"] or ""),
            "5.3": str(raw["note_5_3"] or ""),
        }
        catalog = ROB2_QUESTIONS_PP if eff == "adhering" else ROB2_QUESTIONS
        for qid, dom, _qt in catalog:
            col_k = "q" + qid.replace(".", "_")
            ans_raw = raw.get(col_k)
            norm = normalize_cochrane_answer(ans_raw, allow_na=True)
            sig_answers.append(
                SignalingAnswer(
                    question_id=qid,
                    domain=dom,
                    answer=norm,
                    rationale=note_by_qid.get(qid, ""),
                )
            )

        dom_overrides: dict[str, RoB2Judgement] = {}
        dom_notes: dict[str, str] = {}
        dom_dirs: dict[str, str] = {}
        dom_justs: dict[str, str] = {}
        for dom_key, pref in dom_prefix_map.items():
            j_val = str(raw.get(f"{pref}_judgement") or "").strip()
            a_val = str(raw.get(f"{pref}_algorithm") or "").strip()
            note_val = str(raw.get(f"{pref}_note") or "").strip()
            dir_val = str(raw.get(f"{pref}_direction") or "").strip()
            if j_val in {"Low", "Some concerns", "High"}:
                dom_overrides[dom_key] = j_val  # type: ignore[assignment]
                if a_val and a_val != j_val and note_val:
                    dom_justs[dom_key] = note_val
            dom_notes[dom_key] = note_val
            dom_dirs[dom_key] = dir_val

        ov_j = str(raw.get("overall_judgement") or "").strip()
        ov_algo = str(raw.get("overall_algorithm") or "").strip()
        ov_note = str(raw.get("overall_note") or "").strip()
        res = compute_rob2_from_signaling(
            sig_answers,
            unique_id=uid,
            study_id=study_id,
            assessor=str(raw["assessor"] or "").strip(),
            reference=str(raw["reference"] or "").strip(),
            experimental=str(raw["experimental"] or "").strip(),
            comparator=str(raw["comparator"] or "").strip(),
            outcome=outcome,
            results_text=str(raw["results_text"] or "").strip(),
            effect_of_interest=eff,
            adhering_deviations=_split_list_cell(raw["adhering_deviations"]),
            weight=weight_val,
            sources=_split_list_cell(raw["sources"]),
            assessor_domain_overrides=dom_overrides,
            domain_override_justifications=dom_justs,
            domain_notes=dom_notes,
            domain_directions=dom_dirs,
            assessor_overall=ov_j,
            override_justification=ov_note if (ov_j and ov_algo and ov_j != ov_algo) else "",
            overall_note=ov_note,
            predicted_direction_of_bias=str(raw.get("overall_direction") or "").strip(),
        )
        if str(raw.get("time") or "").strip():
            res = res.model_copy(update={"timestamp": str(raw["time"]).strip()})
        res = res.model_copy(
            update={"overall_direction_note": str(raw.get("overall_direction_note") or "").strip()}
        )
        imported.append(res)

    if save_meta_path is not None:
        weighted = {
            "itt": compute_rob2_weighted_summary(imported, effect_of_interest="assignment"),
            "pp": compute_rob2_weighted_summary(imported, effect_of_interest="adhering"),
        }
        save_appraisal_meta(
            {
                "schema_version": "2.0",
                "tool": "rob2",
                "source_xlsm": str(xlsm_path),
                "locked": False,
                "study_count": len(imported),
                "weighted_summary": weighted,
                "results": [r.model_dump(mode="json") for r in imported],
            },
            save_meta_path,
        )
    return imported


# ---------------------------------------------------------------------------
# Protocol Helper & LLM Assessor
# ---------------------------------------------------------------------------


def _format_ctg_protocol_summary(nct_payload: dict[str, Any]) -> str:
    proto = nct_payload.get("protocolSection", {}) if isinstance(nct_payload, dict) else {}
    outcomes_mod = proto.get("outcomesModule", {}) if isinstance(proto, dict) else {}
    primary = [o.get("measure", "") for o in (outcomes_mod.get("primaryOutcomes") or []) if isinstance(o, dict)]
    secondary = [o.get("measure", "") for o in (outcomes_mod.get("secondaryOutcomes") or []) if isinstance(o, dict)]
    design = proto.get("designModule", {}) if isinstance(proto, dict) else {}
    masking = (design.get("designInfo", {}) or {}).get("maskingInfo", {}).get("masking", "")
    alloc = (design.get("designInfo", {}) or {}).get("allocation", "")
    parts = []
    if alloc or masking:
        parts.append(f"Registered allocation={alloc}, masking={masking}")
    if primary:
        parts.append(f"Registered primary outcomes: {'; '.join(primary)}")
    if secondary:
        parts.append(f"Registered secondary outcomes: {'; '.join(secondary)}")
    return " | ".join(parts)


class RoB2Assessor:
    """Outcome-level RoB 2 specialist: LLM extracts signaling answers, Python scores domains."""

    def __init__(
        self,
        *,
        llm_client: Optional[LLMClient] = None,
        parse_cache: Optional[DoclingParseCache] = None,
        project_dir: Optional[Path | str] = None,
        ctg_fetcher: Optional[Callable[[str], dict[str, Any]]] = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> None:
        self.llm = llm_client or LLMClient(default_stage="appraisal")
        self.parse_cache = parse_cache or DoclingParseCache(resolve_cache_db_path(project_dir))
        self.ctg_fetcher = ctg_fetcher or fetch_ctg_study
        self.parser_fn = parser_fn
        fallback = (
            "You are a Cochrane RoB 2 signaling extractor routed to EXTRACTION_MODEL.\n"
            "Answer ONLY individual signaling questions 1.1 through 5.3 using Y, PY, PN, N, NI, or NA.\n"
            "Do NOT compute domain or overall judgements. Cite an exact verbatim_quote and integer page for every answer."
        )
        self._system_prompt = load_appraisal_prompt("rob2-appraisal", fallback)

    def _build_user_prompt(
        self,
        study: RoB2StudyInput,
        parsed: CachedPDFParse,
        protocol_summary: str,
    ) -> str:
        eff = study.resolved_effect()
        catalog = ROB2_QUESTIONS_PP if eff == "adhering" else ROB2_QUESTIONS
        q_lines = "\n".join(f"- [{dom}] {qid}: {qtext}" for qid, dom, qtext in catalog)
        extra: list[tuple[str, str]] = []
        if protocol_summary:
            extra.append(("LINKED CLINICALTRIALS.GOV PROTOCOL METADATA", protocol_summary))
        context = build_appraisal_context(parsed, extra_sections=extra)
        return (
            f"=== ROB 2 APPRAISAL ({_aim_display_text(eff)}): {study.study_id} | OUTCOME: {study.outcome} ===\n"
            f"Evaluate risk of bias specifically for outcome: {study.outcome!r}.\n"
            f"Return one SignalingAnswer per question_id:\n{q_lines}\n\n"
            + context
        )

    def _fetch_protocol(self, nct_id: Optional[str]) -> tuple[bool, str]:
        if not nct_id or not str(nct_id).strip():
            return False, ""
        try:
            payload = self.ctg_fetcher(str(nct_id).strip().upper())
            summary = _format_ctg_protocol_summary(payload)
            return bool(summary or payload), summary
        except Exception:
            return False, ""

    async def aassess_study(
        self,
        study: RoB2StudyInput,
        *,
        parsed: Optional[CachedPDFParse] = None,
    ) -> RoB2Result:
        if parsed is None:
            if not study.pdf_path:
                raise ValueError(f"RoB2StudyInput for {study.study_id} requires pdf_path or cached parse.")
            parsed = self.parse_cache.get_or_parse(study.pdf_path, parser_fn=self.parser_fn)

        proto_linked, proto_summary = self._fetch_protocol(study.nct_id)
        resp = await aquery_structured_compat(
            self.llm,
            self._system_prompt,
            self._build_user_prompt(study, parsed, proto_summary),
            SignalingBatchResponse,
            stage="appraisal",
        )
        verified = verify_signaling_answers(resp.answers, parsed)
        return compute_rob2_from_signaling(
            verified,
            unique_id=study.unique_id,
            study_id=study.study_id,
            assessor=study.assessor,
            reference=study.reference,
            study_design=study.study_design,
            experimental=study.experimental,
            comparator=study.comparator,
            outcome=study.outcome,
            results_text=study.results_text,
            effect_of_interest=study.resolved_effect(),
            adhering_deviations=study.adhering_deviations,
            weight=study.weight,
            sources=study.sources,
            protocol_linked=proto_linked,
            protocol_summary=proto_summary,
        )

    async def aassess_batch(
        self,
        studies: Sequence[RoB2StudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[RoB2Result]:
        limit = resolve_max_concurrency(max_concurrency)
        prepared: list[tuple[RoB2StudyInput, CachedPDFParse]] = []
        for st in studies:
            if not st.pdf_path:
                raise ValueError(f"RoB2StudyInput for {st.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(st.pdf_path, parser_fn=self.parser_fn)
            prepared.append((st, parsed))

        async def _worker(item: tuple[RoB2StudyInput, CachedPDFParse]) -> RoB2Result:
            st, parsed = item
            return await self.aassess_study(st, parsed=parsed)

        return await run_bounded_async(prepared, _worker, max_concurrency=limit)

    def assess_batch(
        self,
        studies: Sequence[RoB2StudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[RoB2Result]:
        return run_coro_sync(self.aassess_batch(studies, max_concurrency=max_concurrency))


def export_rob2_outputs(
    results: Sequence[RoB2Result],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/rob2_results.json`` and extended ``audit_exports/rob2_review.csv``."""
    weighted = {
        "itt": compute_rob2_weighted_summary(results, effect_of_interest="assignment"),
        "pp": compute_rob2_weighted_summary(results, effect_of_interest="adhering"),
        "all": compute_rob2_weighted_summary(results),
    }
    meta_payload = {
        "schema_version": "2.0",
        "tool": "rob2",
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
                    "tool": "rob2",
                    "effect_or_variant": "PP" if res.effect_of_interest == "adhering" else "ITT",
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
