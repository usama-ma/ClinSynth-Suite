"""Outcome-level ROBINS-I appraisal for non-randomized studies of interventions.

Evaluates all 7 ROBINS-I domains with mandatory injection of
``pre_specified_confounders`` and ``co_interventions`` from ``study_spec.json``
into Domain 1 (and co-interventions into Domain 4). Deterministic Python
implements ROBINS-I domain and overall scoring (``Low``, ``Moderate``,
``Serious``, ``Critical``, ``No information``) and exports
``audit_exports/robins_i_review.csv`` -> ``meta/robins_i_results.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from meddraft_ai.core.async_runner import (
    resolve_max_concurrency,
    run_bounded_async,
    run_coro_sync,
)
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.study_router import StudySpec
from meddraft_ai.extraction.parse_cache import CachedPDFParse, DoclingParseCache, resolve_cache_db_path
from .common import (
    CochraneAnswer,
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


RobinsIRating = Literal["Low", "Moderate", "Serious", "Critical", "No information"]

ROBINS_I_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    # Domain 1: Confounding
    ("1.1", "D1_confounding", "Is there potential for confounding of the effect of intervention in this study (relative to the pre-specified confounders)?"),
    ("1.4", "D1_confounding", "If Y/PY to 1.1: Did the authors use an appropriate analysis method that controlled for all the important pre-specified confounding domains?"),
    ("1.6", "D1_confounding", "Did the authors control for any post-intervention variables that could have been affected by the intervention?"),
    # Domain 2: Selection of participants
    ("2.1", "D2_selection", "Was selection of participants into the study (or into the analysis) based on participant characteristics observed after the start of intervention?"),
    ("2.4", "D2_selection", "Do start of follow-up and start of intervention coincide for most participants?"),
    # Domain 3: Classification of interventions
    ("3.1", "D3_classification", "Were intervention groups clearly defined?"),
    ("3.2", "D3_classification", "Was the information used to define intervention groups recorded at the start of the intervention?"),
    ("3.3", "D3_classification", "Could classification of intervention status have been affected by knowledge of the outcome or risk of the outcome?"),
    # Domain 4: Deviations from intended interventions
    ("4.1", "D4_deviations", "Were there deviations from the intended intervention beyond what would be expected in usual practice?"),
    ("4.3", "D4_deviations", "Were important co-interventions balanced across intervention groups?"),
    # Domain 5: Missing data
    ("5.1", "D5_missing_data", "Were outcome data available for all, or nearly all, participants?"),
    ("5.3", "D5_missing_data", "Were participants excluded due to missing data on intervention status or other variables needed for the analysis?"),
    ("5.4", "D5_missing_data", "Are the proportion of participants and reasons for missing data similar across interventions?"),
    # Domain 6: Measurement of outcomes
    ("6.1", "D6_measurement", "Could the outcome measure have been influenced by knowledge of the intervention received?"),
    ("6.2", "D6_measurement", "Were outcome assessors aware of the intervention received by study participants?"),
    ("6.3", "D6_measurement", "Were the methods of outcome assessment comparable across intervention groups?"),
    # Domain 7: Selection of the reported result
    ("7.1", "D7_reported_result", "Is the reported effect estimate likely to be selected, on the basis of the results, from multiple outcome measurements within the outcome domain?"),
    ("7.2", "D7_reported_result", "Is the reported effect estimate likely to be selected from multiple analyses of the intervention-outcome relationship?"),
    ("7.3", "D7_reported_result", "Is the reported effect estimate likely to be selected from different subgroups?"),
)

_YES = {"Y", "PY"}
_NO = {"N", "PN"}


class RobinsIDomainRating(BaseModel):
    domain: str
    rating: RobinsIRating
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class RobinsIStudyInput(BaseModel):
    study_id: str
    outcome: str = "Primary Outcome"
    pdf_path: Optional[str] = None
    pre_specified_confounders: list[str] = Field(default_factory=list)
    co_interventions: list[str] = Field(default_factory=list)


class RobinsIResult(BaseModel):
    study_id: str
    outcome: str
    pre_specified_confounders: list[str] = Field(default_factory=list)
    co_interventions: list[str] = Field(default_factory=list)
    domains: dict[str, RobinsIDomainRating]
    overall_rating: RobinsIRating
    human_verified: bool = False
    human_override: str = ""


def _ans(answers: dict[str, CochraneAnswer], qid: str) -> CochraneAnswer:
    return normalize_cochrane_answer(answers.get(qid, "NI"))


def score_robins_domain1(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 1: Bias due to confounding."""
    q11 = _ans(answers, "1.1")
    q14 = _ans(answers, "1.4")
    q16 = _ans(answers, "1.6")
    if q11 in _NO and q16 in _NO:
        return "Low"
    if q14 in _NO:
        return "Critical" if q16 in _YES else "Serious"
    if q14 == "NI":
        return "No information" if q16 in _NO else "Serious"
    # Confounding controlled (1.4 in {Y, PY})
    return "Serious" if q16 in _YES else "Moderate"


def score_robins_domain2(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 2: Bias in selection of participants into the study."""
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


def score_robins_domain3(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 3: Bias in classification of interventions."""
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


def score_robins_domain4(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 4: Bias due to deviations from intended interventions."""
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


def score_robins_domain5(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 5: Bias due to missing data."""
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


def score_robins_domain6(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 6: Bias in measurement of outcomes."""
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


def score_robins_domain7(answers: dict[str, CochraneAnswer]) -> RobinsIRating:
    """Domain 7: Bias in selection of the reported result."""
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


def score_robins_overall(domain_ratings: dict[str, RobinsIRating]) -> RobinsIRating:
    """Official ROBINS-I overall risk-of-bias aggregation."""
    vals = list(domain_ratings.values())
    if any(v == "Critical" for v in vals):
        return "Critical"
    if any(v == "Serious" for v in vals):
        return "Serious"
    if any(v == "No information" for v in vals):
        return "No information"
    if any(v == "Moderate" for v in vals):
        return "Moderate"
    return "Low"


def compute_robins_i_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    outcome: str = "Primary Outcome",
    pre_specified_confounders: Sequence[str] = (),
    co_interventions: Sequence[str] = (),
) -> RobinsIResult:
    """Compute all 7 ROBINS-I domain ratings and overall rating deterministically."""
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
        norm = normalize_cochrane_answer(ans.answer)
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
            signaling_answers=by_dom[dom],
        )
        for dom in d_scores
    }
    return RobinsIResult(
        study_id=study_id,
        outcome=outcome,
        pre_specified_confounders=list(pre_specified_confounders),
        co_interventions=list(co_interventions),
        domains=domains,
        overall_rating=overall,
    )


class RobinsIAssessor:
    """Outcome-level ROBINS-I assessor injecting protocol confounders & co-interventions."""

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
            "You are a ROBINS-I signaling question extractor routed to EXTRACTION_MODEL.\n"
            "Answer ONLY the provided ROBINS-I signaling questions using Y, PY, PN, N, or NI.\n"
            "Check Domain 1 strictly against the PRE-SPECIFIED CONFOUNDERS and Domain 4 against CO-INTERVENTIONS.\n"
            "Do NOT compute overall or domain bias ratings. Provide exact verbatim_quote and page for every answer."
        )
        self._system_prompt = load_appraisal_prompt("robins-i-appraisal", fallback)

    def resolve_confounders_and_cointerventions(
        self, study: RobinsIStudyInput
    ) -> tuple[list[str], list[str]]:
        confounders = list(study.pre_specified_confounders)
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
        q_lines = "\n".join(
            f"- [{dom}] {qid}: {qtext}" for qid, dom, qtext in ROBINS_I_QUESTIONS
        )
        extra = [
            (
                "PROTOCOL DOMAIN 1 PRE-SPECIFIED CONFOUNDERS & CO-INTERVENTIONS",
                f"pre_specified_confounders: {conf_str}\nco_interventions: {co_str}",
            )
        ]
        context = build_appraisal_context(parsed, extra_sections=extra)
        prompt = (
            f"=== ROBINS-I APPRAISAL: {study.study_id} | OUTCOME: {study.outcome} ===\n"
            f"MANDATORY DOMAIN 1 CONFOUNDERS TO CHECK: {conf_str}\n"
            f"MANDATORY DOMAIN 4 CO-INTERVENTIONS TO CHECK: {co_str}\n\n"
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
            study_id=study.study_id,
            outcome=study.outcome,
            pre_specified_confounders=confounders,
            co_interventions=co_int,
        )

    async def aassess_batch(
        self,
        studies: Sequence[RobinsIStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[RobinsIResult]:
        limit = resolve_max_concurrency(max_concurrency)
        prepared: list[tuple[RobinsIStudyInput, CachedPDFParse]] = []
        for st in studies:
            if not st.pdf_path:
                raise ValueError(f"RobinsIStudyInput for {st.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(st.pdf_path, parser_fn=self.parser_fn)
            prepared.append((st, parsed))

        async def _worker(item: tuple[RobinsIStudyInput, CachedPDFParse]) -> RobinsIResult:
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
    """Write ``meta/robins_i_results.json`` and ``audit_exports/robins_i_review.csv``."""
    meta_payload = {
        "schema_version": "1.0",
        "tool": "robins_i",
        "locked": bool(locked),
        "study_count": len(results),
        "results": [r.model_dump(mode="json") for r in results],
    }
    saved_meta = save_appraisal_meta(meta_payload, meta_path)

    rows: list[dict[str, Any]] = []
    for res in results:
        for dom_key, dom_obj in res.domains.items():
            sig_summary = "; ".join(f"{a.question_id}={a.answer}" for a in dom_obj.signaling_answers)
            first_q = next((a for a in dom_obj.signaling_answers if a.verbatim_quote), None)
            rows.append(
                {
                    "study_id": res.study_id,
                    "outcome": res.outcome,
                    "tool": "robins_i",
                    "domain_or_item": dom_key,
                    "ai_rating": dom_obj.rating,
                    "overall_rating": res.overall_rating,
                    "signaling_summary": sig_summary,
                    "verbatim_quote": first_q.verbatim_quote if first_q else "",
                    "page": "" if (first_q is None or first_q.page is None) else first_q.page,
                    "human_verified": "true" if res.human_verified else "false",
                    "human_override": res.human_override,
                    "reviewer_notes": "",
                }
            )
    saved_csv = export_appraisal_review_csv(rows, csv_path)
    return saved_meta, saved_csv
