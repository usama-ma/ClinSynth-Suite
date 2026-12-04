"""Outcome-level Cochrane RoB 2 critical appraisal for randomized controlled trials.

``EXTRACTION_MODEL`` answers individual RoB 2 signaling questions strictly
anchored with ``verbatim_quote`` + ``page`` over cached Docling IMRaD chunks
plus ClinicalTrials.gov protocol outcomes when linked. Deterministic Python
implements the official 5-domain Cochrane RoB 2 decision trees (Sterne et al.,
BMJ 2019) to compute domain and overall judgements (``Low``, ``Some concerns``,
``High``) and exports ``audit_exports/rob2_review.csv`` -> ``meta/rob2_results.json``.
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
from meddraft_ai.extraction.parse_cache import CachedPDFParse, DoclingParseCache, resolve_cache_db_path
from meddraft_ai.search.clinicaltrials import get_study as fetch_ctg_study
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


RoB2Judgement = Literal["Low", "Some concerns", "High"]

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


class RoB2DomainRating(BaseModel):
    domain: str
    rating: RoB2Judgement
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class RoB2StudyInput(BaseModel):
    study_id: str
    outcome: str = "Primary Outcome"
    pdf_path: Optional[str] = None
    nct_id: Optional[str] = None
    effect_type: Literal["assignment", "adherence"] = "assignment"


class RoB2Result(BaseModel):
    study_id: str
    outcome: str
    domains: dict[str, RoB2DomainRating]
    overall_rating: RoB2Judgement
    multiple_some_concerns_note: bool = False
    protocol_linked: bool = False
    protocol_summary: str = ""
    human_verified: bool = False
    human_override: str = ""


_YES = {"Y", "PY"}
_NO = {"N", "PN"}
_RISK_ORDER = {"Low": 0, "Some concerns": 1, "High": 2}


def _worst_rob2(a: RoB2Judgement, b: RoB2Judgement) -> RoB2Judgement:
    return a if _RISK_ORDER[a] >= _RISK_ORDER[b] else b


def _get_ans(answers: dict[str, CochraneAnswer], qid: str) -> CochraneAnswer:
    return normalize_cochrane_answer(answers.get(qid, "NI"))


def score_rob2_domain1(answers: dict[str, CochraneAnswer]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 1 (Randomization process) decision tree."""
    q11 = _get_ans(answers, "1.1")
    q12 = _get_ans(answers, "1.2")
    q13 = _get_ans(answers, "1.3")

    if q12 in _NO:
        return "High"
    if q12 == "NI":
        return "High" if q13 in _YES else "Some concerns"

    # q12 in {Y, PY}
    if q11 in _NO:
        return "Some concerns" if q13 in _NO else "High"
    if q11 == "NI":
        return "High" if q13 in _YES else "Some concerns"
    # q11 in {Y, PY}
    return "Some concerns" if q13 in _YES else "Low"


def score_rob2_domain2(answers: dict[str, CochraneAnswer]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 2 (Assignment to intervention — ITT) decision tree."""
    q21 = _get_ans(answers, "2.1")
    q22 = _get_ans(answers, "2.2")
    q23 = _get_ans(answers, "2.3")
    q24 = _get_ans(answers, "2.4")
    q25 = _get_ans(answers, "2.5")
    q26 = _get_ans(answers, "2.6")
    q27 = _get_ans(answers, "2.7")

    # Part 1: Deviations due to trial context
    if q21 in _NO and q22 in _NO:
        part1: RoB2Judgement = "Low"
    elif q23 in _NO:
        part1 = "Low"
    elif q23 == "NI":
        part1 = "Some concerns"
    else:
        # q23 in {Y, PY}
        if q24 in _NO:
            part1 = "Some concerns"
        else:
            # q24 in {Y, PY, NI}
            part1 = "Some concerns" if q25 in _YES else "High"

    # Part 2: Appropriate analysis to estimate effect of assignment
    if q26 in _YES:
        part2: RoB2Judgement = "Low"
    elif q27 in _NO:
        part2 = "Some concerns"
    else:
        part2 = "High"

    return _worst_rob2(part1, part2)


def score_rob2_domain3(answers: dict[str, CochraneAnswer]) -> RoB2Judgement:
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


def score_rob2_domain4(answers: dict[str, CochraneAnswer]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 4 (Measurement of the outcome) decision tree."""
    q41 = _get_ans(answers, "4.1")
    q42 = _get_ans(answers, "4.2")
    q43 = _get_ans(answers, "4.3")
    q44 = _get_ans(answers, "4.4")
    q45 = _get_ans(answers, "4.5")

    if q41 in _YES or q42 in _YES:
        return "High"
    if q43 in _NO or q44 in _NO:
        return "Some concerns" if (q41 == "NI" or q42 == "NI") else "Low"
    if q45 in _NO:
        return "Some concerns"
    return "High"


def score_rob2_domain5(answers: dict[str, CochraneAnswer]) -> RoB2Judgement:
    """Official Cochrane RoB 2 Domain 5 (Selection of the reported result) decision tree."""
    q51 = _get_ans(answers, "5.1")
    q52 = _get_ans(answers, "5.2")
    q53 = _get_ans(answers, "5.3")

    if q52 in _YES or q53 in _YES:
        return "High"
    if q51 in _YES and q52 in _NO and q53 in _NO:
        return "Low"
    return "Some concerns"


def score_rob2_overall(domain_ratings: dict[str, RoB2Judgement]) -> tuple[RoB2Judgement, bool]:
    """Compute overall Cochrane RoB 2 judgement and flag if >=3 domains have 'Some concerns'."""
    vals = list(domain_ratings.values())
    some_cnt = sum(1 for v in vals if v == "Some concerns")
    if any(v == "High" for v in vals):
        return "High", some_cnt >= 3
    if vals and all(v == "Low" for v in vals):
        return "Low", False
    return "Some concerns", some_cnt >= 3


def compute_rob2_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    outcome: str = "Primary Outcome",
    protocol_linked: bool = False,
    protocol_summary: str = "",
) -> RoB2Result:
    """Deterministically compute all 5 RoB 2 domain ratings and overall judgement."""
    ans_map: dict[str, CochraneAnswer] = {}
    by_domain: dict[str, list[SignalingAnswer]] = {
        "D1_randomization": [],
        "D2_deviations": [],
        "D3_missing_data": [],
        "D4_measurement": [],
        "D5_reported_result": [],
    }
    q_to_dom = {qid: dom for qid, dom, _ in ROB2_QUESTIONS}

    for ans in answers:
        norm = normalize_cochrane_answer(ans.answer)
        ans_map[ans.question_id] = norm
        dom = ans.domain or q_to_dom.get(ans.question_id, "")
        cleaned = ans.model_copy(update={"answer": norm, "domain": dom})
        if dom in by_domain:
            by_domain[dom].append(cleaned)

    d_scores = {
        "D1_randomization": score_rob2_domain1(ans_map),
        "D2_deviations": score_rob2_domain2(ans_map),
        "D3_missing_data": score_rob2_domain3(ans_map),
        "D4_measurement": score_rob2_domain4(ans_map),
        "D5_reported_result": score_rob2_domain5(ans_map),
    }
    overall, multi_flag = score_rob2_overall(d_scores)
    domains = {
        dom: RoB2DomainRating(
            domain=dom,
            rating=d_scores[dom],
            signaling_answers=by_domain[dom],
        )
        for dom in d_scores
    }
    return RoB2Result(
        study_id=study_id,
        outcome=outcome,
        domains=domains,
        overall_rating=overall,
        multiple_some_concerns_note=multi_flag,
        protocol_linked=protocol_linked,
        protocol_summary=protocol_summary,
    )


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
            "Answer ONLY individual signaling questions 1.1 through 5.3 using Y, PY, PN, N, or NI.\n"
            "Do NOT compute domain or overall judgements. Cite an exact verbatim_quote and integer page for every answer."
        )
        self._system_prompt = load_appraisal_prompt("rob2-appraisal", fallback)

    def _build_user_prompt(
        self,
        study: RoB2StudyInput,
        parsed: CachedPDFParse,
        protocol_summary: str,
    ) -> str:
        q_lines = "\n".join(
            f"- [{dom}] {qid}: {qtext}" for qid, dom, qtext in ROB2_QUESTIONS
        )
        extra: list[tuple[str, str]] = []
        if protocol_summary:
            extra.append(("LINKED CLINICALTRIALS.GOV PROTOCOL METADATA", protocol_summary))
        context = build_appraisal_context(parsed, extra_sections=extra)
        return (
            f"=== ROB 2 APPRAISAL: {study.study_id} | OUTCOME: {study.outcome} ===\n"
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
            study_id=study.study_id,
            outcome=study.outcome,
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
    """Write ``meta/rob2_results.json`` and ``audit_exports/rob2_review.csv``."""
    meta_payload = {
        "schema_version": "1.0",
        "tool": "rob2",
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
                    "tool": "rob2",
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
