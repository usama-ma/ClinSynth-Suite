"""AMSTAR 2 (16-item critical/non-critical domain scoring) & ROBIS review appraisal for Umbrella Reviews.

Deterministic Python distinguishes AMSTAR 2 Critical Domains (Items 2, 4, 7, 9,
11, 13, 15) from Non-Critical Domains and computes confidence ratings
(``High``, ``Moderate``, ``Low``, ``Critically Low``), as well as ROBIS Phase 2
(4 domains) and Phase 3 overall Risk of Bias (``Low``, ``High``, ``Unclear``).
Exports ``audit_exports/amstar2_robis_review.csv`` -> ``meta/amstar2_robis_results.json``.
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
from .common import (
    AmstarAnswer,
    CochraneAnswer,
    SignalingAnswer,
    SignalingBatchResponse,
    aquery_structured_compat,
    build_appraisal_context,
    export_appraisal_review_csv,
    load_appraisal_prompt,
    normalize_amstar_answer,
    normalize_cochrane_answer,
    save_appraisal_meta,
    verify_signaling_answers,
)


AMSTAR2Confidence = Literal["High", "Moderate", "Low", "Critically Low"]
ROBISConcern = Literal["Low", "High", "Unclear"]

# Shea et al. BMJ 2017: Critical vs Non-Critical Items
AMSTAR2_CRITICAL_ITEMS: frozenset[int] = frozenset({2, 4, 7, 9, 11, 13, 15})
AMSTAR2_NON_CRITICAL_ITEMS: frozenset[int] = frozenset({1, 3, 5, 6, 8, 10, 12, 14, 16})
AMSTAR2_PARTIAL_YES_ALLOWED: frozenset[int] = frozenset({2, 4, 7, 8, 9})
AMSTAR2_META_ANALYSIS_OPTIONAL: frozenset[int] = frozenset({11, 12, 15})

AMSTAR2_ITEMS: tuple[tuple[int, str, str, bool], ...] = (
    (1, "AMSTAR2_1", "Did the research questions and inclusion criteria include the components of PICO?", False),
    (2, "AMSTAR2_2", "Did the report contain an explicit statement that review methods were established prior to conduct (protocol registered) and justify any significant deviations?", True),
    (3, "AMSTAR2_3", "Did the review authors explain their selection of the study designs for inclusion?", False),
    (4, "AMSTAR2_4", "Did the review authors use a comprehensive literature search strategy (>=2 databases, keywords, reference checks)?", True),
    (5, "AMSTAR2_5", "Did the review authors perform study selection in duplicate?", False),
    (6, "AMSTAR2_6", "Did the review authors perform data extraction in duplicate?", False),
    (7, "AMSTAR2_7", "Did the review authors provide a list of excluded studies and justify the exclusions?", True),
    (8, "AMSTAR2_8", "Did the review authors describe the included studies in adequate detail?", False),
    (9, "AMSTAR2_9", "Did the review authors use a satisfactory technique for assessing the risk of bias (RoB) in individual studies?", True),
    (10, "AMSTAR2_10", "Did the review authors report on the sources of funding for the studies included in the review?", False),
    (11, "AMSTAR2_11", "If meta-analysis was performed, did the review authors use appropriate methods for statistical combination of results? (NA if no MA)", True),
    (12, "AMSTAR2_12", "If meta-analysis was performed, did authors assess the potential impact of RoB in individual studies on pooled results? (NA if no MA)", False),
    (13, "AMSTAR2_13", "Did the review authors account for RoB in primary studies when interpreting/discussing the results?", True),
    (14, "AMSTAR2_14", "Did the review authors provide a satisfactory explanation for, and discussion of, any heterogeneity observed?", False),
    (15, "AMSTAR2_15", "If quantitative synthesis was performed, did authors carry out an adequate investigation of publication bias and discuss its likely impact? (NA if no MA)", True),
    (16, "AMSTAR2_16", "Did the review authors report any potential sources of conflict of interest, including funding received for conducting the review?", False),
)

ROBIS_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    # Phase 2 Domain 1: Study eligibility criteria
    ("ROBIS_1.1", "ROBIS_D1_eligibility", "Did the review adhere to pre-defined objectives and eligibility criteria?"),
    ("ROBIS_1.2", "ROBIS_D1_eligibility", "Were the eligibility criteria appropriate for the review question?"),
    ("ROBIS_1.3", "ROBIS_D1_eligibility", "Were eligibility criteria unambiguous?"),
    ("ROBIS_1.4", "ROBIS_D1_eligibility", "Were any restrictions on eligibility criteria based on study characteristics appropriate?"),
    ("ROBIS_1.5", "ROBIS_D1_eligibility", "Were any restrictions on eligibility criteria based on sources of information appropriate?"),
    # Phase 2 Domain 2: Identification and selection of studies
    ("ROBIS_2.1", "ROBIS_D2_identification", "Did the search include an appropriate range of databases/electronic sources?"),
    ("ROBIS_2.2", "ROBIS_D2_identification", "Were methods additional to database searching used to identify relevant reports?"),
    ("ROBIS_2.3", "ROBIS_D2_identification", "Were the terms and structure of the search strategy likely to retrieve as many eligible studies as possible?"),
    ("ROBIS_2.4", "ROBIS_D2_identification", "Were restrictions based on date, publication format, or language appropriate?"),
    ("ROBIS_2.5", "ROBIS_D2_identification", "Were efforts made to minimise error in selection of studies (duplicate screening)?"),
    # Phase 2 Domain 3: Data collection and study appraisal
    ("ROBIS_3.1", "ROBIS_D3_collection_appraisal", "Were efforts made to minimise error in data collection (duplicate extraction)?"),
    ("ROBIS_3.2", "ROBIS_D3_collection_appraisal", "Were sufficient study characteristics available for both review authors and readers to interpret results?"),
    ("ROBIS_3.3", "ROBIS_D3_collection_appraisal", "Were all relevant study results collected for use in the synthesis?"),
    ("ROBIS_3.4", "ROBIS_D3_collection_appraisal", "Was risk of bias (or methodological quality) formally assessed using appropriate criteria?"),
    ("ROBIS_3.5", "ROBIS_D3_collection_appraisal", "Were efforts made to minimise error in risk of bias assessment?"),
    # Phase 2 Domain 4: Synthesis and findings
    ("ROBIS_4.1", "ROBIS_D4_synthesis", "Did the synthesis include all studies that it should?"),
    ("ROBIS_4.2", "ROBIS_D4_synthesis", "Were all pre-defined analyses reported or departures explained?"),
    ("ROBIS_4.3", "ROBIS_D4_synthesis", "Was the synthesis appropriate given the nature and similarity in the research questions, study designs and outcomes?"),
    ("ROBIS_4.4", "ROBIS_D4_synthesis", "Was between-study variation (heterogeneity) minimal or addressed in the synthesis?"),
    ("ROBIS_4.5", "ROBIS_D4_synthesis", "Were the findings robust, e.g. as demonstrated through funnel plot or sensitivity analyses?"),
    ("ROBIS_4.6", "ROBIS_D4_synthesis", "Were biases in primary studies minimal or addressed in the synthesis?"),
    # Phase 3: Overall risk of bias
    ("ROBIS_P3_A", "ROBIS_P3_overall", "Did the interpretation of findings address all of the concerns identified in Domains 1 to 4?"),
    ("ROBIS_P3_B", "ROBIS_P3_overall", "Was the relevance of identified studies to the review's research question appropriately considered?"),
    ("ROBIS_P3_C", "ROBIS_P3_overall", "Did the reviewers avoid emphasizing results on the basis of their statistical significance?"),
)


class ReviewAppraisalInput(BaseModel):
    review_id: str
    pdf_path: Optional[str] = None
    mode: Literal["amstar2", "robis", "both"] = "both"
    meta_analysis_conducted: bool = True


class AMSTAR2Result(BaseModel):
    review_id: str
    item_answers: dict[str, AmstarAnswer]
    critical_flaws: list[int] = Field(default_factory=list)
    non_critical_weaknesses: list[int] = Field(default_factory=list)
    overall_confidence: AMSTAR2Confidence
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class ROBISResult(BaseModel):
    review_id: str
    domain_concerns: dict[str, ROBISConcern]
    overall_risk: ROBISConcern
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)


class UmbrellaAppraisalResult(BaseModel):
    review_id: str
    mode: Literal["amstar2", "robis", "both"] = "both"
    amstar2: Optional[AMSTAR2Result] = None
    robis: Optional[ROBISResult] = None
    human_verified: bool = False
    human_override: str = ""


def compute_amstar2_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    review_id: str,
    meta_analysis_conducted: bool = True,
) -> AMSTAR2Result:
    """Official AMSTAR 2 deterministic scoring explicitly weighting Critical Domains."""
    by_qid = {a.question_id: a for a in answers}
    item_answers: dict[str, AmstarAnswer] = {}
    critical_flaws: list[int] = []
    non_critical_weaknesses: list[int] = []
    cleaned: list[SignalingAnswer] = []

    for item_no, qid, _qtext, is_critical in AMSTAR2_ITEMS:
        raw = by_qid.get(qid) or by_qid.get(str(item_no))
        if raw is None:
            norm: AmstarAnswer = "NA" if (not meta_analysis_conducted and item_no in AMSTAR2_META_ANALYSIS_OPTIONAL) else "NO"
            ans_obj = SignalingAnswer(question_id=qid, domain="AMSTAR2", answer=norm)
        else:
            norm = normalize_amstar_answer(raw.answer)
            # Only items 2, 4, 7, 8, 9 accept Partial Yes; normalize invalid PY safely
            if norm == "PARTIAL_YES" and item_no not in AMSTAR2_PARTIAL_YES_ALLOWED:
                norm = "NO"
            if norm == "NA" and item_no not in AMSTAR2_META_ANALYSIS_OPTIONAL:
                norm = "NO"
            if not meta_analysis_conducted and item_no in AMSTAR2_META_ANALYSIS_OPTIONAL:
                norm = "NA"
            ans_obj = raw.model_copy(update={"question_id": qid, "domain": "AMSTAR2", "answer": norm})

        cleaned.append(ans_obj)
        item_answers[qid] = norm

        # Per AMSTAR 2 guidance: PARTIAL_YES counts as meeting minimum criteria (NOT a flaw);
        # NA on MA-optional items when no MA performed is NOT a flaw.
        is_flaw = norm == "NO"
        if is_flaw:
            if is_critical:
                critical_flaws.append(item_no)
            else:
                non_critical_weaknesses.append(item_no)

    n_crit = len(critical_flaws)
    n_non_crit = len(non_critical_weaknesses)
    if n_crit > 1:
        confidence: AMSTAR2Confidence = "Critically Low"
    elif n_crit == 1:
        confidence = "Low"
    elif n_non_crit > 1:
        confidence = "Moderate"
    else:
        confidence = "High"

    return AMSTAR2Result(
        review_id=review_id,
        item_answers=item_answers,
        critical_flaws=critical_flaws,
        non_critical_weaknesses=non_critical_weaknesses,
        overall_confidence=confidence,
        signaling_answers=cleaned,
    )


def _score_robis_phase2_domain(ans_list: list[CochraneAnswer]) -> ROBISConcern:
    """Deterministic ROBIS Phase 2 concern rating from domain signaling answers."""
    if not ans_list:
        return "Unclear"
    no_cnt = sum(1 for a in ans_list if a in {"N", "PN"})
    ni_cnt = sum(1 for a in ans_list if a == "NI")
    if no_cnt >= 1:
        return "High"
    if ni_cnt >= 2 or (ni_cnt == 1 and len(ans_list) <= 3):
        return "Unclear"
    if all(a in {"Y", "PY"} for a in ans_list):
        return "Low"
    return "Low" if no_cnt == 0 and ni_cnt == 1 else "Unclear"


def compute_robis_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    review_id: str,
) -> ROBISResult:
    """Deterministic ROBIS 3-phase / 4-domain Risk of Bias scoring."""
    q_to_dom = {qid: dom for qid, dom, _ in ROBIS_QUESTIONS}
    by_dom: dict[str, list[CochraneAnswer]] = {
        "ROBIS_D1_eligibility": [],
        "ROBIS_D2_identification": [],
        "ROBIS_D3_collection_appraisal": [],
        "ROBIS_D4_synthesis": [],
        "ROBIS_P3_overall": [],
    }
    by_qid = {a.question_id: a for a in answers}
    cleaned: list[SignalingAnswer] = []

    for qid, dom, _qtext in ROBIS_QUESTIONS:
        raw = by_qid.get(qid)
        if raw is None:
            norm: CochraneAnswer = "NI"
            ans_obj = SignalingAnswer(question_id=qid, domain=dom, answer="NI")
        else:
            norm = normalize_cochrane_answer(raw.answer)
            ans_obj = raw.model_copy(update={"question_id": qid, "domain": dom, "answer": norm})
        cleaned.append(ans_obj)
        by_dom[dom].append(norm)

    domain_concerns: dict[str, ROBISConcern] = {
        "ROBIS_D1_eligibility": _score_robis_phase2_domain(by_dom["ROBIS_D1_eligibility"]),
        "ROBIS_D2_identification": _score_robis_phase2_domain(by_dom["ROBIS_D2_identification"]),
        "ROBIS_D3_collection_appraisal": _score_robis_phase2_domain(by_dom["ROBIS_D3_collection_appraisal"]),
        "ROBIS_D4_synthesis": _score_robis_phase2_domain(by_dom["ROBIS_D4_synthesis"]),
    }

    # Phase 3 overall risk of bias
    p3_ans = by_dom["ROBIS_P3_overall"]
    high_domains = sum(1 for v in domain_concerns.values() if v == "High")
    unclear_domains = sum(1 for v in domain_concerns.values() if v == "Unclear")

    if any(a in {"N", "PN"} for a in p3_ans) or high_domains >= 2:
        overall: ROBISConcern = "High"
    elif high_domains == 1 and not all(a in {"Y", "PY"} for a in p3_ans):
        overall = "High"
    elif any(a == "NI" for a in p3_ans) or unclear_domains >= 2:
        overall = "Unclear"
    elif high_domains == 0 and unclear_domains == 0:
        overall = "Low"
    else:
        overall = "Low" if all(a in {"Y", "PY"} for a in p3_ans) and high_domains == 0 else "Unclear"

    return ROBISResult(
        review_id=review_id,
        domain_concerns=domain_concerns,
        overall_risk=overall,
        signaling_answers=cleaned,
    )


class AMSTAR2ROBISAssessor:
    """Umbrella Review appraisal engine running AMSTAR 2 and ROBIS via ``EXTRACTION_MODEL``."""

    def __init__(
        self,
        *,
        llm_client: Optional[LLMClient] = None,
        parse_cache: Optional[DoclingParseCache] = None,
        project_dir: Optional[Path | str] = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> None:
        self.llm = llm_client or LLMClient(default_stage="appraisal")
        self.parse_cache = parse_cache or DoclingParseCache(resolve_cache_db_path(project_dir))
        self.parser_fn = parser_fn
        fallback = (
            "You are an Umbrella Review AMSTAR 2 & ROBIS signaling extractor routed to EXTRACTION_MODEL.\n"
            "For AMSTAR2_* items answer ONLY YES, PARTIAL_YES (when applicable), NO, or NA.\n"
            "For ROBIS_* items answer ONLY Y, PY, PN, N, or NI.\n"
            "Do NOT compute AMSTAR 2 confidence or ROBIS risk of bias ratings. Provide verbatim_quote and page."
        )
        self._system_prompt = load_appraisal_prompt("amstar2-robis-appraisal", fallback)

    def _build_user_prompt(self, review: ReviewAppraisalInput, parsed: CachedPDFParse) -> str:
        sections: list[str] = []
        if review.mode in {"amstar2", "both"}:
            a_lines = "\n".join(
                f"- {qid} ({'CRITICAL' if crit else 'Non-critical'}): {qtext}"
                for _num, qid, qtext, crit in AMSTAR2_ITEMS
            )
            sections.append(f"### AMSTAR 2 ITEMS (answer YES / PARTIAL_YES / NO / NA):\n{a_lines}")
        if review.mode in {"robis", "both"}:
            r_lines = "\n".join(
                f"- [{dom}] {qid}: {qtext}" for qid, dom, qtext in ROBIS_QUESTIONS
            )
            sections.append(f"### ROBIS QUESTIONS (answer Y / PY / PN / N / NI):\n{r_lines}")
        context = build_appraisal_context(parsed)
        return (
            f"=== UMBRELLA REVIEW APPRAISAL: {review.review_id} ===\n"
            + "\n\n".join(sections)
            + "\n\n"
            + context
        )

    async def aassess_review(
        self,
        review: ReviewAppraisalInput,
        *,
        parsed: Optional[CachedPDFParse] = None,
    ) -> UmbrellaAppraisalResult:
        if parsed is None:
            if not review.pdf_path:
                raise ValueError(f"ReviewAppraisalInput for {review.review_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(review.pdf_path, parser_fn=self.parser_fn)

        resp = await aquery_structured_compat(
            self.llm,
            self._system_prompt,
            self._build_user_prompt(review, parsed),
            SignalingBatchResponse,
            stage="appraisal",
        )
        verified = verify_signaling_answers(resp.answers, parsed)

        amstar2_res: Optional[AMSTAR2Result] = None
        robis_res: Optional[ROBISResult] = None
        if review.mode in {"amstar2", "both"}:
            a_ans = [a for a in verified if a.question_id.startswith("AMSTAR2")]
            amstar2_res = compute_amstar2_from_signaling(
                a_ans,
                review_id=review.review_id,
                meta_analysis_conducted=review.meta_analysis_conducted,
            )
        if review.mode in {"robis", "both"}:
            r_ans = [a for a in verified if a.question_id.startswith("ROBIS")]
            robis_res = compute_robis_from_signaling(r_ans, review_id=review.review_id)

        return UmbrellaAppraisalResult(
            review_id=review.review_id,
            mode=review.mode,
            amstar2=amstar2_res,
            robis=robis_res,
        )

    async def aassess_batch(
        self,
        reviews: Sequence[ReviewAppraisalInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[UmbrellaAppraisalResult]:
        limit = resolve_max_concurrency(max_concurrency)
        prepared: list[tuple[ReviewAppraisalInput, CachedPDFParse]] = []
        for rv in reviews:
            if not rv.pdf_path:
                raise ValueError(f"ReviewAppraisalInput for {rv.review_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(rv.pdf_path, parser_fn=self.parser_fn)
            prepared.append((rv, parsed))

        async def _worker(item: tuple[ReviewAppraisalInput, CachedPDFParse]) -> UmbrellaAppraisalResult:
            rv, parsed = item
            return await self.aassess_review(rv, parsed=parsed)

        return await run_bounded_async(prepared, _worker, max_concurrency=limit)

    def assess_batch(
        self,
        reviews: Sequence[ReviewAppraisalInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[UmbrellaAppraisalResult]:
        return run_coro_sync(self.aassess_batch(reviews, max_concurrency=max_concurrency))


def export_amstar2_robis_outputs(
    results: Sequence[UmbrellaAppraisalResult],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/amstar2_robis_results.json`` and ``audit_exports/amstar2_robis_review.csv``."""
    meta_payload = {
        "schema_version": "1.0",
        "tool": "amstar2_robis",
        "locked": bool(locked),
        "review_count": len(results),
        "results": [r.model_dump(mode="json") for r in results],
    }
    saved_meta = save_appraisal_meta(meta_payload, meta_path)

    rows: list[dict[str, Any]] = []
    for res in results:
        if res.amstar2 is not None:
            a2 = res.amstar2
            first_q = next((a for a in a2.signaling_answers if a.verbatim_quote), None)
            rows.append(
                {
                    "study_id": res.review_id,
                    "outcome": "review_quality",
                    "tool": "amstar2",
                    "domain_or_item": (
                        f"critical_flaws={a2.critical_flaws}; "
                        f"non_critical={a2.non_critical_weaknesses}"
                    ),
                    "ai_rating": a2.overall_confidence,
                    "overall_rating": a2.overall_confidence,
                    "signaling_summary": "; ".join(f"{k}={v}" for k, v in a2.item_answers.items()),
                    "verbatim_quote": first_q.verbatim_quote if first_q else "",
                    "page": "" if (first_q is None or first_q.page is None) else first_q.page,
                    "human_verified": "true" if res.human_verified else "false",
                    "human_override": res.human_override,
                    "reviewer_notes": "",
                }
            )
        if res.robis is not None:
            rb = res.robis
            first_rq = next((a for a in rb.signaling_answers if a.verbatim_quote), None)
            rows.append(
                {
                    "study_id": res.review_id,
                    "outcome": "review_risk_of_bias",
                    "tool": "robis",
                    "domain_or_item": "; ".join(f"{k}={v}" for k, v in rb.domain_concerns.items()),
                    "ai_rating": rb.overall_risk,
                    "overall_rating": rb.overall_risk,
                    "signaling_summary": "; ".join(f"{a.question_id}={a.answer}" for a in rb.signaling_answers),
                    "verbatim_quote": first_rq.verbatim_quote if first_rq else "",
                    "page": "" if (first_rq is None or first_rq.page is None) else first_rq.page,
                    "human_verified": "true" if res.human_verified else "false",
                    "human_override": res.human_override,
                    "reviewer_notes": "",
                }
            )
    saved_csv = export_appraisal_review_csv(rows, csv_path)
    return saved_meta, saved_csv
