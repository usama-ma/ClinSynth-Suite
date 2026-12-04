"""JBI Critical Appraisal Checklists & Newcastle-Ottawa Scale (NOS) engine.

Deterministic Python computes JBI quality percentages and risk bands plus
NOS domain star subtotals, total stars, and AHRQ quality ratings (``Good``,
``Fair``, ``Poor``). ``EXTRACTION_MODEL`` ONLY answers item-level signaling
questions with ``verbatim_quote`` + ``page`` over cached Docling IMRaD chunks.
Exports ``audit_exports/jbi_nos_review.csv`` -> ``meta/jbi_nos_results.json``.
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
    SignalingAnswer,
    SignalingBatchResponse,
    aquery_structured_compat,
    build_appraisal_context,
    export_appraisal_review_csv,
    load_appraisal_prompt,
    normalize_binary_answer,
    save_appraisal_meta,
    verify_signaling_answers,
)


JBINOSTool = Literal[
    "jbi_cross_sectional",
    "jbi_cohort",
    "jbi_case_control",
    "jbi_prevalence",
    "nos_cohort",
    "nos_case_control",
    "nos_cross_sectional",
]

# ---------------------------------------------------------------------------
# JBI Checklist Item Definitions
# ---------------------------------------------------------------------------

JBI_CHECKLISTS: dict[str, tuple[tuple[str, str], ...]] = {
    "jbi_cross_sectional": (
        ("JBI_CS_1", "Were the criteria for inclusion in the sample clearly defined?"),
        ("JBI_CS_2", "Were the study subjects and the setting described in detail?"),
        ("JBI_CS_3", "Was the exposure measured in a valid and reliable way?"),
        ("JBI_CS_4", "Were objective, standard criteria used for measurement of the condition?"),
        ("JBI_CS_5", "Were confounding factors identified?"),
        ("JBI_CS_6", "Were strategies to deal with confounding factors stated?"),
        ("JBI_CS_7", "Were the outcomes measured in a valid and reliable way?"),
        ("JBI_CS_8", "Was appropriate statistical analysis used?"),
    ),
    "jbi_cohort": (
        ("JBI_COH_1", "Were the two groups similar and recruited from the same population?"),
        ("JBI_COH_2", "Were the exposures measured similarly to assign people to both exposed and unexposed groups?"),
        ("JBI_COH_3", "Was the exposure measured in a valid and reliable way?"),
        ("JBI_COH_4", "Were confounding factors identified?"),
        ("JBI_COH_5", "Were strategies to deal with confounding factors stated?"),
        ("JBI_COH_6", "Were the groups/participants free of the outcome at the start of the study (or at exposure)?"),
        ("JBI_COH_7", "Were the outcomes measured in a valid and reliable way?"),
        ("JBI_COH_8", "Was the follow up time reported and sufficient to be long enough for outcomes to occur?"),
        ("JBI_COH_9", "Was follow up complete, and if not, were reasons for loss to follow up described and explored?"),
        ("JBI_COH_10", "Were strategies to address incomplete follow up utilized?"),
        ("JBI_COH_11", "Was appropriate statistical analysis used?"),
    ),
    "jbi_case_control": (
        ("JBI_CC_1", "Were the groups comparable other than the presence of disease in cases or absence in controls?"),
        ("JBI_CC_2", "Were cases and controls matched appropriately?"),
        ("JBI_CC_3", "Were the same criteria used for identification of cases and controls?"),
        ("JBI_CC_4", "Was exposure measured in a standard, valid and reliable way?"),
        ("JBI_CC_5", "Was exposure measured in the same way for cases and controls?"),
        ("JBI_CC_6", "Were confounding factors identified?"),
        ("JBI_CC_7", "Were strategies to deal with confounding factors stated?"),
        ("JBI_CC_8", "Were outcomes assessed in a standard, valid and reliable way for cases and controls?"),
        ("JBI_CC_9", "Was the exposure period of interest long enough to be meaningful?"),
        ("JBI_CC_10", "Was appropriate statistical analysis used?"),
    ),
    "jbi_prevalence": (
        ("JBI_PR_1", "Was the sample frame appropriate to address the target population?"),
        ("JBI_PR_2", "Were study participants sampled in an appropriate way?"),
        ("JBI_PR_3", "Was the sample size adequate?"),
        ("JBI_PR_4", "Were the study subjects and the setting described in detail?"),
        ("JBI_PR_5", "Was the data analysis conducted with sufficient coverage of the identified sample?"),
        ("JBI_PR_6", "Were valid methods used for the identification of the condition?"),
        ("JBI_PR_7", "Was the condition measured in a standard, reliable way for all participants?"),
        ("JBI_PR_8", "Was there appropriate statistical analysis?"),
        ("JBI_PR_9", "Was the response rate adequate, and if not, was the low response rate managed appropriately?"),
    ),
}

# ---------------------------------------------------------------------------
# Newcastle-Ottawa Scale Item Definitions (with max stars per item)
# ---------------------------------------------------------------------------

# Each entry: (question_id, subscale, max_stars, prompt_text)
NOS_SCALES: dict[str, tuple[tuple[str, str, int, str], ...]] = {
    "nos_cohort": (
        ("NOS_COH_S1", "Selection", 1, "Representativeness of the exposed cohort (1 star if truly/somewhat representative)?"),
        ("NOS_COH_S2", "Selection", 1, "Selection of the non-exposed cohort drawn from the same community?"),
        ("NOS_COH_S3", "Selection", 1, "Ascertainment of exposure via secure record or structured interview?"),
        ("NOS_COH_S4", "Selection", 1, "Demonstration that outcome of interest was not present at start of study?"),
        ("NOS_COH_C1", "Comparability", 1, "Comparability part 1: study controls for the most important primary confounder?"),
        ("NOS_COH_C2", "Comparability", 1, "Comparability part 2: study controls for any additional important confounder?"),
        ("NOS_COH_O1", "Outcome", 1, "Assessment of outcome via independent blind assessment or record linkage?"),
        ("NOS_COH_O2", "Outcome", 1, "Was follow-up long enough for outcomes to occur?"),
        ("NOS_COH_O3", "Outcome", 1, "Adequacy of follow-up of cohorts (complete or loss <20% / unlikely to introduce bias)?"),
    ),
    "nos_case_control": (
        ("NOS_CC_S1", "Selection", 1, "Is the case definition adequate (independent validation)?"),
        ("NOS_CC_S2", "Selection", 1, "Representativeness of the cases (consecutive or obviously representative)?"),
        ("NOS_CC_S3", "Selection", 1, "Selection of community controls?"),
        ("NOS_CC_S4", "Selection", 1, "Definition of controls (no history of disease)?"),
        ("NOS_CC_C1", "Comparability", 1, "Comparability part 1: study controls for most important primary factor?"),
        ("NOS_CC_C2", "Comparability", 1, "Comparability part 2: study controls for any additional factor?"),
        ("NOS_CC_E1", "Exposure", 1, "Ascertainment of exposure via secure record or blinded interview?"),
        ("NOS_CC_E2", "Exposure", 1, "Same method of ascertainment for cases and controls?"),
        ("NOS_CC_E3", "Exposure", 1, "Same non-response rate / low non-response for both groups?"),
    ),
    "nos_cross_sectional": (
        ("NOS_CS_S1", "Selection", 1, "Representativeness of the sample (truly/somewhat representative)?"),
        ("NOS_CS_S2", "Selection", 1, "Sample size justified and satisfactory?"),
        ("NOS_CS_S3", "Selection", 1, "Non-respondents: comparability between respondents and non-respondents established and satisfactory response rate?"),
        ("NOS_CS_S4", "Selection", 2, "Ascertainment of the exposure/risk factor using a validated measurement tool (answer YES_2 for 2 stars if validated tool, YES_1 for 1 star if non-validated tool described, NO for 0)?"),
        ("NOS_CS_C1", "Comparability", 1, "Comparability part 1: controls for most important confounding factor?"),
        ("NOS_CS_C2", "Comparability", 1, "Comparability part 2: controls for additional confounding factor?"),
        ("NOS_CS_O1", "Outcome", 2, "Assessment of the outcome via independent blind assessment or record linkage (YES_2 for 2 stars, YES_1 for 1 star self-report)?"),
        ("NOS_CS_O2", "Outcome", 1, "Statistical test clearly described and appropriate (confidence intervals & p-values presented)?"),
    ),
}


class JBINOSStudyInput(BaseModel):
    study_id: str
    outcome: str = "Primary Outcome"
    tool: JBINOSTool = "jbi_cross_sectional"
    pdf_path: Optional[str] = None


class JBINOSResult(BaseModel):
    study_id: str
    outcome: str
    tool: JBINOSTool
    score_value: float
    max_score: float
    percentage: float
    subscale_scores: dict[str, int] = Field(default_factory=dict)
    overall_rating: str
    signaling_answers: list[SignalingAnswer] = Field(default_factory=list)
    human_verified: bool = False
    human_override: str = ""


def _parse_nos_item_stars(raw_ans: Any, max_stars: int) -> int:
    s = str(raw_ans or "").strip().upper()
    if max_stars == 2:
        if s in {"YES_2", "2", "TWO", "YES"}:
            return 2
        if s in {"YES_1", "1", "ONE", "PARTIAL", "PARTIAL_YES"}:
            return 1
        return 0
    return 1 if normalize_binary_answer(s) == "YES" else 0


def compute_jbi_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    tool: JBINOSTool,
    outcome: str = "Primary Outcome",
) -> JBINOSResult:
    """Deterministically score a JBI Critical Appraisal Checklist."""
    items = JBI_CHECKLISTS[tool]
    by_qid = {a.question_id: a for a in answers}
    cleaned: list[SignalingAnswer] = []
    yes_count = 0
    applicable_count = 0

    for qid, _qtext in items:
        raw = by_qid.get(qid)
        if raw is None:
            norm = "UNCLEAR"
            ans_obj = SignalingAnswer(question_id=qid, domain="jbi_checklist", answer="UNCLEAR")
        else:
            norm = normalize_binary_answer(raw.answer)
            ans_obj = raw.model_copy(update={"answer": norm, "domain": "jbi_checklist"})
        cleaned.append(ans_obj)
        if norm != "NA":
            applicable_count += 1
            if norm == "YES":
                yes_count += 1

    pct = round((100.0 * yes_count / applicable_count), 2) if applicable_count > 0 else 0.0
    if pct >= 70.0:
        band = "Low risk of bias (High quality)"
    elif pct >= 50.0:
        band = "Moderate risk of bias (Moderate quality)"
    else:
        band = "High risk of bias (Low quality)"

    return JBINOSResult(
        study_id=study_id,
        outcome=outcome,
        tool=tool,
        score_value=float(yes_count),
        max_score=float(applicable_count),
        percentage=pct,
        subscale_scores={"yes": yes_count, "applicable": applicable_count},
        overall_rating=band,
        signaling_answers=cleaned,
    )


def compute_nos_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    tool: JBINOSTool,
    outcome: str = "Primary Outcome",
) -> JBINOSResult:
    """Deterministically compute NOS subscale stars, total stars, and AHRQ band."""
    items = NOS_SCALES[tool]
    by_qid = {a.question_id: a for a in answers}
    subscales: dict[str, int] = {}
    max_total = 0
    cleaned: list[SignalingAnswer] = []

    for qid, subscale, max_stars, _qtext in items:
        max_total += max_stars
        raw = by_qid.get(qid)
        if raw is None:
            stars = 0
            ans_obj = SignalingAnswer(question_id=qid, domain=subscale, answer="NO")
        else:
            stars = _parse_nos_item_stars(raw.answer, max_stars)
            norm_lbl = str(raw.answer).strip().upper() if max_stars == 2 else normalize_binary_answer(raw.answer)
            ans_obj = raw.model_copy(update={"answer": norm_lbl, "domain": subscale})
        cleaned.append(ans_obj)
        subscales[subscale] = subscales.get(subscale, 0) + stars

    total_stars = sum(subscales.values())
    pct = round((100.0 * total_stars / max_total), 2) if max_total > 0 else 0.0

    sel = subscales.get("Selection", 0)
    comp = subscales.get("Comparability", 0)
    out_or_exp = subscales.get("Outcome", subscales.get("Exposure", 0))

    # Deterministic AHRQ quality standard conversion
    if tool in {"nos_cohort", "nos_case_control"}:
        if sel >= 3 and comp >= 1 and out_or_exp >= 2:
            ahrq = "Good"
        elif sel == 2 and comp >= 1 and out_or_exp >= 2:
            ahrq = "Fair"
        else:
            ahrq = "Poor"
    else:
        # Adapted NOS cross-sectional (10-star scale)
        if total_stars >= 7 and sel >= 3 and comp >= 1 and out_or_exp >= 2:
            ahrq = "Good"
        elif total_stars >= 5 and comp >= 1:
            ahrq = "Fair"
        else:
            ahrq = "Poor"

    return JBINOSResult(
        study_id=study_id,
        outcome=outcome,
        tool=tool,
        score_value=float(total_stars),
        max_score=float(max_total),
        percentage=pct,
        subscale_scores=subscales,
        overall_rating=ahrq,
        signaling_answers=cleaned,
    )


def compute_jbi_nos_from_signaling(
    answers: Sequence[SignalingAnswer],
    *,
    study_id: str,
    tool: JBINOSTool,
    outcome: str = "Primary Outcome",
) -> JBINOSResult:
    if tool in JBI_CHECKLISTS:
        return compute_jbi_from_signaling(answers, study_id=study_id, tool=tool, outcome=outcome)
    if tool in NOS_SCALES:
        return compute_nos_from_signaling(answers, study_id=study_id, tool=tool, outcome=outcome)
    raise ValueError(f"Unsupported JBI/NOS tool: {tool!r}")


class JBINOSAssessor:
    """Observational / prevalence / cross-sectional JBI & NOS critical appraiser."""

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
            "You are a JBI / Newcastle-Ottawa Scale signaling extractor routed to EXTRACTION_MODEL.\n"
            "Answer ONLY individual checklist items using YES, NO, UNCLEAR, or NA (plus YES_2/YES_1 for 2-star NOS items).\n"
            "Do NOT calculate total percentage, star totals, or overall quality bands. Cite verbatim_quote and page."
        )
        self._system_prompt = load_appraisal_prompt("jbi-nos-appraisal", fallback)

    def _build_user_prompt(self, study: JBINOSStudyInput, parsed: CachedPDFParse) -> str:
        if study.tool in JBI_CHECKLISTS:
            q_lines = "\n".join(
                f"- {qid}: {qtext}" for qid, qtext in JBI_CHECKLISTS[study.tool]
            )
        else:
            q_lines = "\n".join(
                f"- [{sub} | max_stars={ms}] {qid}: {qtext}"
                for qid, sub, ms, qtext in NOS_SCALES[study.tool]
            )
        context = build_appraisal_context(parsed)
        return (
            f"=== {study.tool.upper()} APPRAISAL: {study.study_id} | OUTCOME: {study.outcome} ===\n"
            f"Answer every item ID listed below:\n{q_lines}\n\n"
            + context
        )

    async def aassess_study(
        self,
        study: JBINOSStudyInput,
        *,
        parsed: Optional[CachedPDFParse] = None,
    ) -> JBINOSResult:
        if parsed is None:
            if not study.pdf_path:
                raise ValueError(f"JBINOSStudyInput for {study.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(study.pdf_path, parser_fn=self.parser_fn)

        resp = await aquery_structured_compat(
            self.llm,
            self._system_prompt,
            self._build_user_prompt(study, parsed),
            SignalingBatchResponse,
            stage="appraisal",
        )
        verified = verify_signaling_answers(resp.answers, parsed)
        return compute_jbi_nos_from_signaling(
            verified,
            study_id=study.study_id,
            tool=study.tool,
            outcome=study.outcome,
        )

    async def aassess_batch(
        self,
        studies: Sequence[JBINOSStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[JBINOSResult]:
        limit = resolve_max_concurrency(max_concurrency)
        prepared: list[tuple[JBINOSStudyInput, CachedPDFParse]] = []
        for st in studies:
            if not st.pdf_path:
                raise ValueError(f"JBINOSStudyInput for {st.study_id} requires pdf_path.")
            parsed = self.parse_cache.get_or_parse(st.pdf_path, parser_fn=self.parser_fn)
            prepared.append((st, parsed))

        async def _worker(item: tuple[JBINOSStudyInput, CachedPDFParse]) -> JBINOSResult:
            st, parsed = item
            return await self.aassess_study(st, parsed=parsed)

        return await run_bounded_async(prepared, _worker, max_concurrency=limit)

    def assess_batch(
        self,
        studies: Sequence[JBINOSStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[JBINOSResult]:
        return run_coro_sync(self.aassess_batch(studies, max_concurrency=max_concurrency))


def export_jbi_nos_outputs(
    results: Sequence[JBINOSResult],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/jbi_nos_results.json`` and ``audit_exports/jbi_nos_review.csv``."""
    meta_payload = {
        "schema_version": "1.0",
        "tool": "jbi_nos",
        "locked": bool(locked),
        "study_count": len(results),
        "results": [r.model_dump(mode="json") for r in results],
    }
    saved_meta = save_appraisal_meta(meta_payload, meta_path)

    rows: list[dict[str, Any]] = []
    for res in results:
        sig_summary = "; ".join(f"{a.question_id}={a.answer}" for a in res.signaling_answers)
        first_q = next((a for a in res.signaling_answers if a.verbatim_quote), None)
        rows.append(
            {
                "study_id": res.study_id,
                "outcome": res.outcome,
                "tool": res.tool,
                "domain_or_item": f"score={res.score_value:g}/{res.max_score:g} ({res.percentage:.1f}%)",
                "ai_rating": res.overall_rating,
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
