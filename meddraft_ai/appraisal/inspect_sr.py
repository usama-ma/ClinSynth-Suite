"""INSPECT-SR hybrid trustworthiness & integrity preflight engine.

Runs FIRST before statistical pooling or GRADE certainty rating:
1. Bounded async API checks: ClinicalTrials.gov prospective vs. retrospective
   registration timing, CrossRef update notices, and PubMed retraction /
   expression-of-concern / erratum flags.
2. Deterministic Python baseline-table sanity checks: sample-size sums,
   impossible percentages, SD/SE plausibility, identical multi-arm values,
   and Welch t-test p-value consistency (with pure-Python fallback).
3. LLM (``EXTRACTION_MODEL``) governance signaling checks (ethics/IRB, consent,
   recruitment timeline plausibility, funding/COI) strictly anchored with
   ``verbatim_quote`` + ``page``.
4. Deterministic Python status classification: ``PASS``, ``CONCERN``,
   ``QUARANTINE``, plus sensitivity-analysis exclusion flags, exported to
   ``meta/inspect_sr_results.json`` and ``audit_exports/inspect_sr_review.csv``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence
from urllib.parse import quote as url_quote

import requests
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
    InspectSRCheckAnswer,
    InspectSRJudgement,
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


TrustworthinessStatus = Literal["PASS", "CONCERN", "QUARANTINE"]
FlagSeverity = Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
InspectSRDomainJudgement = Literal[
    "No concerns",
    "Some concerns",
    "Serious concerns",
    "Not assessed (early termination)",
]

RAISE_NON_ACCUSATORY_NOTE = (
    "INSPECT-SR assessments evaluate study trustworthiness for evidence synthesis inclusion "
    "(Wilkinson et al., BMJ 2026;394:e100611; v1.1.2) and do not constitute findings or "
    "accusations of research misconduct or intent."
)

INSPECT_SR_DOMAINS: tuple[str, ...] = (
    "D1_post_publication",
    "D2_conduct_governance",
    "D3_text_figures",
    "D4_results",
)

INSPECT_SR_DOMAIN_TITLES: dict[str, str] = {
    "D1_post_publication": "Domain 1: Inspecting post-publication notices",
    "D2_conduct_governance": "Domain 2: Inspecting conduct, governance, and transparency",
    "D3_text_figures": "Domain 3: Inspecting text and figures",
    "D4_results": "Domain 4: Inspecting results in the study",
}

INSPECT_SR_CHECKS_21: tuple[tuple[str, str, str], ...] = (
    # Domain 1: Post-publication notices (3 checks)
    ("1.1", "D1_post_publication", "1.1. Does the study have an associated retraction (or withdrawal/removal without replacement)?"),
    ("1.2", "D1_post_publication", "1.2. Does the study have an associated expression of concern, editor note, or relevant post-publication notice/PubPeer correspondence?"),
    ("1.3", "D1_post_publication", "1.3. Do other studies by the research team highlight causes for trustworthiness concern (retractions, EoCs, post-publication notices)?"),
    # Domain 2: Conduct, governance, and transparency (5 checks)
    ("2.1", "D2_conduct_governance", "2.1. Are there concerns relating to ethical approval (panel/board, reference number, approval date, or reused approval number)?"),
    ("2.2", "D2_conduct_governance", "2.2. Are there concerns relating to the timing (record history v1 vs recruitment start) or absence of study registration?"),
    ("2.3", "D2_conduct_governance", "2.3. Are there important non-RoB inconsistencies between publication and early registration/protocol documents?"),
    ("2.4", "D2_conduct_governance", "2.4. Is participant recruitment (cohort size vs incidence, catchment, dates, follow-up vs submission, CONSORT flow) implausible?"),
    ("2.5", "D2_conduct_governance", "2.5. Are reported methods (staffing, sites, clinical visits, equipment) implausible given stated resources and funding?"),
    # Domain 3: Text and figures (2 checks)
    ("3.1", "D3_text_figures", "3.1. Are there concerns relating to duplicated text/tables, incompatible study text, or tortured phrases?"),
    ("3.2", "D3_text_figures", "3.2. Is there evidence of manipulation or improper duplication of figures or plot panels?"),
    # Domain 4: Results in the study (11 checks)
    ("4.1", "D4_results", "4.1. Are there unexplained discrepancies between reported data and participant eligibility criteria?"),
    ("4.2", "D4_results", "4.2. Are participant group allocation numbers implausible given the reported randomization/allocation method?"),
    ("4.3", "D4_results", "4.3. Are any baseline data implausible (identical arms, repeating digits, clinical anomalies; separating SE/SD mixups)?"),
    ("4.4", "D4_results", "4.4. Are there discrepancies between results reported in figures, tables, abstract, and main text?"),
    ("4.5", "D4_results", "4.5. Are the numbers of participants lost to follow-up implausible given trial duration and context?"),
    ("4.6", "D4_results", "4.6. Are there unexplained inconsistencies in participant counts across baseline, CONSORT, sample-size calculation, and results?"),
    ("4.7", "D4_results", "4.7. Are outcome data or estimated treatment effects implausible (duplication across trials or extreme meta-analytic divergence)?"),
    ("4.8", "D4_results", "4.8. Are the means and variances/SDs of integer-valued measures or integer percentages impossible (GRIM / GRIMMER)?"),
    ("4.9", "D4_results", "4.9. Are there statistical errors (rounding-aware continuous t-test consistency or categorical test checks)?"),
    ("4.10", "D4_results", "4.10. Are any other mathematical contradictions implied by the data (subgroup vs overall, scale bounds, or impossible count relations)?"),
    ("4.11", "D4_results", "4.11. Are there unexplained inconsistencies in methods or results across multiple publications describing the same trial?"),
)

_ACCUSATORY_PATTERNS = re.compile(
    r"\b(fraud(?:ulent)?|scientific misconduct|deliberately falsified|fabricated by intent|guilty of misconduct)\b",
    re.IGNORECASE,
)


class InspectIntegrityFlag(BaseModel):
    """Single deterministic or API trustworthiness finding."""

    code: str
    category: Literal["registry", "publication_notice", "statistics", "governance"]
    severity: FlagSeverity
    message: str
    evidence: str = ""


class InspectSRCheckRecord(BaseModel):
    """Single INSPECT-SR v1.1.2 check response within one of the 4 domains."""

    check_id: str
    domain: str = ""
    question: str = ""
    response: InspectSRCheckAnswer = "Unclear"
    reviewer_comments: str = ""
    verbatim_quote: str = ""
    page: Optional[int] = None
    forensic_evidence: dict[str, Any] = Field(default_factory=dict)
    retracted_and_replaced: bool = False


class InspectSRDomainAssessment(BaseModel):
    """Domain-level INSPECT-SR v1.1.2 judgement and check responses."""

    domain: str
    domain_title: str = ""
    judgement: InspectSRDomainJudgement = "Some concerns"
    rationale: str = ""
    checks: list[InspectSRCheckRecord] = Field(default_factory=list)


class InspectSRRecheckLog(BaseModel):
    """Mandatory re-check log per INSPECT-SR v1.1.2 (Checks 1.1, 1.2 pre-submission; Check 4.7 post-meta-analysis)."""

    initial_check_date: str = ""
    presubmission_recheck_1_1_date: str = ""
    presubmission_recheck_1_2_date: str = ""
    post_meta_analysis_recheck_4_7_date: str = ""
    recheck_notes: str = ""


class InspectSRCorrespondenceRecord(BaseModel):
    """Tracking author communication, IPD requests, and Cochrane journal-reporting template status."""

    authors_contacted: bool = False
    contact_date: str = ""
    author_response_summary: str = ""
    ipd_requested: bool = False
    ipd_received: bool = False
    cochrane_journal_report_status: Literal["not_needed", "planned", "drafted", "submitted"] = "not_needed"
    journal_report_date: str = ""


class InspectSRSensitivityPartition(BaseModel):
    """Upstream study routing into primary synthesis vs sensitivity analyses and excluded studies."""

    mode: Literal["strict_primary", "inclusive_primary"] = "strict_primary"
    primary_analysis_ids: list[str] = Field(default_factory=list)
    sensitivity_analysis_ids: list[str] = Field(default_factory=list)
    excluded_serious_ids: list[str] = Field(default_factory=list)
    some_concerns_ids: list[str] = Field(default_factory=list)
    no_concerns_ids: list[str] = Field(default_factory=list)


class InspectSRStudyInput(BaseModel):
    """Input payload for a study undergoing INSPECT-SR trustworthiness checks."""

    study_id: str
    pdf_path: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    nct_id: Optional[str] = None
    enrollment_start_date: Optional[str] = None
    baseline_table: dict[str, Any] = Field(default_factory=dict)


class InspectSRStudyResult(BaseModel):
    """Complete INSPECT-SR output for one study (legacy Phase 3 + official v1.1.2 parity)."""

    study_id: str
    status: TrustworthinessStatus
    exclude_in_primary_sensitivity: bool = False
    exclude_in_sensitivity_analysis: bool = False
    registration_timing: str = "not_checked"
    retraction_status: str = "clear"
    flags: list[InspectIntegrityFlag] = Field(default_factory=list)
    governance_answers: list[SignalingAnswer] = Field(default_factory=list)
    api_metadata: dict[str, Any] = Field(default_factory=dict)
    human_verified: bool = False
    human_override: str = ""
    # Official INSPECT-SR v1.1.2 (2026) extensions
    unique_id: str = ""
    assessor: str = ""
    reference: str = ""
    version: str = "1.1.2"
    overall_judgement: Optional[InspectSRJudgement] = None
    judgement_confirmed_by_reviewer: bool = False
    overall_justification: str = ""
    alternative_explanations_ruled_out: bool = False
    early_terminated: bool = False
    early_termination_check: str = ""
    early_termination_reason: str = ""
    domains: dict[str, InspectSRDomainAssessment] = Field(default_factory=dict)
    recheck_log: InspectSRRecheckLog = Field(default_factory=InspectSRRecheckLog)
    correspondence: InspectSRCorrespondenceRecord = Field(default_factory=InspectSRCorrespondenceRecord)
    forensic_audit: dict[str, Any] = Field(default_factory=dict)
    raise_compliance_note: str = RAISE_NON_ACCUSATORY_NOTE


_JUDGEMENT_TO_STATUS: dict[InspectSRJudgement, tuple[TrustworthinessStatus, bool, bool]] = {
    "No concerns": ("PASS", False, False),
    "Some concerns": ("CONCERN", False, True),
    "Serious concerns": ("QUARANTINE", True, True),
}

_STATUS_TO_JUDGEMENT: dict[str, InspectSRJudgement] = {
    "PASS": "No concerns",
    "CONCERN": "Some concerns",
    "QUARANTINE": "Serious concerns",
}

_SEVERITY_RANK: dict[str, int] = {
    "No concerns": 0,
    "Some concerns": 1,
    "Serious concerns": 2,
}


def resolve_inspect_sr_judgement(res: InspectSRStudyResult) -> InspectSRJudgement:
    """Resolve effective v1.1.2 overall judgement from explicit v1.1.2 or legacy status."""
    ov = str(res.human_override or "").strip()
    if ov in _JUDGEMENT_TO_STATUS:
        return ov  # type: ignore[return-value]
    if ov.upper() in _STATUS_TO_JUDGEMENT:
        return _STATUS_TO_JUDGEMENT[ov.upper()]
    if res.overall_judgement in _JUDGEMENT_TO_STATUS:
        return res.overall_judgement
    return _STATUS_TO_JUDGEMENT.get(str(res.status).upper(), "Some concerns")


def _validate_neutral_language(text: str) -> str:
    clean = (text or "").strip()
    if _ACCUSATORY_PATTERNS.search(clean):
        raise ValueError(
            "RAISE compliance violation: INSPECT-SR assessments must use neutral trustworthiness "
            "wording and must not frame concerns as accusations of misconduct or fraud."
        )
    return clean


def build_inspect_sr_assessment(
    study_id: str,
    check_responses: Sequence[InspectSRCheckRecord] = (),
    *,
    unique_id: str = "",
    assessor: str = "",
    reference: str = "",
    domain_judgements: Optional[dict[str, InspectSRJudgement]] = None,
    domain_rationales: Optional[dict[str, str]] = None,
    overall_judgement: Optional[InspectSRJudgement] = None,
    overall_justification: str = "",
    alternative_explanations_ruled_out: bool = False,
    early_terminate_on_check: Optional[str] = None,
    early_termination_reason: str = "",
    recheck_log: Optional[InspectSRRecheckLog] = None,
    correspondence: Optional[InspectSRCorrespondenceRecord] = None,
    forensic_audit: Optional[dict[str, Any]] = None,
    reviewer_confirmed: bool = True,
    require_comments: bool = False,
    registration_timing: str = "not_checked",
    retraction_status: str = "clear",
    flags: Sequence[InspectIntegrityFlag] = (),
    human_verified: bool = False,
) -> InspectSRStudyResult:
    """Assemble an official INSPECT-SR v1.1.2 study assessment enforcing non-algorithmic
    reviewer judgement, RAISE compliance, early termination, severity floors, and v1.1 escalation.
    """
    uid = (unique_id or "").strip() or f"{study_id}__inspect_sr"
    provided_by_id: dict[str, InspectSRCheckRecord] = {
        str(c.check_id).strip(): c for c in check_responses if str(c.check_id).strip()
    }
    dom_judgements = dict(domain_judgements or {})
    dom_rats = dict(domain_rationales or {})

    for rtext in [overall_justification, early_termination_reason, *dom_rats.values()]:
        _validate_neutral_language(rtext)
    for chk in provided_by_id.values():
        _validate_neutral_language(chk.reviewer_comments)
        if require_comments and not chk.reviewer_comments.strip():
            raise ValueError(f"Check {chk.check_id} requires non-empty reviewer_comments.")

    check_order = [cid for cid, _d, _q in INSPECT_SR_CHECKS_21]
    stop_cid = str(early_terminate_on_check or "").strip()
    early_stop_idx: Optional[int] = None

    if stop_cid:
        stop_rec = provided_by_id.get(stop_cid)
        if stop_cid == "1.1" and stop_rec is not None and stop_rec.retracted_and_replaced:
            raise ValueError(
                "Check 1.1 indicates retraction with a replacement version; assess the replacement "
                "version rather than early-terminating on the retracted record."
            )
        if stop_cid not in check_order:
            raise ValueError(f"Unknown INSPECT-SR check ID for early termination: {stop_cid!r}")
        early_stop_idx = check_order.index(stop_cid)
        if not reviewer_confirmed:
            raise ValueError("Early termination requires explicit reviewer confirmation.")

    dom_by_checks: dict[str, list[InspectSRCheckRecord]] = {d: [] for d in INSPECT_SR_DOMAINS}
    stop_domain: Optional[str] = None
    if early_stop_idx is not None:
        stop_domain = INSPECT_SR_CHECKS_21[early_stop_idx][1]

    for idx, (cid, dom, qtext) in enumerate(INSPECT_SR_CHECKS_21):
        orig = provided_by_id.get(cid)
        if early_stop_idx is not None and idx > early_stop_idx:
            rec = InspectSRCheckRecord(
                check_id=cid,
                domain=dom,
                question=qtext,
                response="Not assessed (early termination)",
                reviewer_comments=orig.reviewer_comments if orig else f"Not assessed due to early termination at check {stop_cid}.",
            )
        elif orig is not None:
            rec = orig.model_copy(update={"domain": dom, "question": orig.question or qtext})
        else:
            rec = InspectSRCheckRecord(check_id=cid, domain=dom, question=qtext, response="Unclear")
        dom_by_checks[dom].append(rec)

    domains: dict[str, InspectSRDomainAssessment] = {}
    stop_dom_idx = INSPECT_SR_DOMAINS.index(stop_domain) if stop_domain in INSPECT_SR_DOMAINS else None

    for d_idx, dom in enumerate(INSPECT_SR_DOMAINS):
        if stop_dom_idx is not None and d_idx > stop_dom_idx:
            domains[dom] = InspectSRDomainAssessment(
                domain=dom,
                domain_title=INSPECT_SR_DOMAIN_TITLES[dom],
                judgement="Not assessed (early termination)",
                rationale=f"Domain not assessed due to Serious concerns early termination at check {stop_cid}.",
                checks=dom_by_checks[dom],
            )
            continue

        if stop_dom_idx is not None and d_idx == stop_dom_idx:
            d_judg: InspectSRDomainJudgement = dom_judgements.get(dom, "Serious concerns")
            if d_judg != "Serious concerns":
                raise ValueError(
                    f"Early termination at check {stop_cid} in {dom} requires domain judgement 'Serious concerns'."
                )
        else:
            if dom not in dom_judgements or not reviewer_confirmed:
                raise ValueError(
                    f"INSPECT-SR judgements are non-algorithmic: explicit reviewer domain judgement "
                    f"required for {dom} (never auto-computed solely from check counts)."
                )
            d_judg = dom_judgements[dom]

        domains[dom] = InspectSRDomainAssessment(
            domain=dom,
            domain_title=INSPECT_SR_DOMAIN_TITLES[dom],
            judgement=d_judg,
            rationale=dom_rats.get(dom, ""),
            checks=dom_by_checks[dom],
        )

    assessed_ranks = [
        _SEVERITY_RANK[d.judgement]
        for d in domains.values()
        if d.judgement in _SEVERITY_RANK
    ]
    max_dom_rank = max(assessed_ranks) if assessed_ranks else 1
    some_concerns_domains = [k for k, d in domains.items() if d.judgement == "Some concerns"]

    if early_stop_idx is not None:
        eff_overall: InspectSRJudgement = overall_judgement or "Serious concerns"
        if eff_overall != "Serious concerns":
            raise ValueError("Early-terminated INSPECT-SR assessments must have overall_judgement='Serious concerns'.")
        eff_just = (
            overall_justification.strip()
            or early_termination_reason.strip()
            or f"Serious concerns established at Check {stop_cid}; assessment terminated early."
        )
    else:
        if overall_judgement is None or not reviewer_confirmed:
            raise ValueError(
                "INSPECT-SR v1.1.2 requires explicit reviewer confirmation of overall_judgement "
                "('No concerns' | 'Some concerns' | 'Serious concerns'); never derived purely algorithmically."
            )
        eff_overall = overall_judgement
        ov_rank = _SEVERITY_RANK[eff_overall]

        # Enforce severity floor unless exceptional justified override provided
        if ov_rank < max_dom_rank and not overall_justification.strip():
            raise ValueError(
                f"Overall study judgement {eff_overall!r} is less severe than worst domain rating; "
                "provide explicit overall_justification if overriding."
            )

        # Cumulative escalation (v1.1): multiple Some concerns -> Serious concerns requires justification + alternative explanations ruled out
        if max_dom_rank == 1 and eff_overall == "Serious concerns":
            if len(some_concerns_domains) < 2:
                raise ValueError(
                    "Escalating to 'Serious concerns' overall from domain-level 'Some concerns' requires "
                    "multiple domains with 'Some concerns'."
                )
            if not overall_justification.strip():
                raise ValueError(
                    "Cumulative escalation from multiple 'Some concerns' domains to 'Serious concerns' "
                    "requires a non-empty overall_justification."
                )
            if not alternative_explanations_ruled_out:
                raise ValueError(
                    "Cumulative escalation to 'Serious concerns' requires alternative_explanations_ruled_out=True "
                    "(confirming benign explanations such as journal word limits were ruled out)."
                )
        eff_just = overall_justification.strip()

    legacy_status, excl_prim, excl_sens = _JUDGEMENT_TO_STATUS[eff_overall]
    ret_status = retraction_status
    if stop_cid == "1.1" or (
        provided_by_id.get("1.1") and provided_by_id["1.1"].response == "Yes" and not provided_by_id["1.1"].retracted_and_replaced
    ):
        ret_status = "retracted"

    return InspectSRStudyResult(
        unique_id=uid,
        study_id=study_id,
        assessor=assessor,
        reference=reference,
        status=legacy_status,
        exclude_in_primary_sensitivity=excl_prim,
        exclude_in_sensitivity_analysis=excl_sens,
        registration_timing=registration_timing,
        retraction_status=ret_status,
        flags=list(flags),
        human_verified=human_verified,
        version="1.1.2",
        overall_judgement=eff_overall,
        judgement_confirmed_by_reviewer=bool(reviewer_confirmed),
        overall_justification=eff_just,
        alternative_explanations_ruled_out=alternative_explanations_ruled_out,
        early_terminated=(early_stop_idx is not None),
        early_termination_check=stop_cid,
        early_termination_reason=early_termination_reason,
        domains=domains,
        recheck_log=recheck_log or InspectSRRecheckLog(),
        correspondence=correspondence or InspectSRCorrespondenceRecord(),
        forensic_audit=dict(forensic_audit or {}),
        raise_compliance_note=RAISE_NON_ACCUSATORY_NOTE,
    )


def partition_inspect_sr_studies(
    results: Sequence[InspectSRStudyResult],
    *,
    mode: Literal["strict_primary", "inclusive_primary"] = "strict_primary",
) -> InspectSRSensitivityPartition:
    """Partition assessed trials into primary analysis, sensitivity analysis, and Serious-concerns exclusions."""
    no_ids: list[str] = []
    some_ids: list[str] = []
    serious_ids: list[str] = []

    for res in results:
        j = resolve_inspect_sr_judgement(res)
        if j == "Serious concerns":
            serious_ids.append(res.study_id)
        elif j == "Some concerns":
            some_ids.append(res.study_id)
        else:
            no_ids.append(res.study_id)

    if mode == "strict_primary":
        primary = list(no_ids)
        sensitivity = [*no_ids, *some_ids]
    else:
        primary = [*no_ids, *some_ids]
        sensitivity = list(no_ids)

    return InspectSRSensitivityPartition(
        mode=mode,
        primary_analysis_ids=primary,
        sensitivity_analysis_ids=sensitivity,
        excluded_serious_ids=serious_ids,
        some_concerns_ids=some_ids,
        no_concerns_ids=no_ids,
    )


def check_inspect_sr_prefinalization_gate(
    results: Sequence[InspectSRStudyResult],
    *,
    meta_analysis_completed: bool = True,
    require_human_verified: bool = True,
) -> dict[str, Any]:
    """Verify mandatory pre-submission Check 1.1/1.2 and post-meta-analysis Check 4.7 re-checks."""
    blocking: list[str] = []
    warnings: list[str] = []

    for res in results:
        judg = resolve_inspect_sr_judgement(res)
        if require_human_verified and not res.human_verified:
            blocking.append(f"{res.study_id}: INSPECT-SR assessment not marked human_verified.")

        log = res.recheck_log
        if not log.presubmission_recheck_1_1_date.strip():
            blocking.append(f"{res.study_id}: Missing pre-submission re-check date for Check 1.1 (retractions).")
        if not log.presubmission_recheck_1_2_date.strip():
            blocking.append(f"{res.study_id}: Missing pre-submission re-check date for Check 1.2 (EoCs / notices).")

        if judg != "Serious concerns" and meta_analysis_completed and not log.post_meta_analysis_recheck_4_7_date.strip():
            blocking.append(
                f"{res.study_id}: Missing post-meta-analysis Check 4.7 re-check date for included trial."
            )

        if judg == "Serious concerns" and res.correspondence.cochrane_journal_report_status == "not_needed":
            warnings.append(
                f"{res.study_id}: Rated Serious concerns; verify whether Cochrane journal-reporting template is warranted."
            )

    return {
        "passed": len(blocking) == 0,
        "blocking_issues": blocking,
        "warnings": warnings,
        "study_count": len(results),
    }


INSPECT_GOVERNANCE_QUESTIONS: tuple[tuple[str, str], ...] = (
    (
        "INSP_ETHICS",
        "Does the paper report formal IRB or Research Ethics Committee approval (including committee name or protocol/reference number)?",
    ),
    (
        "INSP_CONSENT",
        "Does the paper report obtaining informed participant/parental consent (or an explicit ethics waiver)?",
    ),
    (
        "INSP_TIMELINE",
        "Is the stated participant recruitment period, duration, and sample size internally plausible relative to the study setting and publication year?",
    ),
    (
        "INSP_FUNDING",
        "Are funding sources, sponsor roles, and author conflicts of interest explicitly disclosed?",
    ),
)


# ---------------------------------------------------------------------------
# Pure-Python Statistical Sanity & Welch t-test P-Value Verification
# ---------------------------------------------------------------------------

def _two_sided_t_pvalue(t_stat: float, df: float) -> float:
    """Compute two-sided Student's t p-value with pure-Python normal/erfc fallback."""
    t_abs = abs(float(t_stat))
    if not math.isfinite(t_abs) or df <= 0:
        return 1.0
    try:
        from scipy.stats import t as scipy_t

        return float(max(0.0, min(1.0, 2.0 * scipy_t.sf(t_abs, df))))
    except Exception:
        pass

    # Pure-Python Cornish-Fisher / Wallace z-transform for Student-t into normal erfc
    # Matches scipy closely for df >= 2 without external numerical dependencies.
    c = 1.0 - 1.0 / (4.0 * df)
    denom = math.sqrt(max(1e-12, 1.0 + (t_abs * t_abs) / (2.0 * df)))
    if df >= 30:
        z = t_abs * c / denom
    else:
        # Bailey (1980) refinement for smaller degrees of freedom
        z = math.sqrt(max(0.0, df * math.log1p((t_abs * t_abs) / df))) * (
            1.0 - 1.0 / (4.0 * df) + (7.0 / (96.0 * df * df))
        )
    p = math.erfc(z / math.sqrt(2.0))
    return float(max(0.0, min(1.0, p)))


def compute_welch_p_value(
    n1: int,
    mean1: float,
    sd1: float,
    n2: int,
    mean2: float,
    sd2: float,
) -> tuple[float, float]:
    """Return ``(t_statistic, two_sided_p_value)`` using Welch's unequal-variance t-test."""
    if n1 <= 1 or n2 <= 1:
        raise ValueError("Sample sizes n1 and n2 must exceed 1 for Welch t-test.")
    if sd1 < 0 or sd2 < 0:
        raise ValueError("Standard deviations must be non-negative.")

    v1 = (sd1 * sd1) / n1
    v2 = (sd2 * sd2) / n2
    se_diff = math.sqrt(v1 + v2)
    if se_diff == 0.0:
        return (0.0 if mean1 == mean2 else math.inf), (1.0 if mean1 == mean2 else 0.0)

    t_stat = (mean1 - mean2) / se_diff
    num = (v1 + v2) ** 2
    den = (v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1)
    df = num / den if den > 0 else float(n1 + n2 - 2)
    return float(t_stat), _two_sided_t_pvalue(t_stat, df)


def run_baseline_sanity_checks(baseline_table: dict[str, Any]) -> list[InspectIntegrityFlag]:
    """Deterministic Python checks for baseline-table arithmetic, dispersion, and p-value anomalies.

    Supported optional keys in ``baseline_table``:
    - ``total_n`` (int) and ``arm_ns`` (dict[str, int] or list[int])
    - ``percentages`` (list[{label, count, denom, reported_pct}])
    - ``continuous_vars`` (list[{name, arms: [{name, n, mean, sd, reported_se}], reported_p}])
    """
    if not baseline_table:
        return []
    flags: list[InspectIntegrityFlag] = []

    # 1. Sample-size sum verification
    total_n = baseline_table.get("total_n")
    raw_arm_ns = baseline_table.get("arm_ns")
    if total_n is not None and raw_arm_ns:
        arm_vals = list(raw_arm_ns.values()) if isinstance(raw_arm_ns, dict) else list(raw_arm_ns)
        try:
            arm_ints = [int(x) for x in arm_vals]
            if any(x <= 0 for x in arm_ints):
                flags.append(
                    InspectIntegrityFlag(
                        code="STAT_NONPOSITIVE_ARM_N",
                        category="statistics",
                        severity="HIGH",
                        message="Baseline table contains non-positive arm sample size.",
                        evidence=f"arm_ns={arm_vals}",
                    )
                )
            if sum(arm_ints) != int(total_n):
                flags.append(
                    InspectIntegrityFlag(
                        code="STAT_SAMPLE_SUM_MISMATCH",
                        category="statistics",
                        severity="HIGH",
                        message=f"Sum of arm sample sizes ({sum(arm_ints)}) does not equal reported total_n ({total_n}).",
                        evidence=f"sum={sum(arm_ints)} vs total_n={total_n}",
                    )
                )
        except (TypeError, ValueError):
            pass

    # 2. Percentage range & count/denominator consistency
    for entry in baseline_table.get("percentages") or []:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label") or "percentage_cell")
        rep_pct = entry.get("reported_pct")
        count = entry.get("count")
        denom = entry.get("denom")
        if rep_pct is not None:
            try:
                pct_val = float(rep_pct)
                if pct_val < 0.0 or pct_val > 100.0:
                    flags.append(
                        InspectIntegrityFlag(
                            code="STAT_IMPOSSIBLE_PERCENTAGE",
                            category="statistics",
                            severity="CRITICAL",
                            message=f"Impossible percentage ({pct_val}%) for '{label}'.",
                            evidence=f"reported_pct={pct_val}",
                        )
                    )
                elif count is not None and denom is not None and float(denom) > 0:
                    expected_pct = 100.0 * float(count) / float(denom)
                    if abs(pct_val - expected_pct) > 1.5:
                        flags.append(
                            InspectIntegrityFlag(
                                code="STAT_PERCENTAGE_MISMATCH",
                                category="statistics",
                                severity="HIGH",
                                message=(
                                    f"Percentage mismatch for '{label}': reported {pct_val:.1f}% vs "
                                    f"computed {count}/{denom} = {expected_pct:.1f}%."
                                ),
                                evidence=f"{count}/{denom} ({expected_pct:.2f}% vs {pct_val}%)",
                            )
                        )
            except (TypeError, ValueError):
                pass

    # 3. Continuous variables: negative SD, zero-variance arms, SE/SD swaps, identical arms, Welch p-value check
    identical_arm_vars = 0
    for var in baseline_table.get("continuous_vars") or []:
        if not isinstance(var, dict):
            continue
        vname = str(var.get("name") or "variable")
        arms = [a for a in (var.get("arms") or []) if isinstance(a, dict)]

        for idx, arm in enumerate(arms):
            n_val = arm.get("n")
            mean_val = arm.get("mean")
            sd_val = arm.get("sd")
            if sd_val is not None:
                try:
                    sd_f = float(sd_val)
                    if sd_f < 0:
                        flags.append(
                            InspectIntegrityFlag(
                                code="STAT_NEGATIVE_SD",
                                category="statistics",
                                severity="CRITICAL",
                                message=f"Negative SD ({sd_f}) reported for '{vname}' arm #{idx + 1}.",
                                evidence=f"{vname}: sd={sd_f}",
                            )
                        )
                    elif sd_f == 0.0 and n_val is not None and int(n_val) >= 5:
                        flags.append(
                            InspectIntegrityFlag(
                                code="STAT_ZERO_VARIANCE",
                                category="statistics",
                                severity="MODERATE",
                                message=f"Implausible zero SD for continuous variable '{vname}' with n={n_val}.",
                                evidence=f"{vname}: n={n_val}, sd=0",
                            )
                        )
                    # Optional check: SE accidentally mislabeled or excessively tight dispersion
                    if (
                        mean_val is not None
                        and n_val is not None
                        and int(n_val) >= 16
                        and sd_f > 0
                        and abs(float(mean_val)) > 0
                        and sd_f / abs(float(mean_val)) < 0.005
                    ):
                        flags.append(
                            InspectIntegrityFlag(
                                code="STAT_SUSPECT_SD_TOO_SMALL",
                                category="statistics",
                                severity="MODERATE",
                                message=f"Suspiciously tiny SD relative to mean in '{vname}' (possible SD/SE confusion).",
                                evidence=f"mean={mean_val}, sd={sd_f}, n={n_val}",
                            )
                        )
                except (TypeError, ValueError):
                    pass

        # Identical baseline mean & SD between first two arms
        if len(arms) >= 2:
            a1, a2 = arms[0], arms[1]
            if (
                a1.get("mean") is not None
                and a2.get("mean") is not None
                and a1.get("sd") is not None
                and a2.get("sd") is not None
                and float(a1["mean"]) == float(a2["mean"])
                and float(a1["sd"]) == float(a2["sd"])
                and float(a1["sd"]) > 0
            ):
                identical_arm_vars += 1

            # Welch t-test p-value consistency
            rep_p = var.get("reported_p")
            if (
                rep_p is not None
                and all(k in a1 and a1[k] is not None for k in ("n", "mean", "sd"))
                and all(k in a2 and a2[k] is not None for k in ("n", "mean", "sd"))
            ):
                try:
                    n1, m1, s1 = int(a1["n"]), float(a1["mean"]), float(a1["sd"])
                    n2, m2, s2 = int(a2["n"]), float(a2["mean"]), float(a2["sd"])
                    rep_p_f = float(rep_p)
                    if rep_p_f < 0.0 or rep_p_f > 1.0:
                        flags.append(
                            InspectIntegrityFlag(
                                code="STAT_IMPOSSIBLE_PVALUE",
                                category="statistics",
                                severity="CRITICAL",
                                message=f"Impossible p-value ({rep_p_f}) for '{vname}'.",
                                evidence=f"reported_p={rep_p_f}",
                            )
                        )
                    elif n1 > 1 and n2 > 1 and s1 >= 0 and s2 >= 0:
                        t_stat, comp_p = compute_welch_p_value(n1, m1, s1, n2, m2, s2)
                        sig_disagreement = (rep_p_f < 0.05) != (comp_p < 0.05)
                        diff = abs(rep_p_f - comp_p)
                        if (sig_disagreement and diff > 0.05) or diff > 0.20:
                            flags.append(
                                InspectIntegrityFlag(
                                    code="STAT_PVALUE_INCONSISTENCY",
                                    category="statistics",
                                    severity="HIGH" if sig_disagreement else "MODERATE",
                                    message=(
                                        f"Baseline p-value inconsistency for '{vname}': reported p={rep_p_f:.4f} vs "
                                        f"Welch recalculated p={comp_p:.4f} (t={t_stat:.2f})."
                                    ),
                                    evidence=f"reported_p={rep_p_f}, welch_p={comp_p:.4f}",
                                )
                            )
                except (TypeError, ValueError):
                    pass

    if identical_arm_vars >= 2:
        flags.append(
            InspectIntegrityFlag(
                code="STAT_IDENTICAL_BASELINE_ARMS",
                category="statistics",
                severity="HIGH",
                message=f"Exact identical mean and SD across independent arms in {identical_arm_vars} baseline variables.",
                evidence=f"identical_var_count={identical_arm_vars}",
            )
        )

    return flags


# ---------------------------------------------------------------------------
# External API Integrity Checks (ClinicalTrials.gov, CrossRef, PubMed)
# ---------------------------------------------------------------------------

def _default_http_get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    headers = {"User-Agent": "ClinSynth-Suite/1.0 (mailto:research@clinsynth.local)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return dict(resp.json())


def _parse_flexible_date(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    clean = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            dt = datetime.strptime(clean[: len(fmt.replace("%Y", "2020").replace("%m", "01").replace("%d", "01"))], fmt)
            return dt
        except ValueError:
            continue
    match = re.search(r"(\d{4})-(\d{2})(?:-(\d{2}))?", clean)
    if match:
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3) or 1)
        try:
            return datetime(y, m, d)
        except ValueError:
            return None
    match_y = re.search(r"\b(19\d{2}|20\d{2})\b", clean)
    if match_y:
        return datetime(int(match_y.group(1)), 1, 1)
    return None


def check_trial_registration_timing(
    nct_id: Optional[str],
    *,
    enrollment_start_date: Optional[str] = None,
    ctg_fetcher: Optional[Callable[[str], dict[str, Any]]] = None,
) -> tuple[str, list[InspectIntegrityFlag], dict[str, Any]]:
    """Verify whether ClinicalTrials.gov registration was prospective vs retrospective."""
    if not nct_id or not str(nct_id).strip():
        return "not_registered", [], {}

    clean_nct = str(nct_id).strip().upper()
    fetcher = ctg_fetcher or fetch_ctg_study
    try:
        study_payload = fetcher(clean_nct)
    except Exception as exc:
        return "lookup_error", [
            InspectIntegrityFlag(
                code="REG_LOOKUP_ERROR",
                category="registry",
                severity="LOW",
                message=f"Could not fetch {clean_nct} from ClinicalTrials.gov: {exc}",
                evidence=clean_nct,
            )
        ], {"nct_id": clean_nct, "error": str(exc)}

    proto = study_payload.get("protocolSection", {}) if isinstance(study_payload, dict) else {}
    status_mod = proto.get("statusModule", {}) if isinstance(proto, dict) else {}

    reg_raw = (
        status_mod.get("studyFirstPostDateStruct", {}).get("date")
        or status_mod.get("studyFirstSubmitDate")
        or study_payload.get("studyFirstPostDate")
        or ""
    )
    start_raw = (
        enrollment_start_date
        or status_mod.get("startDateStruct", {}).get("date")
        or study_payload.get("startDate")
        or ""
    )

    reg_dt = _parse_flexible_date(reg_raw)
    start_dt = _parse_flexible_date(start_raw)
    meta = {
        "nct_id": clean_nct,
        "registration_date": reg_raw,
        "start_date": start_raw,
        "overall_status": status_mod.get("overallStatus", ""),
    }

    if reg_dt is None or start_dt is None:
        return "unclear", [], meta

    # Allow 30-day administrative grace window before calling retrospective
    delta_days = (reg_dt - start_dt).days
    meta["registration_lag_days"] = delta_days
    if delta_days > 30:
        return "retrospective", [
            InspectIntegrityFlag(
                code="REG_RETROSPECTIVE",
                category="registry",
                severity="HIGH",
                message=(
                    f"Trial {clean_nct} registered {delta_days} days AFTER participant enrollment started "
                    f"(registered {reg_raw}, started {start_raw})."
                ),
                evidence=f"registered={reg_raw}, start={start_raw}",
            )
        ], meta

    return "prospective", [], meta


def check_crossref_and_pubmed_notices(
    *,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    http_get_json: Optional[Callable[[str], dict[str, Any]]] = None,
) -> tuple[str, list[InspectIntegrityFlag], dict[str, Any]]:
    """Inspect CrossRef & PubMed metadata for retractions, expressions of concern, and errata."""
    get_json = http_get_json or _default_http_get_json
    flags: list[InspectIntegrityFlag] = []
    meta: dict[str, Any] = {}
    status = "clear"

    if doi and str(doi).strip():
        clean_doi = str(doi).strip()
        try:
            cr = get_json(f"https://api.crossref.org/works/{url_quote(clean_doi, safe='')}")
            msg = cr.get("message", cr) if isinstance(cr, dict) else {}
            updates = msg.get("update-to") or msg.get("updated-by") or []
            notices: list[str] = []
            for upd in updates if isinstance(updates, list) else []:
                if isinstance(upd, dict):
                    notices.append(str(upd.get("type") or upd.get("label") or "").lower())
            title_list = msg.get("title") or []
            cr_title = " ".join(str(t) for t in title_list).lower() if isinstance(title_list, list) else str(title_list).lower()
            meta["crossref_updates"] = notices

            joined = " ".join(notices) + " " + cr_title
            if "retract" in joined:
                status = "retracted"
                flags.append(
                    InspectIntegrityFlag(
                        code="PUB_CROSSREF_RETRACTION",
                        category="publication_notice",
                        severity="CRITICAL",
                        message=f"CrossRef reports retraction notice for DOI {clean_doi}.",
                        evidence=f"doi={clean_doi}, notices={notices}",
                    )
                )
            elif "expression" in joined and "concern" in joined:
                if status == "clear":
                    status = "expression_of_concern"
                flags.append(
                    InspectIntegrityFlag(
                        code="PUB_CROSSREF_EOC",
                        category="publication_notice",
                        severity="HIGH",
                        message=f"CrossRef reports expression of concern for DOI {clean_doi}.",
                        evidence=f"doi={clean_doi}, notices={notices}",
                    )
                )
            elif "erratum" in joined or "corrigendum" in joined or "correction" in joined:
                if status == "clear":
                    status = "erratum"
                flags.append(
                    InspectIntegrityFlag(
                        code="PUB_CROSSREF_ERRATUM",
                        category="publication_notice",
                        severity="MODERATE",
                        message=f"CrossRef reports published erratum/correction for DOI {clean_doi}.",
                        evidence=f"doi={clean_doi}, notices={notices}",
                    )
                )
        except Exception as exc:
            meta["crossref_error"] = str(exc)

    if pmid and str(pmid).strip():
        clean_pmid = re.sub(r"\D+", "", str(pmid))
        if clean_pmid:
            try:
                pm = get_json(
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                    f"?db=pubmed&id={clean_pmid}&retmode=json"
                )
                rec = pm.get("result", {}).get(clean_pmid, {})
                pubtypes = [str(p).lower() for p in (rec.get("pubtype") or [])]
                history_refs = [str(r.get("reftype") or "").lower() for r in (rec.get("references") or []) if isinstance(r, dict)]
                meta["pubmed_pubtype"] = pubtypes
                meta["pubmed_reftypes"] = history_refs
                combined = " ".join(pubtypes + history_refs)
                if "retracted publication" in combined or "retraction in" in combined:
                    status = "retracted"
                    flags.append(
                        InspectIntegrityFlag(
                            code="PUB_PUBMED_RETRACTION",
                            category="publication_notice",
                            severity="CRITICAL",
                            message=f"PubMed flags PMID {clean_pmid} as retracted.",
                            evidence=f"pmid={clean_pmid}, tags={pubtypes + history_refs}",
                        )
                    )
                elif "expression of concern" in combined:
                    if status != "retracted":
                        status = "expression_of_concern"
                    flags.append(
                        InspectIntegrityFlag(
                            code="PUB_PUBMED_EOC",
                            category="publication_notice",
                            severity="HIGH",
                            message=f"PubMed flags PMID {clean_pmid} with an Expression of Concern.",
                            evidence=f"pmid={clean_pmid}",
                        )
                    )
                elif "published erratum" in combined or "erratum in" in combined:
                    if status == "clear":
                        status = "erratum"
                    flags.append(
                        InspectIntegrityFlag(
                            code="PUB_PUBMED_ERRATUM",
                            category="publication_notice",
                            severity="MODERATE",
                            message=f"PubMed flags PMID {clean_pmid} with a Published Erratum.",
                            evidence=f"pmid={clean_pmid}",
                        )
                    )
            except Exception as exc:
                meta["pubmed_error"] = str(exc)

    return status, flags, meta


# ---------------------------------------------------------------------------
# Deterministic Trustworthiness Classification (Strict Python Rule Engine)
# ---------------------------------------------------------------------------

def _extract_governance_flags(
    governance_answers: Sequence[SignalingAnswer],
) -> list[InspectIntegrityFlag]:
    gov_flags: list[InspectIntegrityFlag] = []
    by_qid = {a.question_id: a for a in governance_answers}

    ethics_ans = by_qid.get("INSP_ETHICS")
    if ethics_ans and normalize_binary_answer(ethics_ans.answer) == "NO":
        gov_flags.append(
            InspectIntegrityFlag(
                code="GOV_NO_ETHICS",
                category="governance",
                severity="HIGH",
                message="No ethics committee / IRB approval reported.",
                evidence=ethics_ans.verbatim_quote,
            )
        )
    timeline_ans = by_qid.get("INSP_TIMELINE")
    if timeline_ans and normalize_binary_answer(timeline_ans.answer) == "NO":
        gov_flags.append(
            InspectIntegrityFlag(
                code="GOV_IMPLAUSIBLE_TIMELINE",
                category="governance",
                severity="HIGH",
                message="Reported recruitment timeline appears implausible.",
                evidence=timeline_ans.verbatim_quote,
            )
        )
    consent_ans = by_qid.get("INSP_CONSENT")
    if consent_ans and normalize_binary_answer(consent_ans.answer) == "NO":
        gov_flags.append(
            InspectIntegrityFlag(
                code="GOV_NO_CONSENT",
                category="governance",
                severity="MODERATE",
                message="Informed participant consent not reported.",
                evidence=consent_ans.verbatim_quote,
            )
        )
    return gov_flags


def classify_inspect_sr_status(
    *,
    flags: list[InspectIntegrityFlag],
    retraction_status: str,
    governance_answers: list[SignalingAnswer],
) -> tuple[TrustworthinessStatus, bool, bool]:
    """Compute ``(status, exclude_in_primary_sensitivity, exclude_in_sensitivity_analysis)``."""
    all_flags = list(flags) + _extract_governance_flags(governance_answers)
    has_critical = any(f.severity == "CRITICAL" for f in all_flags)
    high_count = sum(1 for f in all_flags if f.severity == "HIGH")
    mod_count = sum(1 for f in all_flags if f.severity == "MODERATE")

    if retraction_status == "retracted" or has_critical or high_count >= 2:
        return "QUARANTINE", True, True
    if high_count == 1 or mod_count >= 1:
        return "CONCERN", False, True
    return "PASS", False, False


# ---------------------------------------------------------------------------
# Hybrid INSPECT-SR Engine
# ---------------------------------------------------------------------------

class InspectSREngine:
    """Runs API integrity checks, deterministic statistical checks, and LLM governance passes."""

    def __init__(
        self,
        *,
        llm_client: Optional[LLMClient] = None,
        parse_cache: Optional[DoclingParseCache] = None,
        project_dir: Optional[Path | str] = None,
        http_get_json: Optional[Callable[[str], dict[str, Any]]] = None,
        ctg_fetcher: Optional[Callable[[str], dict[str, Any]]] = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> None:
        self.llm = llm_client or LLMClient(default_stage="appraisal")
        self.parse_cache = parse_cache or DoclingParseCache(resolve_cache_db_path(project_dir))
        self.http_get_json = http_get_json
        self.ctg_fetcher = ctg_fetcher
        self.parser_fn = parser_fn
        fallback = (
            "You are an INSPECT-SR trustworthiness governance reviewer routed to EXTRACTION_MODEL.\n"
            "Answer ONLY the provided governance questions with values YES, NO, UNCLEAR, or NA.\n"
            "Do NOT decide PASS, CONCERN, or QUARANTINE. Supply an exact verbatim_quote and integer page for every answer."
        )
        self._system_prompt = load_appraisal_prompt("inspect-sr-appraisal", fallback)

    def _build_governance_prompt(self, study_id: str, parsed: CachedPDFParse) -> str:
        q_block = "\n".join(f"- {qid}: {qtext}" for qid, qtext in INSPECT_GOVERNANCE_QUESTIONS)
        context = build_appraisal_context(parsed)
        return (
            f"=== INSPECT-SR GOVERNANCE CHECK: {study_id} ===\n"
            f"Answer EVERY question ID below strictly using YES, NO, UNCLEAR, or NA:\n{q_block}\n\n"
            + context
        )

    def _run_api_and_stats(
        self, study: InspectSRStudyInput
    ) -> tuple[str, str, list[InspectIntegrityFlag], dict[str, Any]]:
        reg_timing, reg_flags, reg_meta = check_trial_registration_timing(
            study.nct_id,
            enrollment_start_date=study.enrollment_start_date,
            ctg_fetcher=self.ctg_fetcher,
        )
        ret_status, pub_flags, pub_meta = check_crossref_and_pubmed_notices(
            doi=study.doi,
            pmid=study.pmid,
            http_get_json=self.http_get_json,
        )
        stat_flags = run_baseline_sanity_checks(study.baseline_table)
        combined_flags = reg_flags + pub_flags + stat_flags
        combined_meta = {**reg_meta, **pub_meta}
        return reg_timing, ret_status, combined_flags, combined_meta

    async def aevaluate_study(
        self,
        study: InspectSRStudyInput,
        *,
        parsed: Optional[CachedPDFParse] = None,
    ) -> InspectSRStudyResult:
        """Evaluate one study using bounded async API + LLM governance + deterministic math."""
        if parsed is None and study.pdf_path:
            parsed = self.parse_cache.get_or_parse(study.pdf_path, parser_fn=self.parser_fn)

        reg_timing, ret_status, api_stat_flags, api_meta = await self._arun_api_and_stats(study)

        gov_answers: list[SignalingAnswer] = []
        if parsed is not None:
            raw_resp = await aquery_structured_compat(
                self.llm,
                self._system_prompt,
                self._build_governance_prompt(study.study_id, parsed),
                SignalingBatchResponse,
                stage="appraisal",
            )
            gov_answers = verify_signaling_answers(raw_resp.answers, parsed)

        status, excl_primary, excl_sens = classify_inspect_sr_status(
            flags=api_stat_flags,
            retraction_status=ret_status,
            governance_answers=gov_answers,
        )
        all_flags = list(api_stat_flags) + _extract_governance_flags(gov_answers)

        return InspectSRStudyResult(
            study_id=study.study_id,
            status=status,
            exclude_in_primary_sensitivity=excl_primary,
            exclude_in_sensitivity_analysis=excl_sens,
            registration_timing=reg_timing,
            retraction_status=ret_status,
            flags=all_flags,
            governance_answers=gov_answers,
            api_metadata=api_meta,
        )

    async def aevaluate_batch(
        self,
        studies: Sequence[InspectSRStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[InspectSRStudyResult]:
        """Run INSPECT-SR across studies with bounded async concurrency for API + LLM calls."""
        limit = resolve_max_concurrency(max_concurrency)
        # Pre-populate / read SQLite SHA-256 parse cache on calling thread first
        parsed_map: dict[str, Optional[CachedPDFParse]] = {}
        for st in studies:
            parsed_map[st.study_id] = (
                self.parse_cache.get_or_parse(st.pdf_path, parser_fn=self.parser_fn)
                if st.pdf_path
                else None
            )

        async def _api_worker(st: InspectSRStudyInput) -> tuple[str, str, list[InspectIntegrityFlag], dict[str, Any]]:
            return await self._arun_api_and_stats(st)

        api_results = await run_bounded_async(list(studies), _api_worker, max_concurrency=limit)

        async def _full_worker(idx_st: tuple[int, InspectSRStudyInput]) -> InspectSRStudyResult:
            idx, st = idx_st
            reg_timing, ret_status, api_stat_flags, api_meta = api_results[idx]
            parsed = parsed_map.get(st.study_id)
            gov_answers: list[SignalingAnswer] = []
            if parsed is not None:
                raw_resp = await aquery_structured_compat(
                    self.llm,
                    self._system_prompt,
                    self._build_governance_prompt(st.study_id, parsed),
                    SignalingBatchResponse,
                    stage="appraisal",
                )
                gov_answers = verify_signaling_answers(raw_resp.answers, parsed)

            status, excl_primary, excl_sens = classify_inspect_sr_status(
                flags=api_stat_flags,
                retraction_status=ret_status,
                governance_answers=gov_answers,
            )
            all_flags = list(api_stat_flags) + _extract_governance_flags(gov_answers)
            return InspectSRStudyResult(
                study_id=st.study_id,
                status=status,
                exclude_in_primary_sensitivity=excl_primary,
                exclude_in_sensitivity_analysis=excl_sens,
                registration_timing=reg_timing,
                retraction_status=ret_status,
                flags=all_flags,
                governance_answers=gov_answers,
                api_metadata=api_meta,
            )

        return await run_bounded_async(
            list(enumerate(studies)),
            _full_worker,
            max_concurrency=limit,
        )

    async def _arun_api_and_stats(
        self, study: InspectSRStudyInput
    ) -> tuple[str, str, list[InspectIntegrityFlag], dict[str, Any]]:
        import asyncio

        return await asyncio.to_thread(self._run_api_and_stats, study)

    def evaluate_batch(
        self,
        studies: Sequence[InspectSRStudyInput],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[InspectSRStudyResult]:
        return run_coro_sync(self.aevaluate_batch(studies, max_concurrency=max_concurrency))


def export_inspect_sr_outputs(
    results: Sequence[InspectSRStudyResult],
    *,
    meta_path: Path | str,
    csv_path: Path | str,
    locked: bool = False,
) -> tuple[Path, Path]:
    """Write ``meta/inspect_sr_results.json`` and ``audit_exports/inspect_sr_review.csv``."""
    summary_counts = {
        "PASS": sum(1 for r in results if r.status == "PASS"),
        "CONCERN": sum(1 for r in results if r.status == "CONCERN"),
        "QUARANTINE": sum(1 for r in results if r.status == "QUARANTINE"),
    }
    judgements = [resolve_inspect_sr_judgement(r) for r in results]
    v112_counts = {
        "No concerns": sum(1 for j in judgements if j == "No concerns"),
        "Some concerns": sum(1 for j in judgements if j == "Some concerns"),
        "Serious concerns": sum(1 for j in judgements if j == "Serious concerns"),
    }
    strict_part = partition_inspect_sr_studies(results, mode="strict_primary").model_dump(mode="json")
    incl_part = partition_inspect_sr_studies(results, mode="inclusive_primary").model_dump(mode="json")
    meta_payload = {
        "schema_version": "2.0",
        "tool": "inspect_sr",
        "version": "1.1.2",
        "locked": bool(locked),
        "study_count": len(results),
        "summary_counts": summary_counts,
        "v1_1_2_summary_counts": v112_counts,
        "sensitivity_partitions": {
            "strict_primary": strict_part,
            "inclusive_primary": incl_part,
        },
        "results": [r.model_dump(mode="json") for r in results],
    }
    saved_meta = save_appraisal_meta(meta_payload, meta_path)

    rows: list[dict[str, Any]] = []
    for res in results:
        flag_codes = "; ".join(f"{f.code} ({f.severity})" for f in res.flags)
        first_quote = ""
        first_page: str | int = ""
        for ans in res.governance_answers:
            if ans.verbatim_quote:
                first_quote = ans.verbatim_quote
                first_page = "" if ans.page is None else ans.page
                break
        if not first_quote and res.domains:
            for d_obj in res.domains.values():
                for chk in d_obj.checks:
                    if chk.verbatim_quote or chk.reviewer_comments:
                        first_quote = chk.verbatim_quote or chk.reviewer_comments
                        first_page = "" if chk.page is None else chk.page
                        break
                if first_quote:
                    break
        rows.append(
            {
                "study_id": res.study_id,
                "outcome": "study_integrity",
                "tool": "inspect_sr",
                "domain_or_item": "overall_trustworthiness",
                "ai_rating": res.status,
                "overall_rating": res.status,
                "signaling_summary": (
                    f"judgement={resolve_inspect_sr_judgement(res)}; "
                    f"reg={res.registration_timing}; retraction={res.retraction_status}; "
                    f"flags=[{flag_codes}]"
                ),
                "verbatim_quote": first_quote,
                "page": first_page,
                "human_verified": "true" if res.human_verified else "false",
                "human_override": res.human_override,
                "reviewer_notes": res.overall_justification,
            }
        )
    saved_csv = export_appraisal_review_csv(rows, csv_path)
    return saved_meta, saved_csv
