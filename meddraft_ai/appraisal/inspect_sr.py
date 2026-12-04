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


class InspectIntegrityFlag(BaseModel):
    """Single deterministic or API trustworthiness finding."""

    code: str
    category: Literal["registry", "publication_notice", "statistics", "governance"]
    severity: FlagSeverity
    message: str
    evidence: str = ""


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
    """Complete INSPECT-SR output for one study."""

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
    meta_payload = {
        "schema_version": "1.0",
        "tool": "inspect_sr",
        "locked": bool(locked),
        "study_count": len(results),
        "summary_counts": summary_counts,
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
        rows.append(
            {
                "study_id": res.study_id,
                "outcome": "study_integrity",
                "tool": "inspect_sr",
                "domain_or_item": "overall_trustworthiness",
                "ai_rating": res.status,
                "overall_rating": res.status,
                "signaling_summary": (
                    f"reg={res.registration_timing}; retraction={res.retraction_status}; "
                    f"flags=[{flag_codes}]"
                ),
                "verbatim_quote": first_quote,
                "page": first_page,
                "human_verified": "true" if res.human_verified else "false",
                "human_override": res.human_override,
                "reviewer_notes": "",
            }
        )
    saved_csv = export_appraisal_review_csv(rows, csv_path)
    return saved_meta, saved_csv
