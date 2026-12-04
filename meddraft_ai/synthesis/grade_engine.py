"""GRADE Evidence Profile & Summary of Findings (SoF) deterministic scoring engine.

Runs LAST per outcome using locked ``meta/`` inputs:
- Pooled effect size + 95% CI + $I^2$ / heterogeneity metrics
- Aggregated outcome-level Risk of Bias (RoB 2 / ROBINS-I / JBI / NOS)
- ``inspect_sr_results.json`` trustworthiness & sensitivity exclusion impact

Deterministic Python computes starting certainty (RCT=High/4, Observational=Low/2),
all 5 downgrade domains (Risk of Bias, Inconsistency, Indirectness, Imprecision,
Publication Bias), all 3 observational upgrade domains (Large Magnitude,
Dose-Response, Plausible Residual Confounding), and final clamped certainty
(``High``, ``Moderate``, ``Low``, ``Very Low``). ``WRITING_MODEL`` drafts
Summary of Findings footnotes strictly grounded in the deterministic rationale.

Exports ``meta/grade_evidence_profile.json`` and ``audit_exports/grade_review.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path


CertaintyLabel = Literal["High", "Moderate", "Low", "Very Low"]
StudyDesignClass = Literal["rct", "observational"]

_LEVEL_TO_LABEL: dict[int, CertaintyLabel] = {
    4: "High",
    3: "Moderate",
    2: "Low",
    1: "Very Low",
}


class GRADEDomainJudgment(BaseModel):
    domain: str
    adjustment: int = 0  # -2, -1, 0, +1, +2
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
    if meta_dir is None:
        return []
    mdir = Path(meta_dir)
    if not mdir.is_dir():
        return []

    target_out = (outcome or "").strip().lower()
    target_studies = {s.strip() for s in study_ids if s.strip()}
    ratings: list[str] = []

    for fname in ("rob2_results.json", "robins_i_results.json", "jbi_nos_results.json"):
        fpath = mdir / fname
        if not fpath.is_file():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8-sig"))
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
                ratings.append(rating)
    return ratings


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

    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("study_id") or "")
        if target_studies and sid not in target_studies:
            continue
        override = str(item.get("human_override") or "").strip().upper()
        st = override if override else str(item.get("status") or "").strip().upper()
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
) -> GRADEDomainJudgment:
    """Aggregate RoB + INSPECT-SR sensitivity impact into GRADE Risk of Bias (0 / -1 / -2)."""
    high_terms = {"high", "critical", "serious", "high risk of bias (low quality)", "poor"}
    mod_terms = {"some concerns", "moderate", "moderate risk of bias (moderate quality)", "fair"}
    low_terms = {
        "low",
        "low risk of bias",
        "low risk of bias (except for concerns about uncontrolled confounding)",
        "low risk of bias except for concerns about uncontrolled confounding",
    }

    total = len(rob_ratings)
    high_cnt = 0
    mod_cnt = 0
    crit_cnt = 0
    for r in rob_ratings:
        rl = r.strip().lower()
        if rl in low_terms or rl.startswith("low risk of bias"):
            continue
        if rl in high_terms:
            high_cnt += 1
            if rl == "critical":
                crit_cnt += 1
        elif rl in mod_terms:
            mod_cnt += 1

    q_cnt = sum(1 for s in inspect_statuses if s.strip().upper() == "QUARANTINE")
    c_cnt = sum(1 for s in inspect_statuses if s.strip().upper() == "CONCERN")

    adj = 0
    reasons: list[str] = []

    if total > 0:
        high_prop = high_cnt / total
        concern_prop = (high_cnt + mod_cnt) / total
        if high_prop >= 0.5:
            adj = -2
            reasons.append(f"{high_cnt}/{total} included studies rated High/Serious/Critical risk of bias.")
        elif high_cnt >= 1 or concern_prop >= 0.5:
            adj = -1
            reasons.append(f"{high_cnt} High and {mod_cnt} Moderate/Some-concerns studies among {total}.")

    if critical_excluded_studies or crit_cnt > 0:
        crit_ids_str = ", ".join(critical_excluded_studies)
        suffix = f" ({crit_ids_str})" if crit_ids_str else ""
        reasons.append(
            f"ROBINS-I V2 rated Critical risk of bias{suffix}; flagged for exclusion from primary synthesis / sensitivity analyses."
        )

    if sensitivity_excludes_change_conclusion:
        adj = min(adj - 1, -2) if adj == -1 else (adj - 1 if adj == 0 else adj)
        reasons.append("INSPECT-SR sensitivity exclusion of trustworthy-flagged studies alters the conclusion.")
    elif q_cnt > 0:
        if adj == 0:
            adj = -1
        elif q_cnt >= max(1, (len(inspect_statuses) + 1) // 2):
            adj = max(-2, adj - 1)
        reasons.append(f"INSPECT-SR flagged {q_cnt} QUARANTINE study(ies).")
    elif c_cnt > 0 and c_cnt >= max(2, len(inspect_statuses) // 2) and adj == 0:
        adj = -1
        reasons.append(f"INSPECT-SR flagged {c_cnt} CONCERN study(ies) without sensitivity confirmation.")

    adj = max(-2, min(0, adj))
    rating_lbl = "Not serious" if adj == 0 else ("Serious" if adj == -1 else "Very serious")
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
) -> GRADEDomainJudgment:
    if num_studies <= 1:
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=0,
            rating="Not serious",
            reason="Single-study evidence base (inconsistency not applicable).",
        )
    i2 = float(i2_percent) if i2_percent is not None else 0.0
    if i2 >= 75.0 and inconsistent_directions:
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=-2,
            rating="Very serious",
            reason=f"Considerable heterogeneity (I^2={i2:.1f}%) with conflicting effect directions.",
        )
    if i2 >= 75.0 or (i2 >= 50.0 and inconsistent_directions):
        return GRADEDomainJudgment(
            domain="inconsistency",
            adjustment=-1,
            rating="Serious",
            reason=f"Substantial unexplained heterogeneity (I^2={i2:.1f}%).",
        )
    return GRADEDomainJudgment(
        domain="inconsistency",
        adjustment=0,
        rating="Not serious",
        reason=f"Low-to-moderate heterogeneity (I^2={i2:.1f}%).",
    )


def score_grade_indirectness(
    concerns_level: int,
    notes: str = "",
) -> GRADEDomainJudgment:
    lvl = max(0, min(2, int(concerns_level)))
    rating_lbl = "Not serious" if lvl == 0 else ("Serious" if lvl == 1 else "Very serious")
    return GRADEDomainJudgment(
        domain="indirectness",
        adjustment=-lvl,
        rating=rating_lbl,
        reason=notes or ("Direct PICO applicability." if lvl == 0 else "PICO indirectness concern noted."),
    )


def score_grade_imprecision(outcome: GRADEOutcomeInput) -> GRADEDomainJudgment:
    adj = 0
    reasons: list[str] = []
    null_val = _infer_null_value(outcome.effect_measure, outcome.null_value)

    crosses_null = False
    if outcome.ci_lower is not None and outcome.ci_upper is not None:
        lo, hi = min(outcome.ci_lower, outcome.ci_upper), max(outcome.ci_lower, outcome.ci_upper)
        if lo <= null_val <= hi:
            crosses_null = True
            adj -= 1
            reasons.append(f"95% CI [{lo}, {hi}] crosses the null line ({null_val}).")

        # Very wide CI ratio for ratio measures (upper / lower > 4.0 or spanning appreciable benefit & harm)
        if null_val == 1.0 and lo > 0 and (hi / lo) >= 4.0:
            adj -= 1
            reasons.append(f"Very wide ratio confidence interval (upper/lower = {hi / lo:.2f}).")
        elif outcome.minimal_important_difference is not None and (hi - lo) >= 2.0 * abs(outcome.minimal_important_difference):
            adj -= 1
            reasons.append("Confidence interval spans beyond both clinically important benefit and harm thresholds.")

    if outcome.optimal_information_size and outcome.total_participants > 0:
        if outcome.total_participants < outcome.optimal_information_size:
            # Avoid double-penalizing beyond -2 total; escalate if OIS < 50% and not already -2
            if not crosses_null or outcome.total_participants < 0.5 * outcome.optimal_information_size:
                adj -= 1
            reasons.append(
                f"Total sample size ({outcome.total_participants}) falls short of OIS ({outcome.optimal_information_size})."
            )
    elif outcome.total_participants > 0 and outcome.total_participants < 100 and adj == 0:
        adj -= 1
        reasons.append(f"Small total sample size (n={outcome.total_participants}).")

    adj = max(-2, min(0, adj))
    rating_lbl = "Not serious" if adj == 0 else ("Serious" if adj == -1 else "Very serious")
    return GRADEDomainJudgment(
        domain="imprecision",
        adjustment=adj,
        rating=rating_lbl,
        reason=" ".join(reasons) or "Confidence intervals exclude null and sample size is adequate.",
    )


def score_grade_publication_bias(outcome: GRADEOutcomeInput) -> GRADEDomainJudgment:
    if outcome.funnel_asymmetry_suspected or (
        outcome.egger_p_value is not None and outcome.egger_p_value < 0.10
    ):
        reason = "Suspected funnel-plot asymmetry"
        if outcome.egger_p_value is not None:
            reason += f" (Egger's test p={outcome.egger_p_value:.3f})"
        return GRADEDomainJudgment(
            domain="publication_bias",
            adjustment=-1,
            rating="Suspected",
            reason=reason + ".",
        )
    return GRADEDomainJudgment(
        domain="publication_bias",
        adjustment=0,
        rating="Undetected",
        reason="No strong evidence of small-study publication bias.",
    )


def score_grade_observational_upgrades(
    outcome: GRADEOutcomeInput,
    *,
    has_any_downgrade: bool,
) -> dict[str, GRADEDomainJudgment]:
    """Evaluate 3 GRADE observational upgrade domains (+1/+2) strictly when eligible."""
    upgrades: dict[str, GRADEDomainJudgment] = {
        "large_magnitude": GRADEDomainJudgment(domain="large_magnitude", adjustment=0, rating="None"),
        "dose_response": GRADEDomainJudgment(domain="dose_response", adjustment=0, rating="None"),
        "plausible_confounding": GRADEDomainJudgment(domain="plausible_confounding", adjustment=0, rating="None"),
    }
    if outcome.study_design != "observational" or has_any_downgrade:
        return upgrades

    measure = (outcome.effect_measure or "").strip().upper()
    est = outcome.effect_estimate
    if measure in {"RR", "OR", "HR", "IRR"} and est is not None and est > 0:
        # Check CI excludes null so spurious huge noise isn't upgraded
        ci_clear = True
        if outcome.ci_lower is not None and outcome.ci_upper is not None:
            ci_clear = not (min(outcome.ci_lower, outcome.ci_upper) <= 1.0 <= max(outcome.ci_lower, outcome.ci_upper))
        if ci_clear and (est >= 5.0 or est <= 0.2):
            upgrades["large_magnitude"] = GRADEDomainJudgment(
                domain="large_magnitude",
                adjustment=2,
                rating="Very large (+2)",
                reason=f"Very large magnitude of effect ({measure}={est:.2f}) without serious bias downgrades.",
            )
        elif ci_clear and (est >= 2.0 or est <= 0.5):
            upgrades["large_magnitude"] = GRADEDomainJudgment(
                domain="large_magnitude",
                adjustment=1,
                rating="Large (+1)",
                reason=f"Large magnitude of effect ({measure}={est:.2f}).",
            )

    if outcome.dose_response_gradient:
        upgrades["dose_response"] = GRADEDomainJudgment(
            domain="dose_response",
            adjustment=1,
            rating="Present (+1)",
            reason="Consistent dose-response gradient demonstrated.",
        )

    if outcome.plausible_confounding_reduces_effect:
        upgrades["plausible_confounding"] = GRADEDomainJudgment(
            domain="plausible_confounding",
            adjustment=1,
            rating="Present (+1)",
            reason="All plausible residual confounders would reduce the observed effect.",
        )

    return upgrades


def compute_grade_profile(
    outcome_input: GRADEOutcomeInput,
    *,
    meta_dir: Optional[Path | str] = None,
) -> GRADEOutcomeProfile:
    """Deterministically compute full GRADE domain judgements and certainty level for one outcome."""
    start_score = 4 if outcome_input.study_design == "rct" else 2
    start_label = _LEVEL_TO_LABEL[start_score]

    if outcome_input.rob_ratings_override:
        rob_ratings = list(outcome_input.rob_ratings_override)
        robins_i_critical = [
            f"study_{i}" for i, r in enumerate(rob_ratings) if r.strip().lower() == "critical"
        ]
    else:
        rob_ratings = load_locked_rob_ratings(
            meta_dir, outcome_input.outcome, outcome_input.study_ids
        )
        robins_i_critical = load_robins_i_critical_studies(
            meta_dir, outcome_input.outcome, outcome_input.study_ids
        )

    if outcome_input.inspect_statuses_override:
        insp_statuses = list(outcome_input.inspect_statuses_override)
        quarantined = [
            f"study_{i}" for i, s in enumerate(insp_statuses) if s.strip().upper() == "QUARANTINE"
        ]
        concerned = [
            f"study_{i}" for i, s in enumerate(insp_statuses) if s.strip().upper() == "CONCERN"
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
        ),
        "inconsistency": score_grade_inconsistency(
            outcome_input.i2_percent,
            num_studies=outcome_input.num_studies,
            inconsistent_directions=outcome_input.inconsistent_directions,
        ),
        "indirectness": score_grade_indirectness(
            outcome_input.indirectness_concerns,
            outcome_input.indirectness_notes,
        ),
        "imprecision": score_grade_imprecision(outcome_input),
        "publication_bias": score_grade_publication_bias(outcome_input),
    }

    total_downgrade = sum(d.adjustment for d in downgrades.values())
    upgrades = score_grade_observational_upgrades(
        outcome_input,
        has_any_downgrade=(total_downgrade < 0),
    )
    total_upgrade = sum(u.adjustment for u in upgrades.values())

    final_score = max(1, min(4, start_score + total_downgrade + total_upgrade))
    certainty = _LEVEL_TO_LABEL[final_score]

    if outcome_input.effect_estimate is not None:
        ci_str = (
            f" (95% CI {outcome_input.ci_lower} to {outcome_input.ci_upper})"
            if outcome_input.ci_lower is not None and outcome_input.ci_upper is not None
            else ""
        )
        eff_summary = f"{outcome_input.effect_measure} = {outcome_input.effect_estimate}{ci_str}"
    else:
        eff_summary = "Narrative / unpooled outcome"

    return GRADEOutcomeProfile(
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
    )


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
                f"Final GRADE Certainty: {profile.certainty} (start={profile.starting_certainty})\n"
                f"INSPECT-SR quarantined={profile.inspect_sr_quarantined_studies}, concerns={profile.inspect_sr_concern_studies}\n"
                f"Active Adjustments:\n" + ("\n".join(active_reasons) or "None (no downgrades or upgrades).")
                + "\n\nWrite 1-2 concise GRADE Summary of Findings footnote sentences."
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
        return [self.evaluate_outcome(o, draft_footnote=draft_footnotes) for o in outcomes]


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
        "schema_version": "1.0",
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
