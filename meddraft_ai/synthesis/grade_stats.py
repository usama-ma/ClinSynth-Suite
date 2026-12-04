"""Cochrane Ch. 14/15 & GRADE Book 2026 statistical conversion, OIS, and decision-threshold engine.

Implements exact formulas from:
- Cochrane Handbook v6.5 Ch. 14.1.5 (Dichotomous RR/OR -> CIR/ARD, zero-event handling,
  up to 3 ACR strata, Tierney et al. 2007 HR time-to-event re-expressions) & Ch. 15.5 (SMD back-transform)
- GRADE Book 2026 / GRADE Guidance 42 (Empirical generic utility coefficients, Approach 1-3 thresholds,
  rare/frequent outcome calibration warnings, sensitivity threshold sets, non-contextualized label policy)
- GRADE Handbook 5.2.4 / OIS & RIS sample-size calculators
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from scipy import stats as scipy_stats


MANDATORY_ACR_FOOTNOTE = (
    "*The risk in the intervention group (and its 95% confidence interval) is based on the assumed "
    "risk in the comparison group and the relative effect of the intervention (and its 95% CI)."
)

_DEPRECATED_CONTEXT_RE = re.compile(
    r"\b(?:minimally|partially|fully)\s+contextualized\b",
    re.IGNORECASE,
)


class DecisionThresholdSet(BaseModel):
    """GRADE Book 2026 / Guidance 42 symmetrical decision thresholds anchored to a timeframe."""

    approach: Literal[
        "empirical_utility",
        "direct_elicitation",
        "combined",
        "default_fallback",
    ] = "empirical_utility"
    threshold_count: int = 6
    timeframe: str = "end of follow-up"
    unit: str = "risk_difference"  # risk_difference | per_1000 | continuous_units | mid_units
    utility_change: Optional[float] = None
    trivial_small: float
    small_moderate: float
    moderate_large: float
    trivial_small_per_1000: Optional[float] = None
    small_moderate_per_1000: Optional[float] = None
    moderate_large_per_1000: Optional[float] = None
    symmetrical: bool = True
    baseline_risk_reference: Optional[float] = None
    calibration_warnings: list[str] = Field(default_factory=list)
    rationale: str = ""
    alternative_sets: list["DecisionThresholdSet"] = Field(default_factory=list)


class AbsoluteEffectResult(BaseModel):
    """Cochrane Ch. 14.1.5 dichotomous / zero-event illustrative comparative risk output."""

    stratum_label: str = "Assumed comparator risk"
    acr_source: str = ""
    effect_measure: str = "RR"
    zero_event: bool = False
    acr: Optional[float] = None
    cir: Optional[float] = None
    cir_ci_lower: Optional[float] = None
    cir_ci_upper: Optional[float] = None
    ard: Optional[float] = None
    ard_ci_lower: Optional[float] = None
    ard_ci_upper: Optional[float] = None
    rr_equivalent: Optional[float] = None
    nnt: Optional[float] = None
    nnt_direction: str = ""
    per: int = 1000
    display_unit: Literal["per_1000", "percent"] = "per_1000"
    assumed_risk_display: str = ""
    corresponding_risk_display: str = ""
    difference_display: str = ""
    relative_effect_display: str = ""
    certainty_display: str = ""
    mandatory_footnote: str = MANDATORY_ACR_FOOTNOTE


class TimeToEventEffectResult(BaseModel):
    """Tierney et al. (2007) / Cochrane Ch. 14.1.5.2 HR absolute re-expressions."""

    hr: float
    ci_lower: float
    ci_upper: float
    timepoint_label: str = "at follow-up"
    per: int = 1000
    acr_efs: Optional[float] = None
    efs_intervention: Optional[float] = None
    efs_ci_lower: Optional[float] = None
    efs_ci_upper: Optional[float] = None
    efs_per_1000: Optional[float] = None
    acr_event: Optional[float] = None
    event_risk_intervention: Optional[float] = None
    event_risk_ci_lower: Optional[float] = None
    event_risk_ci_upper: Optional[float] = None
    event_risk_per_1000: Optional[float] = None
    median_control: Optional[float] = None
    median_intervention: Optional[float] = None
    median_ci_lower: Optional[float] = None
    median_ci_upper: Optional[float] = None
    mandatory_footnote: str = MANDATORY_ACR_FOOTNOTE


class ContinuousBacktransformResult(BaseModel):
    """Cochrane Ch. 15.5 SMD back-transformation & continuous interpretability output."""

    smd: float
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    sd_ref: Optional[float] = None
    md: Optional[float] = None
    md_ci_lower: Optional[float] = None
    md_ci_upper: Optional[float] = None
    mid: Optional[float] = None
    mid_units: Optional[float] = None
    mid_ci_lower: Optional[float] = None
    mid_ci_upper: Optional[float] = None
    scale_min: Optional[float] = None
    scale_max: Optional[float] = None
    lower_is_better: bool = True


def validate_no_deprecated_contextualization_labels(text: str) -> list[str]:
    """Flag deprecated 'minimally/partially/fully contextualized' labels per GRADE Book 2026."""
    return [m.group(0) for m in _DEPRECATED_CONTEXT_RE.finditer(text or "")]


def convert_or_to_rr(odds_ratio: float, acr: float) -> float:
    """Convert Odds Ratio (OR) to Risk Ratio (RR) using assumed control risk (ACR)."""
    if odds_ratio <= 0:
        raise ValueError("odds_ratio must be positive.")
    if not (0.0 < acr < 1.0):
        raise ValueError("acr must be strictly between 0 and 1.")
    denom = 1.0 - acr + (odds_ratio * acr)
    return float(odds_ratio / denom)


def _format_risk_value(prop: float, display_unit: Literal["per_1000", "percent"], per: int) -> str:
    if display_unit == "percent":
        return f"{prop * 100.0:.1f}%"
    return f"{round(prop * per):.0f} per {per}"


def _format_diff_value(diff_prop: float, display_unit: Literal["per_1000", "percent"], per: int) -> str:
    if display_unit == "percent":
        abs_pct = abs(diff_prop * 100.0)
        word = "fewer" if diff_prop < 0 else ("more" if diff_prop > 0 else "difference")
        if word == "difference":
            return "0.0%"
        return f"{abs_pct:.1f}% {word}"
    val = round(abs(diff_prop) * per)
    if diff_prop < 0:
        return f"{val:.0f} fewer per {per}"
    if diff_prop > 0:
        return f"{val:.0f} more per {per}"
    return f"0 per {per}"


def compute_dichotomous_absolute_effect(
    *,
    effect_measure: Literal["RR", "OR"] = "RR",
    estimate: Optional[float],
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    acr: float,
    per: int = 1000,
    display_unit: Literal["per_1000", "percent"] = "per_1000",
    zero_event: bool = False,
    stratum_label: str = "Assumed comparator risk",
    acr_source: str = "",
) -> AbsoluteEffectResult:
    """Compute Cochrane Ch. 14.1.5 CIR and ARD (plus 95% CIs, NNT, and zero-event strings)."""
    measure = str(effect_measure).strip().upper()
    if zero_event or estimate is None:
        return AbsoluteEffectResult(
            stratum_label=stratum_label,
            acr_source=acr_source,
            effect_measure=measure,
            zero_event=True,
            acr=acr,
            per=per,
            display_unit=display_unit,
            assumed_risk_display="See comment",
            corresponding_risk_display="See comment",
            difference_display="See comment",
            relative_effect_display="Not estimable",
            certainty_display="See comment",
        )

    if not (0.0 < acr < 1.0):
        raise ValueError("acr must be strictly between 0 and 1.")
    if measure not in {"RR", "OR"}:
        raise ValueError(f"Dichotomous conversion requires RR or OR, got {effect_measure!r}.")

    def _calc(rel: float) -> tuple[float, float]:
        if measure == "RR":
            cir_v = acr * rel
        else:
            cir_v = (rel * acr) / (1.0 - acr + (rel * acr))
        return cir_v, cir_v - acr

    cir_pt, ard_pt = _calc(float(estimate))
    rr_eq = (cir_pt / acr) if acr > 0 else None

    cir_lo: Optional[float] = None
    cir_hi: Optional[float] = None
    ard_lo: Optional[float] = None
    ard_hi: Optional[float] = None
    if ci_lower is not None and ci_upper is not None:
        c1, d1 = _calc(float(ci_lower))
        c2, d2 = _calc(float(ci_upper))
        cir_lo, cir_hi = min(c1, c2), max(c1, c2)
        ard_lo, ard_hi = min(d1, d2), max(d1, d2)

    nnt_val: Optional[float] = None
    nnt_dir = ""
    if abs(ard_pt) > 1e-12:
        nnt_val = round(1.0 / abs(ard_pt), 1)
        nnt_dir = "NNTB" if ard_pt < 0 else "NNTH"

    assumed_disp = _format_risk_value(acr, display_unit, per)
    if cir_lo is not None and cir_hi is not None:
        if display_unit == "percent":
            corr_disp = f"{cir_pt * 100.0:.1f}% ({cir_lo * 100.0:.1f}% to {cir_hi * 100.0:.1f}%)"
        else:
            corr_disp = f"{round(cir_pt * per):.0f} per {per} ({round(cir_lo * per):.0f} to {round(cir_hi * per):.0f})"
    else:
        corr_disp = _format_risk_value(cir_pt, display_unit, per)

    diff_main = _format_diff_value(ard_pt, display_unit, per)
    if ard_lo is not None and ard_hi is not None:
        if display_unit == "percent":
            diff_disp = f"{diff_main} ({ard_lo * 100.0:.1f}% to {ard_hi * 100.0:.1f}%)"
        else:
            diff_disp = f"{diff_main} ({round(ard_lo * per):.0f} to {round(ard_hi * per):.0f})"
    else:
        diff_disp = diff_main

    rel_disp = (
        f"{measure} {float(estimate):.2f} ({float(ci_lower):.2f} to {float(ci_upper):.2f})"
        if ci_lower is not None and ci_upper is not None
        else f"{measure} {float(estimate):.2f}"
    )

    return AbsoluteEffectResult(
        stratum_label=stratum_label,
        acr_source=acr_source,
        effect_measure=measure,
        zero_event=False,
        acr=acr,
        cir=cir_pt,
        cir_ci_lower=cir_lo,
        cir_ci_upper=cir_hi,
        ard=ard_pt,
        ard_ci_lower=ard_lo,
        ard_ci_upper=ard_hi,
        rr_equivalent=rr_eq,
        nnt=nnt_val,
        nnt_direction=nnt_dir,
        per=per,
        display_unit=display_unit,
        assumed_risk_display=assumed_disp,
        corresponding_risk_display=corr_disp,
        difference_display=diff_disp,
        relative_effect_display=rel_disp,
    )


def compute_stratified_dichotomous_effects(
    *,
    effect_measure: Literal["RR", "OR"] = "RR",
    estimate: Optional[float],
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    strata: Sequence[dict[str, Any]],
    per: int = 1000,
    display_unit: Literal["per_1000", "percent"] = "per_1000",
    zero_event: bool = False,
) -> list[AbsoluteEffectResult]:
    """Compute up to 3 stratified comparator-risk absolute-effect rows per Cochrane Ch. 14.1.5."""
    if len(strata) > 3:
        raise ValueError("Cochrane Summary of Findings tables allow at most 3 assumed baseline risk strata per outcome.")
    return [
        compute_dichotomous_absolute_effect(
            effect_measure=effect_measure,
            estimate=estimate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            acr=float(s["acr"]),
            per=per,
            display_unit=s.get("display_unit", display_unit),
            zero_event=zero_event,
            stratum_label=str(s.get("label") or f"Stratum {idx + 1}"),
            acr_source=str(s.get("acr_source") or ""),
        )
        for idx, s in enumerate(strata)
    ]


def compute_time_to_event_absolute_effect(
    *,
    hr: float,
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    acr_efs: Optional[float] = None,
    acr_event: Optional[float] = None,
    median_control: Optional[float] = None,
    timepoint_label: str = "at 2 years",
    per: int = 1000,
) -> TimeToEventEffectResult:
    """Tierney et al. (2007) / Cochrane Ch. 14.1.5.2 HR absolute risk & median survival formulas."""
    if hr <= 0:
        raise ValueError("Hazard ratio (hr) must be positive.")
    lo_hr = float(ci_lower if ci_lower is not None else hr)
    hi_hr = float(ci_upper if ci_upper is not None else hr)

    efs_int = efs_lo = efs_hi = efs_per_1000 = None
    if acr_efs is not None:
        if not (0.0 < acr_efs < 1.0):
            raise ValueError("acr_efs must be between 0 and 1.")
        efs_int = float(acr_efs ** hr)
        c1 = float(acr_efs ** lo_hr)
        c2 = float(acr_efs ** hi_hr)
        efs_lo, efs_hi = min(c1, c2), max(c1, c2)
        efs_per_1000 = round(efs_int * per, 1)

    ev_int = ev_lo = ev_hi = ev_per_1000 = None
    if acr_event is not None:
        if not (0.0 < acr_event < 1.0):
            raise ValueError("acr_event must be between 0 and 1.")
        ev_int = float(1.0 - ((1.0 - acr_event) ** hr))
        e1 = float(1.0 - ((1.0 - acr_event) ** lo_hr))
        e2 = float(1.0 - ((1.0 - acr_event) ** hi_hr))
        ev_lo, ev_hi = min(e1, e2), max(e1, e2)
        ev_per_1000 = round(ev_int * per, 1)

    med_int = med_lo = med_hi = None
    if median_control is not None:
        if median_control <= 0:
            raise ValueError("median_control must be positive.")
        med_int = float(median_control / hr)
        m1 = float(median_control / lo_hr)
        m2 = float(median_control / hi_hr)
        med_lo, med_hi = min(m1, m2), max(m1, m2)

    return TimeToEventEffectResult(
        hr=float(hr),
        ci_lower=lo_hr,
        ci_upper=hi_hr,
        timepoint_label=timepoint_label,
        per=per,
        acr_efs=acr_efs,
        efs_intervention=efs_int,
        efs_ci_lower=efs_lo,
        efs_ci_upper=efs_hi,
        efs_per_1000=efs_per_1000,
        acr_event=acr_event,
        event_risk_intervention=ev_int,
        event_risk_ci_lower=ev_lo,
        event_risk_ci_upper=ev_hi,
        event_risk_per_1000=ev_per_1000,
        median_control=median_control,
        median_intervention=med_int,
        median_ci_lower=med_lo,
        median_ci_upper=med_hi,
    )


def compute_continuous_smd_backtransform(
    *,
    smd: float,
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    sd_ref: Optional[float] = None,
    mid: Optional[float] = None,
    scale_min: Optional[float] = None,
    scale_max: Optional[float] = None,
    lower_is_better: bool = True,
) -> ContinuousBacktransformResult:
    """Back-transform SMD into familiar mean-difference units (MD = SMD * SD_ref) and MID units."""
    md = float(smd * sd_ref) if sd_ref is not None else None
    md_lo = float(ci_lower * sd_ref) if (sd_ref is not None and ci_lower is not None) else None
    md_hi = float(ci_upper * sd_ref) if (sd_ref is not None and ci_upper is not None) else None

    mid_units = mid_lo = mid_hi = None
    if mid is not None and mid > 0:
        if md is not None:
            mid_units = float(md / mid)
            mid_lo = float(md_lo / mid) if md_lo is not None else None
            mid_hi = float(md_hi / mid) if md_hi is not None else None
        else:
            mid_units = float(smd / mid)
            mid_lo = float(ci_lower / mid) if ci_lower is not None else None
            mid_hi = float(ci_upper / mid) if ci_upper is not None else None

    return ContinuousBacktransformResult(
        smd=float(smd),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        sd_ref=sd_ref,
        md=md,
        md_ci_lower=md_lo,
        md_ci_upper=md_hi,
        mid=mid,
        mid_units=mid_units,
        mid_ci_lower=mid_lo,
        mid_ci_upper=mid_hi,
        scale_min=scale_min,
        scale_max=scale_max,
        lower_is_better=lower_is_better,
    )


def compute_decision_thresholds_from_utility(
    utility_change: float,
    *,
    timeframe: str = "end of follow-up",
    baseline_risk: Optional[float] = None,
    approach: Literal["empirical_utility", "direct_elicitation", "combined"] = "empirical_utility",
    direct_thresholds: Optional[tuple[float, float, float]] = None,
    alternative_sets: Sequence[DecisionThresholdSet] = (),
    rationale: str = "",
) -> DecisionThresholdSet:
    """Compute symmetrical GRADE Book 2026 / Guidance 42 decision thresholds from outcome utility change.

    Generic empirical equations (utility_change ``u`` in [0, 1]):
    - Trivial / small threshold: 0.073 - (0.061 * u)
    - Small / moderate threshold: 0.180 - (0.146 * u)
    - Moderate / large threshold: 0.338 - (0.271 * u)
    """
    u = float(utility_change)
    if not (0.0 <= u <= 1.0):
        raise ValueError("utility_change u must lie in [0.0, 1.0].")
    if not timeframe or not timeframe.strip():
        raise ValueError("Decision thresholds require an explicit timeframe (GRADE Book 2026 Ch. Decision Thresholds).")

    if approach == "direct_elicitation":
        if direct_thresholds is None or len(direct_thresholds) != 3:
            raise ValueError("direct_elicitation requires a 3-tuple (trivial_small, small_moderate, moderate_large).")
        t_ts, t_sm, t_ml = sorted(float(x) for x in direct_thresholds)
    else:
        t_ts = round(0.073 - (0.061 * u), 6)
        t_sm = round(0.180 - (0.146 * u), 6)
        t_ml = round(0.338 - (0.271 * u), 6)
        if approach == "combined" and direct_thresholds is not None and len(direct_thresholds) == 3:
            d1, d2, d3 = sorted(float(x) for x in direct_thresholds)
            t_ts = round(0.5 * (t_ts + d1), 6)
            t_sm = round(0.5 * (t_sm + d2), 6)
            t_ml = round(0.5 * (t_ml + d3), 6)

    warnings: list[str] = []
    if baseline_risk is not None:
        br = float(baseline_risk)
        if br < t_ts or br < 0.02:
            warnings.append(
                f"Rare-outcome calibration warning (ACR={br:.4f} vs trivial/small={t_ts:.4f}): "
                "empirical generic coefficients may produce disproportionately large thresholds relative to baseline risk "
                "and misclassify important effects as trivial; calibrate via Approach 2/3 with decision makers."
            )
        elif br > 0.50:
            warnings.append(
                f"Very-frequent-outcome calibration warning (ACR={br:.4f}): empirical generic coefficients may "
                "yield thresholds that are too small relative to event frequency; calibrate via Approach 2/3."
            )

    if rationale and validate_no_deprecated_contextualization_labels(rationale):
        raise ValueError(
            "Deprecated terminology ('minimally/partially/fully contextualized') detected; "
            "specify exact threshold count (e.g., 6 thresholds), magnitudes, and timeframe instead."
        )

    return DecisionThresholdSet(
        approach=approach,
        threshold_count=6,
        timeframe=timeframe.strip(),
        unit="risk_difference",
        utility_change=u,
        trivial_small=t_ts,
        small_moderate=t_sm,
        moderate_large=t_ml,
        trivial_small_per_1000=round(t_ts * 1000.0, 2),
        small_moderate_per_1000=round(t_sm * 1000.0, 2),
        moderate_large_per_1000=round(t_ml * 1000.0, 2),
        symmetrical=True,
        baseline_risk_reference=baseline_risk,
        calibration_warnings=warnings,
        rationale=rationale or f"6 symmetrical benefit/harm thresholds derived via {approach} (u={u:.2f}) over {timeframe.strip()}.",
        alternative_sets=list(alternative_sets),
    )


def classify_magnitude_against_thresholds(
    absolute_effect: float,
    thresholds: DecisionThresholdSet,
) -> Literal["trivial", "small", "moderate", "large"]:
    """Classify magnitude of an absolute effect symmetrically against benefit/harm thresholds."""
    mag = abs(float(absolute_effect))
    if mag >= thresholds.moderate_large:
        return "large"
    if mag >= thresholds.small_moderate:
        return "moderate"
    if mag >= thresholds.trivial_small:
        return "small"
    return "trivial"


def count_thresholds_crossed_by_ci(
    ci_lower: float,
    ci_upper: float,
    thresholds: DecisionThresholdSet,
) -> tuple[int, bool]:
    """Return ``(number_of_thresholds_crossed_by_CI, spans_appreciable_benefit_and_harm)``."""
    lo, hi = min(float(ci_lower), float(ci_upper)), max(float(ci_lower), float(ci_upper))
    pts = [
        -thresholds.moderate_large,
        -thresholds.small_moderate,
        -thresholds.trivial_small,
        thresholds.trivial_small,
        thresholds.small_moderate,
        thresholds.moderate_large,
    ]
    crossed = sum(1 for pt in pts if lo < pt < hi)
    spans_both = (lo <= -thresholds.trivial_small) and (hi >= thresholds.trivial_small)
    return crossed, spans_both


def compute_ois_dichotomous(
    p_control: float,
    *,
    rrr: float = 0.25,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> dict[str, Any]:
    """Calculate dichotomous Optimal Information Size (OIS) for alpha=0.05, power=1-beta."""
    if not (0.0 < p_control < 1.0):
        raise ValueError("p_control must lie strictly in (0, 1).")
    p_int = max(1e-6, min(1.0 - 1e-6, p_control * (1.0 - float(rrr))))
    if abs(p_control - p_int) < 1e-12:
        raise ValueError("rrr must be non-zero for OIS calculation.")
    z_a = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(scipy_stats.norm.ppf(1.0 - beta))
    p_bar = 0.5 * (p_control + p_int)
    num = (
        z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_b * math.sqrt(p_control * (1.0 - p_control) + p_int * (1.0 - p_int))
    ) ** 2
    n_arm = int(math.ceil(num / ((p_control - p_int) ** 2)))
    return {
        "type": "dichotomous",
        "p_control": p_control,
        "p_intervention": round(p_int, 6),
        "rrr": rrr,
        "alpha": alpha,
        "beta": beta,
        "n_per_arm": n_arm,
        "ois_total_participants": 2 * n_arm,
    }


def compute_ois_continuous(
    sd: float,
    delta: float,
    *,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> dict[str, Any]:
    """Calculate continuous Optimal Information Size (OIS) + 400-participant rule-of-thumb flag."""
    if sd <= 0 or delta == 0:
        raise ValueError("sd must be positive and delta must be non-zero.")
    z_a = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(scipy_stats.norm.ppf(1.0 - beta))
    n_arm = int(math.ceil(2.0 * ((z_a + z_b) * float(sd) / abs(float(delta))) ** 2))
    total_n = 2 * n_arm
    return {
        "type": "continuous",
        "sd": sd,
        "delta": delta,
        "alpha": alpha,
        "beta": beta,
        "n_per_arm": n_arm,
        "ois_total_participants": total_n,
        "rule_of_thumb_400": max(400, total_n),
    }


DecisionThresholdSet.model_rebuild()
