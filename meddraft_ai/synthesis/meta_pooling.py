"""Deterministic Fixed- and Random-Effects Meta-Analysis Pooling Engine (Stage 2.5).

Computes exact study-level and pooled estimates across dichotomous (2x2 OR, RR, RD),
continuous (MD, Hedges' g SMD), and pre-computed generic inverse-variance (HR, aOR, etc.)
inputs using DerSimonian-Laird (DL), Paule-Mandel (PM), or REML heterogeneity
estimators, Mantel-Haenszel fixed effects, Hartung-Knapp-Sidik-Jonkman (HKSJ) CIs,
95% prediction intervals, leave-one-out sensitivity, subgroup Q_between, and Egger/Peters
small-study tests—emitting JSON compatible with ``GRADEOutcomeInput`` without needing R.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import optimize as scipy_optimize
from scipy import stats as scipy_stats

_RATIO_MEASURES = {"OR", "RR", "HR"}


class StudyEffectInput(BaseModel):
    """Single study contribution for meta-analysis pooling."""

    study_id: str = Field(min_length=1)
    subgroup: Optional[str] = None
    # 2x2 counts
    events_treatment: Optional[int] = None
    n_treatment: Optional[int] = None
    events_control: Optional[int] = None
    n_control: Optional[int] = None
    # Continuous summaries
    mean_treatment: Optional[float] = None
    sd_treatment: Optional[float] = None
    mean_control: Optional[float] = None
    sd_control: Optional[float] = None
    # Pre-computed generic effect
    effect: Optional[float] = None
    se: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    is_log_scale: bool = False
    total_n: Optional[int] = None


class MetaOutcomeSpec(BaseModel):
    """Specification for pooling one clinical outcome across included studies."""

    outcome: str = Field(min_length=1)
    effect_measure: Literal["OR", "RR", "HR", "RD", "MD", "SMD"] = "OR"
    model: Literal["fixed", "random"] = "random"
    method: Literal["iv", "mh"] = "iv"
    tau2_estimator: Literal["dl", "pm", "reml"] = "reml"
    hakn: bool = True
    continuity_correction: float = 0.5
    study_design: Literal["rct", "nrsi", "observational"] = "rct"
    minimal_important_difference: Optional[float] = None
    studies: list[StudyEffectInput] = Field(min_length=1)


class StudyPooledRow(BaseModel):
    study_id: str
    subgroup: Optional[str] = None
    yi: float
    vi: float
    sei: float
    effect: float
    ci_lower: float
    ci_upper: float
    weight_pct: float
    total_n: int = 0


class SubgroupPooledResult(BaseModel):
    subgroup: str
    num_studies: int
    total_participants: int
    effect_estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    q_stat: float
    i2_percent: float
    tau2: float


class PooledMetaResult(BaseModel):
    outcome: str
    effect_measure: str
    model: str
    method: str
    tau2_estimator: str
    hakn_applied: bool
    study_design: str = "rct"
    minimal_important_difference: Optional[float] = None
    num_studies: int
    excluded_double_zero_studies: list[str] = Field(default_factory=list)
    total_participants: int
    effect_estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    pi_lower: Optional[float] = None
    pi_upper: Optional[float] = None
    q_stat: float = 0.0
    q_df: int = 0
    q_pvalue: Optional[float] = None
    i2_percent: float = 0.0
    h2: float = 1.0
    tau2: float = 0.0
    egger_intercept: Optional[float] = None
    egger_p_value: Optional[float] = None
    peters_p_value: Optional[float] = None
    q_between: Optional[float] = None
    q_between_df: Optional[int] = None
    q_between_pvalue: Optional[float] = None
    subgroups: list[SubgroupPooledResult] = Field(default_factory=list)
    leave_one_out: list[dict[str, Any]] = Field(default_factory=list)
    studies: list[StudyPooledRow] = Field(default_factory=list)
    study_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def to_grade_outcome_input(self) -> dict[str, Any]:
        """Serialize directly into a ``GRADEOutcomeInput``-compatible dictionary."""
        null_val = 1.0 if self.effect_measure in _RATIO_MEASURES else 0.0
        above = any(
            s.ci_lower > null_val if self.effect_measure in _RATIO_MEASURES else s.ci_lower > 0.0
            for s in self.studies
        )
        below = any(
            s.ci_upper < null_val if self.effect_measure in _RATIO_MEASURES else s.ci_upper < 0.0
            for s in self.studies
        )
        inconsistent_dirs = bool(above and below)
        funnel_susp = bool(self.egger_p_value is not None and self.egger_p_value < 0.10 and self.num_studies >= 10)
        return {
            "outcome": self.outcome,
            "study_design": "observational" if self.study_design == "observational" else self.study_design,
            "num_studies": self.num_studies,
            "total_participants": self.total_participants,
            "study_ids": list(self.study_ids),
            "effect_measure": self.effect_measure,
            "effect_estimate": round(self.effect_estimate, 6),
            "ci_lower": round(self.ci_lower, 6),
            "ci_upper": round(self.ci_upper, 6),
            "null_value": null_val,
            "minimal_important_difference": self.minimal_important_difference,
            "i2_percent": round(self.i2_percent, 2),
            "inconsistent_directions": inconsistent_dirs,
            "egger_p_value": round(self.egger_p_value, 6) if self.egger_p_value is not None else None,
            "funnel_asymmetry_suspected": funnel_susp,
        }


def _study_to_working_scale(
    s: StudyEffectInput,
    measure: str,
    continuity_correction: float,
) -> Optional[dict[str, Any]]:
    has_2x2 = (
        s.events_treatment is not None
        and s.n_treatment is not None
        and s.events_control is not None
        and s.n_control is not None
    )
    has_cont = (
        s.mean_treatment is not None
        and s.sd_treatment is not None
        and s.n_treatment is not None
        and s.mean_control is not None
        and s.sd_control is not None
        and s.n_control is not None
    )

    if has_2x2 and measure in {"OR", "RR", "RD"}:
        et = float(s.events_treatment)
        nt = float(s.n_treatment)
        ec = float(s.events_control)
        nc = float(s.n_control)
        if nt <= 0 or nc <= 0:
            raise ValueError(f"Study {s.study_id!r} must have positive group sizes (n1={nt}, n0={nc}).")
        n_tot = int(nt + nc)

        if measure in {"OR", "RR"}:
            if et == 0 and ec == 0:
                return None  # double-zero excluded
            if et == nt and ec == nc and measure == "OR":
                return None
            need_cc = (et == 0 or ec == 0) or (measure == "OR" and (et == nt or ec == nc))
            cc = float(continuity_correction) if need_cc else 0.0
            a = et + cc
            n1 = nt + 2.0 * cc
            c = ec + cc
            n0 = nc + 2.0 * cc
            b = n1 - a
            d = n0 - c
            if measure == "OR":
                yi = math.log((a * d) / (b * c))
                vi = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d
            else:
                yi = math.log((a / n1) / (c / n0))
                vi = (1.0 / a - 1.0 / n1) + (1.0 / c - 1.0 / n0)
            return {
                "study_id": s.study_id,
                "subgroup": s.subgroup,
                "yi": yi,
                "vi": max(vi, 1e-12),
                "total_n": n_tot,
                "counts_2x2": (et, nt, ec, nc),
            }

        # RD
        p1 = et / nt
        p0 = ec / nc
        yi = p1 - p0
        vi = max((p1 * (1.0 - p1) / nt) + (p0 * (1.0 - p0) / nc), 1e-10)
        return {
            "study_id": s.study_id,
            "subgroup": s.subgroup,
            "yi": yi,
            "vi": vi,
            "total_n": n_tot,
            "counts_2x2": (et, nt, ec, nc),
        }

    if has_cont and measure in {"MD", "SMD"}:
        n1 = float(s.n_treatment)
        n0 = float(s.n_control)
        m1, sd1 = float(s.mean_treatment), float(s.sd_treatment)
        m0, sd0 = float(s.mean_control), float(s.sd_control)
        if n1 <= 1 or n0 <= 1:
            raise ValueError(f"Study {s.study_id!r} needs n1>1 and n0>1 for continuous pooling.")
        if measure == "MD":
            yi = m1 - m0
            vi = (sd1 ** 2) / n1 + (sd0 ** 2) / n0
        else:
            df_w = n1 + n0 - 2.0
            sp = math.sqrt(((n1 - 1.0) * (sd1 ** 2) + (n0 - 1.0) * (sd0 ** 2)) / df_w)
            if sp <= 0:
                raise ValueError(f"Study {s.study_id!r} has zero pooled SD for SMD.")
            j_corr = 1.0 - 3.0 / (4.0 * df_w - 1.0)
            yi = ((m1 - m0) / sp) * j_corr
            vi = (n1 + n0) / (n1 * n0) + (yi ** 2) / (2.0 * (n1 + n0))
        return {
            "study_id": s.study_id,
            "subgroup": s.subgroup,
            "yi": yi,
            "vi": max(vi, 1e-12),
            "total_n": int(n1 + n0),
            "counts_2x2": None,
        }

    if s.effect is not None:
        is_ratio = measure in _RATIO_MEASURES
        eff = float(s.effect)
        if is_ratio and not s.is_log_scale:
            if eff <= 0:
                raise ValueError(f"Ratio effect for study {s.study_id!r} must be > 0, got {eff}.")
            yi = math.log(eff)
        else:
            yi = eff

        if s.se is not None:
            sei = float(s.se)
        elif s.ci_lower is not None and s.ci_upper is not None:
            lo, hi = float(s.ci_lower), float(s.ci_upper)
            if is_ratio and not s.is_log_scale:
                lo, hi = math.log(lo), math.log(hi)
            sei = (hi - lo) / (2.0 * 1.959963984540054)
        else:
            raise ValueError(f"Study {s.study_id!r} requires 'se' or ('ci_lower', 'ci_upper').")
        if sei <= 0:
            raise ValueError(f"Study {s.study_id!r} SE must be positive, got {sei}.")
        n_tot = int(s.total_n or ((s.n_treatment or 0) + (s.n_control or 0)))
        return {
            "study_id": s.study_id,
            "subgroup": s.subgroup,
            "yi": yi,
            "vi": max(sei ** 2, 1e-12),
            "total_n": n_tot,
            "counts_2x2": None,
        }

    raise ValueError(
        f"Study {s.study_id!r} lacks compatible 2x2 counts, continuous summaries, or pre-computed effect/SE for {measure}."
    )


def _estimate_tau2(y: np.ndarray, v: np.ndarray, estimator: str) -> float:
    k = len(y)
    if k <= 1:
        return 0.0
    w_fe = 1.0 / v
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df = float(k - 1)
    if q_stat <= df:
        return 0.0

    est = estimator.lower()
    if est == "dl":
        c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        return max(0.0, (q_stat - df) / c_denom) if c_denom > 0 else 0.0

    if est == "pm":
        def _pm_eq(t2: float) -> float:
            wt = 1.0 / (v + t2)
            mu = float(np.sum(wt * y) / np.sum(wt))
            return float(np.sum(wt * ((y - mu) ** 2)) - df)

        if _pm_eq(0.0) <= 0.0:
            return 0.0
        hi = max(1.0, float(np.var(y) * 4.0 + np.mean(v)))
        for _ in range(40):
            if _pm_eq(hi) < 0.0:
                break
            hi *= 2.0
        else:
            return hi
        return float(scipy_optimize.brentq(_pm_eq, 0.0, hi))

    if est == "reml":
        def _reml_nll(t2: float) -> float:
            wt = 1.0 / (v + t2)
            sum_w = float(np.sum(wt))
            mu = float(np.sum(wt * y) / sum_w)
            quad = float(np.sum(wt * ((y - mu) ** 2)))
            return 0.5 * (float(np.sum(np.log(v + t2))) + math.log(sum_w) + quad)

        upper = max(10.0, 25.0 * (float(np.var(y)) + float(np.max(v))))
        res = scipy_optimize.minimize_scalar(_reml_nll, bounds=(0.0, upper), method="bounded")
        return max(0.0, float(res.x))

    raise ValueError(f"Unsupported tau2_estimator: {estimator!r}")


def _mh_fixed_pool(counts_list: list[tuple[float, float, float, float]], measure: str) -> tuple[float, float]:
    """Exact Mantel-Haenszel fixed-effect pooled estimate and SE (working scale)."""
    if measure == "OR":
        r_sum = 0.0
        s_sum = 0.0
        pr_sum = 0.0
        ps_qr_sum = 0.0
        qs_sum = 0.0
        for a, n1, c, n0 in counts_list:
            b = n1 - a
            d = n0 - c
            n_tot = n1 + n0
            if (a == 0 and c == 0) or (b == 0 and d == 0):
                continue
            r_i = (a * d) / n_tot
            s_i = (b * c) / n_tot
            p_i = (a + d) / n_tot
            q_i = (b + c) / n_tot
            r_sum += r_i
            s_sum += s_i
            pr_sum += p_i * r_i
            ps_qr_sum += p_i * s_i + q_i * r_i
            qs_sum += q_i * s_i
        if r_sum <= 0 or s_sum <= 0:
            raise ValueError("Mantel-Haenszel OR undefined (zero numerator or denominator sum).")
        mu = math.log(r_sum / s_sum)
        var = pr_sum / (2.0 * (r_sum ** 2)) + ps_qr_sum / (2.0 * r_sum * s_sum) + qs_sum / (2.0 * (s_sum ** 2))
        return mu, math.sqrt(max(var, 1e-12))

    if measure == "RR":
        r_sum = 0.0
        s_sum = 0.0
        num_var = 0.0
        for a, n1, c, n0 in counts_list:
            n_tot = n1 + n0
            r_sum += (a * n0) / n_tot
            s_sum += (c * n1) / n_tot
            num_var += (n1 * n0 * (a + c) - a * c * n_tot) / (n_tot ** 2)
        if r_sum <= 0 or s_sum <= 0:
            raise ValueError("Mantel-Haenszel RR undefined (zero numerator or denominator sum).")
        mu = math.log(r_sum / s_sum)
        var = num_var / (r_sum * s_sum)
        return mu, math.sqrt(max(var, 1e-12))

    # RD
    w_sum = 0.0
    wy_sum = 0.0
    j_sum = 0.0
    for a, n1, c, n0 in counts_list:
        b = n1 - a
        d = n0 - c
        n_tot = n1 + n0
        w_i = (n1 * n0) / n_tot
        w_sum += w_i
        wy_sum += w_i * ((a / n1) - (c / n0))
        j_sum += (a * b * (n0 ** 3) + c * d * (n1 ** 3)) / (n1 * n0 * (n_tot ** 2))
    mu = wy_sum / w_sum
    var = j_sum / (w_sum ** 2)
    return mu, math.sqrt(max(var, 1e-12))


def _pool_core(
    entries: list[dict[str, Any]],
    *,
    measure: str,
    model: str,
    method: str,
    tau2_estimator: str,
    hakn: bool,
) -> dict[str, Any]:
    y = np.array([e["yi"] for e in entries], dtype=np.float64)
    v = np.array([e["vi"] for e in entries], dtype=np.float64)
    k = len(y)

    w_fe = 1.0 / v
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2))) if k > 1 else 0.0
    q_df = max(0, k - 1)
    q_pval = float(scipy_stats.chi2.sf(q_stat, df=q_df)) if q_df > 0 else None
    i2 = max(0.0, ((q_stat - q_df) / q_stat) * 100.0) if (k > 1 and q_stat > 0) else 0.0
    h2 = max(1.0, q_stat / float(q_df)) if q_df > 0 else 1.0

    hakn_applied = False
    if model == "fixed":
        tau2 = 0.0
        weights = w_fe
        counts_2x2 = [e["counts_2x2"] for e in entries if e["counts_2x2"] is not None]
        if method == "mh" and len(counts_2x2) == k and measure in {"OR", "RR", "RD"}:
            mu, se_pool = _mh_fixed_pool(counts_2x2, measure)
        else:
            mu = mu_fe
            se_pool = math.sqrt(1.0 / float(np.sum(weights)))
        crit = 1.959963984540054
        ci_lo_w = mu - crit * se_pool
        ci_hi_w = mu + crit * se_pool
        p_val = float(2.0 * scipy_stats.norm.sf(abs(mu / se_pool)))
        pi_lo_w, pi_hi_w = None, None
    else:
        tau2 = _estimate_tau2(y, v, tau2_estimator)
        weights = 1.0 / (v + tau2)
        mu = float(np.sum(weights * y) / np.sum(weights))
        se_re = math.sqrt(1.0 / float(np.sum(weights)))
        if hakn and k >= 3:
            q_hk = float(np.sum(weights * ((y - mu) ** 2))) / float(k - 1)
            se_pool = se_re * math.sqrt(max(1.0, q_hk))
            crit = float(scipy_stats.t.ppf(0.975, df=k - 1))
            p_val = float(2.0 * scipy_stats.t.sf(abs(mu / se_pool), df=k - 1))
            hakn_applied = True
        else:
            se_pool = se_re
            crit = 1.959963984540054
            p_val = float(2.0 * scipy_stats.norm.sf(abs(mu / se_pool)))

        ci_lo_w = mu - crit * se_pool
        ci_hi_w = mu + crit * se_pool

        if k >= 3:
            t_pi = float(scipy_stats.t.ppf(0.975, df=k - 2))
            half_pi = t_pi * math.sqrt((se_re ** 2) + tau2)
            pi_lo_w = mu - half_pi
            pi_hi_w = mu + half_pi
        else:
            pi_lo_w, pi_hi_w = None, None

    is_ratio = measure in _RATIO_MEASURES
    def _back(val: Optional[float]) -> Optional[float]:
        if val is None:
            return None
        return math.exp(val) if is_ratio else val

    return {
        "weights": weights,
        "mu_work": mu,
        "effect": float(_back(mu)),
        "ci_lower": float(_back(ci_lo_w)),
        "ci_upper": float(_back(ci_hi_w)),
        "pi_lower": _back(pi_lo_w),
        "pi_upper": _back(pi_hi_w),
        "p_value": p_val,
        "q_stat": q_stat,
        "q_df": q_df,
        "q_pvalue": q_pval,
        "i2_percent": i2,
        "h2": h2,
        "tau2": tau2,
        "hakn_applied": hakn_applied,
    }


def _small_study_tests(entries: list[dict[str, Any]], measure: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
    k = len(entries)
    if k < 3:
        return None, None, None
    y = np.array([e["yi"] for e in entries], dtype=np.float64)
    se = np.sqrt(np.array([e["vi"] for e in entries], dtype=np.float64))

    # Egger regression: (y / se) = intercept + slope * (1 / se)
    prec = 1.0 / se
    snd = y / se
    if float(np.std(prec)) > 1e-12:
        X_eg = np.column_stack([np.ones(k), prec])
        beta_eg, _, _, _ = np.linalg.lstsq(X_eg, snd, rcond=None)
        resid_eg = snd - X_eg @ beta_eg
        sigma2_eg = float((resid_eg @ resid_eg) / float(k - 2))
        cov_eg = sigma2_eg * np.linalg.pinv(X_eg.T @ X_eg)
        se_int = math.sqrt(max(float(cov_eg[0, 0]), 1e-18))
        egger_int = float(beta_eg[0])
        egger_p = float(2.0 * scipy_stats.t.sf(abs(egger_int / se_int), df=k - 2))
    else:
        egger_int, egger_p = 0.0, 1.0

    # Peters regression (for 2x2 dichotomous counts): log_or = b0 + b1 * (1 / total_n), weighted by event variance
    peters_p: Optional[float] = None
    counts_list = [e["counts_2x2"] for e in entries]
    if measure in {"OR", "RR"} and all(c is not None for c in counts_list):
        inv_n = []
        w_pet = []
        for a, n1, c, n0 in counts_list:
            ntot = n1 + n0
            ev = max(a + c, 0.5)
            non_ev = max(ntot - ev, 0.5)
            inv_n.append(1.0 / ntot)
            w_pet.append((ev * non_ev) / ntot)
        x_p = np.asarray(inv_n, dtype=np.float64)
        w_arr = np.asarray(w_pet, dtype=np.float64)
        if float(np.std(x_p)) > 1e-12:
            X_w = np.column_stack([np.ones(k), x_p]) * np.sqrt(w_arr)[:, None]
            y_w = y * np.sqrt(w_arr)
            b_p, _, _, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
            r_p = y_w - X_w @ b_p
            s2_p = float((r_p @ r_p) / float(k - 2))
            cov_p = s2_p * np.linalg.pinv(X_w.T @ X_w)
            se_slope = math.sqrt(max(float(cov_p[1, 1]), 1e-18))
            peters_p = float(2.0 * scipy_stats.t.sf(abs(float(b_p[1]) / se_slope), df=k - 2))

    return egger_int, egger_p, peters_p


def pool_meta_outcome(spec: MetaOutcomeSpec | Mapping[str, Any]) -> PooledMetaResult:
    """Pool one clinical outcome from study-level counts, continuous stats, or generic effects."""
    typed_spec = spec if isinstance(spec, MetaOutcomeSpec) else MetaOutcomeSpec.model_validate(spec)
    measure = typed_spec.effect_measure
    warnings: list[str] = []
    excluded_double_zero: list[str] = []
    entries: list[dict[str, Any]] = []

    for st_in in typed_spec.studies:
        parsed = _study_to_working_scale(st_in, measure, typed_spec.continuity_correction)
        if parsed is None:
            excluded_double_zero.append(st_in.study_id)
            warnings.append(f"Excluded double-zero study '{st_in.study_id}' from {measure} pooling.")
        else:
            entries.append(parsed)

    if not entries:
        raise ValueError(f"Outcome {typed_spec.outcome!r} has zero poolable studies after double-zero exclusions.")

    pooled = _pool_core(
        entries,
        measure=measure,
        model=typed_spec.model,
        method=typed_spec.method,
        tau2_estimator=typed_spec.tau2_estimator,
        hakn=typed_spec.hakn,
    )

    is_ratio = measure in _RATIO_MEASURES
    weights = pooled["weights"]
    w_sum = float(np.sum(weights))
    study_rows: list[StudyPooledRow] = []
    for e, w in zip(entries, weights):
        yi = float(e["yi"])
        sei = math.sqrt(float(e["vi"]))
        lo_w = yi - 1.959963984540054 * sei
        hi_w = yi + 1.959963984540054 * sei
        study_rows.append(
            StudyPooledRow(
                study_id=e["study_id"],
                subgroup=e["subgroup"],
                yi=yi,
                vi=float(e["vi"]),
                sei=sei,
                effect=math.exp(yi) if is_ratio else yi,
                ci_lower=math.exp(lo_w) if is_ratio else lo_w,
                ci_upper=math.exp(hi_w) if is_ratio else hi_w,
                weight_pct=round(100.0 * float(w) / w_sum, 2) if w_sum > 0 else 0.0,
                total_n=int(e["total_n"]),
            )
        )

    # Leave-one-out sensitivity
    loo_rows: list[dict[str, Any]] = []
    if len(entries) >= 3:
        for idx, dropped in enumerate(entries):
            sub_entries = [e for j, e in enumerate(entries) if j != idx]
            sub_res = _pool_core(
                sub_entries,
                measure=measure,
                model=typed_spec.model,
                method=typed_spec.method,
                tau2_estimator=typed_spec.tau2_estimator,
                hakn=typed_spec.hakn,
            )
            loo_rows.append(
                {
                    "omitted_study": dropped["study_id"],
                    "effect_estimate": round(sub_res["effect"], 6),
                    "ci_lower": round(sub_res["ci_lower"], 6),
                    "ci_upper": round(sub_res["ci_upper"], 6),
                    "i2_percent": round(sub_res["i2_percent"], 2),
                }
            )

    # Subgroup analysis + Cochran's Q_between
    sub_groups_map: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        if e["subgroup"]:
            sub_groups_map.setdefault(str(e["subgroup"]), []).append(e)

    subgroup_results: list[SubgroupPooledResult] = []
    q_between: Optional[float] = None
    q_between_df: Optional[int] = None
    q_between_p: Optional[float] = None
    if len(sub_groups_map) >= 2:
        q_within_sum = 0.0
        for sg_name, sg_entries in sorted(sub_groups_map.items()):
            sg_pool = _pool_core(
                sg_entries,
                measure=measure,
                model=typed_spec.model,
                method=typed_spec.method,
                tau2_estimator=typed_spec.tau2_estimator,
                hakn=typed_spec.hakn,
            )
            q_within_sum += sg_pool["q_stat"]
            subgroup_results.append(
                SubgroupPooledResult(
                    subgroup=sg_name,
                    num_studies=len(sg_entries),
                    total_participants=sum(int(x["total_n"]) for x in sg_entries),
                    effect_estimate=round(sg_pool["effect"], 6),
                    ci_lower=round(sg_pool["ci_lower"], 6),
                    ci_upper=round(sg_pool["ci_upper"], 6),
                    p_value=sg_pool["p_value"],
                    q_stat=round(sg_pool["q_stat"], 4),
                    i2_percent=round(sg_pool["i2_percent"], 2),
                    tau2=round(sg_pool["tau2"], 6),
                )
            )
        if len(entries) == sum(len(v) for v in sub_groups_map.values()):
            q_between = max(0.0, pooled["q_stat"] - q_within_sum)
            q_between_df = len(sub_groups_map) - 1
            q_between_p = float(scipy_stats.chi2.sf(q_between, df=q_between_df)) if q_between_df > 0 else None

    egger_int, egger_p, peters_p = _small_study_tests(entries, measure)

    return PooledMetaResult(
        outcome=typed_spec.outcome,
        effect_measure=measure,
        model=typed_spec.model,
        method=typed_spec.method,
        tau2_estimator=typed_spec.tau2_estimator,
        hakn_applied=pooled["hakn_applied"],
        study_design=typed_spec.study_design,
        minimal_important_difference=typed_spec.minimal_important_difference,
        num_studies=len(entries),
        excluded_double_zero_studies=excluded_double_zero,
        total_participants=sum(int(e["total_n"]) for e in entries),
        effect_estimate=round(pooled["effect"], 6),
        ci_lower=round(pooled["ci_lower"], 6),
        ci_upper=round(pooled["ci_upper"], 6),
        p_value=pooled["p_value"],
        pi_lower=round(pooled["pi_lower"], 6) if pooled["pi_lower"] is not None else None,
        pi_upper=round(pooled["pi_upper"], 6) if pooled["pi_upper"] is not None else None,
        q_stat=round(pooled["q_stat"], 4),
        q_df=pooled["q_df"],
        q_pvalue=pooled["q_pvalue"],
        i2_percent=round(pooled["i2_percent"], 2),
        h2=round(pooled["h2"], 4),
        tau2=round(pooled["tau2"], 6),
        egger_intercept=round(egger_int, 4) if egger_int is not None else None,
        egger_p_value=round(egger_p, 6) if egger_p is not None else None,
        peters_p_value=round(peters_p, 6) if peters_p is not None else None,
        q_between=round(q_between, 4) if q_between is not None else None,
        q_between_df=q_between_df,
        q_between_pvalue=round(q_between_p, 6) if q_between_p is not None else None,
        subgroups=subgroup_results,
        leave_one_out=loo_rows,
        studies=study_rows,
        study_ids=[e["study_id"] for e in entries],
        warnings=warnings,
    )


def run_project_meta_pooling(
    specs: Sequence[MetaOutcomeSpec | Mapping[str, Any]],
    project_dir: Path | str,
    *,
    render_plots: bool = True,
) -> dict[str, Any]:
    """Pool outcomes and write locked ``meta/`` + ``audit_exports/`` + optional 300-DPI figures."""
    proj = Path(project_dir)
    meta_dir = proj / "meta"
    audit_dir = proj / "audit_exports"
    fig_dir = proj / "outputs" / "figures"
    meta_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    results = [pool_meta_outcome(sp) for sp in specs]
    results_path = meta_dir / "meta_pooling_results.json"
    results_path.write_text(
        json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    grade_inputs_path = meta_dir / "pooled_outcomes.json"
    grade_inputs_path.write_text(
        json.dumps([r.to_grade_outcome_input() for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_csv = audit_dir / "meta_pooling_summary.csv"
    cols = [
        "outcome", "effect_measure", "model", "tau2_estimator", "hakn_applied",
        "num_studies", "total_participants", "effect_estimate", "ci_lower",
        "ci_upper", "p_value", "pi_lower", "pi_upper", "i2_percent", "tau2",
        "egger_p_value", "peters_p_value",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in results:
            row = r.model_dump()
            writer.writerow({c: row.get(c, "") for c in cols})

    plot_paths: list[str] = []
    if render_plots and results:
        from meddraft_ai.synthesis.meta_plots import plot_forest, plot_funnel

        fig_dir.mkdir(parents=True, exist_ok=True)
        for idx, r in enumerate(results, start=1):
            slug = "".join(ch if ch.isalnum() else "_" for ch in r.outcome.lower()).strip("_") or f"outcome_{idx}"
            fp = fig_dir / f"forest_{slug}.png"
            plot_forest(r, fp)
            plot_paths.append(str(fp))
            if r.num_studies >= 3:
                fnp = fig_dir / f"funnel_{slug}.png"
                plot_funnel(r, fnp)
                plot_paths.append(str(fnp))

    return {
        "outcomes_pooled": len(results),
        "results_path": str(results_path),
        "pooled_outcomes_path": str(grade_inputs_path),
        "summary_csv_path": str(summary_csv),
        "plot_paths": plot_paths,
        "results": [r.model_dump() for r in results],
    }
