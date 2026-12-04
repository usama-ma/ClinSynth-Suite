"""Deterministic forensic math & integrity check engines for INSPECT-SR v1.1.2.

Implements offline-capable diagnostics aligned with Wilkinson et al. (BMJ 2026;394:e100611):
- Check 4.2: Randomization allocation block-size & simple-randomization plausibility
- Check 4.3: Baseline table plausibility (identical arms, terminal digits, SE/SD checks)
             with explicit guardrails against Benford's Law and routine baseline p-values
- Check 4.8: GRIM, percentage GRIM, and GRIMMER exact Decimal granularity & parity engine
- Check 4.9: Rounding-aware Student/Welch t-test p-value intervals (Bolland parity),
             continuous exact-reproduction warning, and 5-test categorical p-value checker
- Check 4.10: Overall vs subgroup rounding-aware mean/SD consistency, Bhatia-Davis
              scale bounds, and logical count hierarchy checks
- Checks 1.1-1.3, 3.1, 4.7: Transposed-name Retraction Watch / PubPeer query builder,
              tortured-phrase lexicon scanner, and cross-study duplication/outlier scanner
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, getcontext
from itertools import combinations
from typing import Any, Literal, Optional, Sequence
from urllib.parse import quote_plus

from scipy import stats as scipy_stats


# High precision decimal context for GRIM / GRIMMER exactness
getcontext().prec = 50

_TORTURED_PHRASES: tuple[tuple[str, str], ...] = (
    ("counterfeit consciousness", "artificial intelligence"),
    ("artificial insight", "artificial intelligence"),
    ("profound neural", "deep neural"),
    ("profound learning", "deep learning"),
    ("colossal information", "big data"),
    ("huge information", "big data"),
    ("haze figuring", "cloud computing"),
    ("mist computing", "cloud computing"),
    ("irregular timberland", "random forest"),
    ("arbitrary backwoods", "random forest"),
    ("flag to commotion", "signal to noise"),
    ("sign to clamor", "signal to noise"),
    ("bosom peril", "breast cancer"),
    ("bosom malignant growth", "breast cancer"),
    ("gaseous petrol", "natural gas"),
    ("mean squared blunder", "mean squared error"),
    ("root mean square blunder", "root mean square error"),
    ("least squares relapse", "least squares regression"),
    ("vital part examination", "principal component analysis"),
    ("help vector machine", "support vector machine"),
    ("bolster vector machine", "support vector machine"),
    ("choice tree", "decision tree"),
    ("guileless bayes", "naive bayes"),
    ("calculated relapse", "logistic regression"),
    ("strategic relapse", "logistic regression"),
    ("vitality utilization", "energy consumption"),
    ("web of things", "internet of things"),
    ("sensible inquiry", "research question"),
    ("arbitrary control preliminary", "randomized controlled trial"),
    ("haphazardly allocated", "randomly allocated"),
    ("worldwide positioning framework", "global positioning system"),
    ("fuzzy rationale", "fuzzy logic"),
)


def _infer_decimal_spec(
    value: float | int | str,
    explicit_decimals: Optional[int] = None,
) -> tuple[Decimal, int]:
    """Return ``(Decimal_value, decimal_places)`` without binary float truncation errors."""
    if isinstance(value, str):
        clean = value.strip()
        d = Decimal(clean)
        if explicit_decimals is not None:
            return d, int(explicit_decimals)
        if "." in clean:
            frac = clean.split(".", 1)[1]
            # Strip scientific notation suffix if present
            frac = re.split(r"[eE]", frac, maxsplit=1)[0]
            return d, len(frac)
        return d, 0

    if isinstance(value, int) and not isinstance(value, bool):
        return Decimal(value), (int(explicit_decimals) if explicit_decimals is not None else 0)

    clean = str(value).strip()
    d = Decimal(clean)
    if explicit_decimals is not None:
        return d, int(explicit_decimals)
    if "." in clean and "e" not in clean.lower():
        return d, len(clean.split(".", 1)[1])
    exp = d.normalize().as_tuple().exponent
    dec = -exp if isinstance(exp, int) and exp < 0 else 0
    return d, dec


def _half_width(decimals: int) -> float:
    return 0.5 * (10.0 ** (-int(decimals)))


def _decimal_matches(
    exact_val: Decimal,
    target_val: Decimal,
    decimals: int,
    rounding_mode: Literal["any", "half_up", "half_even"] = "any",
) -> bool:
    q = Decimal(10) ** (-int(decimals))
    target_q = target_val.quantize(q)
    modes = (
        (ROUND_HALF_UP, ROUND_HALF_EVEN)
        if rounding_mode == "any"
        else ((ROUND_HALF_UP,) if rounding_mode == "half_up" else (ROUND_HALF_EVEN,))
    )
    eps = Decimal("1e-12")
    for mode in modes:
        if exact_val.quantize(q, rounding=mode) == target_q:
            return True
        if (exact_val + eps).quantize(q, rounding=mode) == target_q:
            return True
        if (exact_val - eps).quantize(q, rounding=mode) == target_q:
            return True
    return False


# ---------------------------------------------------------------------------
# Check 4.2 — Randomization Allocation Plausibility
# ---------------------------------------------------------------------------


def check_allocation_plausibility(
    arm_ns: Sequence[int],
    *,
    allocation_method: Literal[
        "blocked_fixed",
        "blocked_permuted",
        "simple",
        "stratified",
        "minimisation",
        "other",
    ] = "simple",
    block_size: Optional[int] = None,
    single_center: bool = True,
    stratified: bool = False,
    allocation_ratio: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Evaluate Check 4.2 group-size plausibility against reported randomization method."""
    ns = [int(x) for x in arm_ns]
    if len(ns) < 2 or any(n <= 0 for n in ns):
        return {
            "check_id": "4.2",
            "flagged": True,
            "reason": "Expected >=2 arms with positive sample sizes.",
            "arm_ns": ns,
        }

    total_n = sum(ns)
    imbalance = max(ns) - min(ns)
    out: dict[str, Any] = {
        "check_id": "4.2",
        "arm_ns": ns,
        "total_n": total_n,
        "imbalance": imbalance,
        "allocation_method": allocation_method,
        "single_center": single_center,
        "stratified": stratified,
        "block_size": block_size,
        "flagged": False,
        "max_allowed_imbalance": None,
        "binomial_p": None,
        "note": "",
    }

    if allocation_method == "blocked_fixed":
        if block_size is None or block_size <= 0:
            out["note"] = "Fixed block randomization specified without block_size; cannot bound imbalance."
            return out
        if single_center and not stratified:
            k = len(ns)
            if allocation_ratio and len(allocation_ratio) == k and sum(allocation_ratio) > 0:
                ratio_sum = sum(float(r) for r in allocation_ratio)
                expected = [total_n * float(r) / ratio_sum for r in allocation_ratio]
                max_dev = max(abs(n_i - e_i) for n_i, e_i in zip(ns, expected))
                allowed = float(block_size) / 2.0
                out["max_allowed_imbalance"] = allowed
                if max_dev > allowed + 1e-9:
                    out["flagged"] = True
                    out["note"] = (
                        f"Single-center unstratified fixed block (size={block_size}) cannot produce "
                        f"deviation {max_dev:.2f} > {allowed:.2f} from target allocation ratio."
                    )
                    return out
            else:
                allowed = float(block_size) / float(k)
                out["max_allowed_imbalance"] = allowed
                if imbalance > allowed + 1e-9:
                    out["flagged"] = True
                    out["note"] = (
                        f"Single-center unstratified fixed block (size={block_size}, {k} arms) caps "
                        f"max imbalance at {allowed:g}, whereas observed imbalance is {imbalance}."
                    )
                    return out
            out["note"] = (
                f"Observed imbalance ({imbalance}) is within fixed-block bound ({out['max_allowed_imbalance']:g})."
            )
        else:
            out["note"] = (
                "Stratified or multi-center fixed-block allocation can allow cumulative imbalance across strata/sites."
            )
        return out

    if allocation_method == "simple" and len(ns) == 2:
        p_alloc = 0.5
        if allocation_ratio and len(allocation_ratio) == 2 and sum(allocation_ratio) > 0:
            p_alloc = float(allocation_ratio[0]) / float(sum(allocation_ratio))
        binom_res = scipy_stats.binomtest(ns[0], total_n, p=p_alloc, alternative="two-sided")
        out["binomial_p"] = round(float(binom_res.pvalue), 6)
        out["note"] = (
            f"Simple randomization diagnostic: exact binomial p={out['binomial_p']:.4f}. "
            "Unequal group sizes occur naturally under simple randomization; verify whether allocation "
            "method description matches observed sequence."
        )
        return out

    out["note"] = f"Allocation method '{allocation_method}' does not impose a deterministic fixed-block bound."
    return out


# ---------------------------------------------------------------------------
# Check 4.3 — Baseline Data Plausibility (with Guardrails)
# ---------------------------------------------------------------------------


def check_baseline_plausibility(
    baseline_rows: Sequence[dict[str, Any]],
    *,
    run_benford: bool = False,
    run_baseline_balance_p: bool = False,
) -> dict[str, Any]:
    """Analyze baseline table rows for identical arms, digit anomalies, and SE/SD mixups."""
    identical_vars: list[str] = []
    se_sd_suspects: list[dict[str, Any]] = []
    terminal_digits: list[int] = []

    for row in baseline_rows:
        if not isinstance(row, dict):
            continue
        vname = str(row.get("name") or "variable")
        arms = [a for a in (row.get("arms") or []) if isinstance(a, dict)]
        for idx, arm in enumerate(arms):
            for key in ("mean", "sd", "median", "value"):
                val = arm.get(key)
                if val is not None:
                    s_digits = re.sub(r"[^0-9]", "", str(val))
                    if s_digits:
                        terminal_digits.append(int(s_digits[-1]))

            n_val = arm.get("n")
            mean_val = arm.get("mean")
            sd_val = arm.get("sd")
            if n_val is not None and mean_val is not None and sd_val is not None:
                try:
                    nf = int(n_val)
                    mf = abs(float(mean_val))
                    sf = float(sd_val)
                    if nf >= 16 and mf > 0 and 0 < sf and (sf / mf) < 0.005:
                        se_sd_suspects.append(
                            {
                                "variable": vname,
                                "arm_index": idx,
                                "mean": mean_val,
                                "sd": sd_val,
                                "n": nf,
                                "classification": "extraction_correction_check",
                                "note": "Unusually narrow SD relative to mean; verify if SE was reported instead of SD before meta-analysis.",
                            }
                        )
                except (TypeError, ValueError):
                    pass

        if len(arms) >= 2:
            a1, a2 = arms[0], arms[1]
            same_mean_sd = (
                a1.get("mean") is not None
                and a2.get("mean") is not None
                and a1.get("sd") is not None
                and a2.get("sd") is not None
                and float(a1["mean"]) == float(a2["mean"])
                and float(a1["sd"]) == float(a2["sd"])
                and float(a1["sd"]) > 0
            )
            same_range = (
                a1.get("min") is not None
                and a2.get("min") is not None
                and a1.get("max") is not None
                and a2.get("max") is not None
                and float(a1["min"]) == float(a2["min"])
                and float(a1["max"]) == float(a2["max"])
            )
            if same_mean_sd or same_range:
                identical_vars.append(vname)

    even_pct = (
        round(100.0 * sum(1 for d in terminal_digits if d % 2 == 0) / len(terminal_digits), 1)
        if terminal_digits
        else 0.0
    )
    mult5_pct = (
        round(100.0 * sum(1 for d in terminal_digits if d in {0, 5}) / len(terminal_digits), 1)
        if terminal_digits
        else 0.0
    )

    excess_even_odd = len(terminal_digits) >= 8 and (even_pct >= 80.0 or even_pct <= 20.0)
    excess_mult5 = len(terminal_digits) >= 8 and mult5_pct >= 45.0

    guardrails = [
        "INSPECT-SR Check 4.3 advises against routine use of Benford's Law on clinical trial baseline tables.",
        "INSPECT-SR Check 4.3 advises against routine naive baseline balance p-value testing without specialist statistical evaluation.",
    ]
    disallowed_warnings: list[str] = []
    if run_benford:
        disallowed_warnings.append(
            "Benford's Law requested but intentionally suppressed: Benford distributions are not generally valid for RCT baseline characteristics."
        )
    if run_baseline_balance_p:
        disallowed_warnings.append(
            "Routine baseline p-value balance testing suppressed: non-expert baseline p-value pooling frequently creates spurious trustworthiness flags."
        )

    return {
        "check_id": "4.3",
        "flagged": (len(identical_vars) >= 2) or excess_even_odd or excess_mult5,
        "identical_arm_variables": identical_vars,
        "identical_arm_count": len(identical_vars),
        "terminal_digit_count": len(terminal_digits),
        "even_terminal_digit_pct": even_pct,
        "multiple_of_5_pct": mult5_pct,
        "excess_even_or_odd_digits": excess_even_odd,
        "excess_multiples_of_5": excess_mult5,
        "se_vs_sd_extraction_checks": se_sd_suspects,
        "method_guardrails": guardrails,
        "disallowed_method_warnings": disallowed_warnings,
    }


# ---------------------------------------------------------------------------
# Check 4.8 — GRIM, Percentage GRIM, & GRIMMER (Integer Granularity)
# ---------------------------------------------------------------------------


def check_grim(
    n: int,
    mean: float | int | str,
    *,
    decimals: Optional[int] = None,
    items: int = 1,
    rounding_mode: Literal["any", "half_up", "half_even"] = "any",
) -> dict[str, Any]:
    """Exact Decimal GRIM consistency test for means of integer-valued measures."""
    n_int = int(n)
    items_int = max(1, int(items))
    if n_int <= 0:
        raise ValueError("Sample size n must be positive for GRIM.")

    target, dec = _infer_decimal_spec(mean, decimals)
    denom = n_int * items_int
    approx_s = int((target * Decimal(denom)).to_integral_value(rounding=ROUND_HALF_UP))

    candidate_sums: list[int] = []
    for s_val in range(approx_s - 3, approx_s + 4):
        cand_mean = Decimal(s_val) / Decimal(denom)
        if _decimal_matches(cand_mean, target, dec, rounding_mode=rounding_mode):
            candidate_sums.append(s_val)

    return {
        "check_id": "4.8",
        "test": "GRIM",
        "n": n_int,
        "items": items_int,
        "reported_mean": str(mean),
        "decimals": dec,
        "rounding_mode": rounding_mode,
        "consistent": len(candidate_sums) > 0,
        "candidate_sums": candidate_sums,
        "reconstructed_means": [f"{float(Decimal(s) / Decimal(denom)):.{max(2, dec + 2)}f}" for s in candidate_sums],
    }


def check_grim_percentage(
    n: int,
    percentage: float | int | str,
    *,
    decimals: Optional[int] = None,
    rounding_mode: Literal["any", "half_up", "half_even"] = "any",
) -> dict[str, Any]:
    """GRIM test for percentages derived from integer participant counts out of ``n``."""
    n_int = int(n)
    if n_int <= 0:
        raise ValueError("Sample size n must be positive for percentage GRIM.")

    target, dec = _infer_decimal_spec(percentage, decimals)
    approx_k = int(((target / Decimal(100)) * Decimal(n_int)).to_integral_value(rounding=ROUND_HALF_UP))
    valid_counts: list[int] = []
    for k in range(max(0, approx_k - 3), min(n_int, approx_k + 3) + 1):
        pct_exact = (Decimal(100) * Decimal(k)) / Decimal(n_int)
        if _decimal_matches(pct_exact, target, dec, rounding_mode=rounding_mode):
            valid_counts.append(k)

    return {
        "check_id": "4.8",
        "test": "GRIM_PERCENTAGE",
        "n": n_int,
        "reported_percentage": str(percentage),
        "decimals": dec,
        "consistent": len(valid_counts) > 0,
        "candidate_counts": valid_counts,
    }


def check_grimmer(
    n: int,
    mean: float | int | str,
    sd: float | int | str,
    *,
    mean_decimals: Optional[int] = None,
    sd_decimals: Optional[int] = None,
    items: int = 1,
    population_sd: bool = False,
    scale_min: Optional[int] = None,
    scale_max: Optional[int] = None,
    rounding_mode: Literal["any", "half_up", "half_even"] = "any",
) -> dict[str, Any]:
    """Exact GRIM + GRIMMER test for integer-scale means and standard deviations."""
    grim_res = check_grim(
        n,
        mean,
        decimals=mean_decimals,
        items=items,
        rounding_mode=rounding_mode,
    )
    n_int = int(n)
    items_int = max(1, int(items))
    if n_int <= 1:
        return {**grim_res, "test": "GRIMMER", "grimmer_consistent": False, "consistent": False, "reason": "n <= 1"}

    sd_target, sd_dec = _infer_decimal_spec(sd, sd_decimals)
    if sd_target < Decimal(0):
        return {
            "check_id": "4.8",
            "test": "GRIMMER",
            "n": n_int,
            "items": items_int,
            "reported_mean": str(mean),
            "reported_sd": str(sd),
            "grim_consistent": grim_res["consistent"],
            "grimmer_consistent": False,
            "consistent": False,
            "reason": "Negative SD is impossible.",
            "candidate_pairs": [],
        }

    if not grim_res["consistent"]:
        return {
            "check_id": "4.8",
            "test": "GRIMMER",
            "n": n_int,
            "items": items_int,
            "reported_mean": str(mean),
            "reported_sd": str(sd),
            "grim_consistent": False,
            "grimmer_consistent": False,
            "consistent": False,
            "reason": "Failed GRIM prerequisite for integer mean.",
            "candidate_pairs": [],
        }

    denom = n_int if population_sd else (n_int - 1)
    hw = Decimal(10) ** (-sd_dec) * Decimal("0.5")
    sd_lo = max(Decimal(0), sd_target - hw - Decimal("1e-12"))
    sd_hi = sd_target + hw + Decimal("1e-12")
    k2 = Decimal(items_int * items_int)

    valid_pairs: list[dict[str, Any]] = []
    for s_val in grim_res["candidate_sums"]:
        if scale_min is not None and scale_max is not None:
            s_min_allowed = scale_min * n_int * items_int
            s_max_allowed = scale_max * n_int * items_int
            if not (s_min_allowed <= s_val <= s_max_allowed):
                continue

        # Minimum integer sum-of-squares Q = sum(y_i^2) for total S over n integers (convexity floor)
        a_floor = s_val // n_int
        rem = s_val - (n_int * a_floor)
        q_floor = (n_int - rem) * (a_floor * a_floor) + rem * ((a_floor + 1) * (a_floor + 1))

        # Optional scale-bounded ceiling for sum(y_i^2)
        q_ceil: Optional[int] = None
        if scale_min is not None and scale_max is not None and scale_max > scale_min:
            lo_y = scale_min * items_int
            hi_y = scale_max * items_int
            span = hi_y - lo_y
            excess = s_val - n_int * lo_y
            n_hi = excess // span
            rem_y = excess % span
            n_lo = n_int - n_hi - (1 if rem_y > 0 else 0)
            q_ceil = n_hi * (hi_y * hi_y) + n_lo * (lo_y * lo_y)
            if rem_y > 0:
                mid_y = lo_y + rem_y
                q_ceil += mid_y * mid_y

        s2_over_n = Decimal(s_val * s_val) / Decimal(n_int)
        q_lo_real = Decimal(denom) * k2 * (sd_lo * sd_lo) + s2_over_n
        q_hi_real = Decimal(denom) * k2 * (sd_hi * sd_hi) + s2_over_n

        q_start = max(q_floor, int(math.floor(float(q_lo_real))) - 1)
        q_end = int(math.ceil(float(q_hi_real))) + 1
        if q_ceil is not None:
            q_end = min(q_end, q_ceil)

        for q_int in range(q_start, q_end + 1):
            # Parity invariant: sum(y_i^2) === sum(y_i) (mod 2)
            if (q_int - s_val) % 2 != 0:
                continue
            ss_within = Decimal(q_int) - s2_over_n
            if ss_within < Decimal(0):
                continue
            var_val = ss_within / (Decimal(denom) * k2)
            sd_cand = var_val.sqrt()
            if _decimal_matches(sd_cand, sd_target, sd_dec, rounding_mode=rounding_mode):
                valid_pairs.append({"sum_S": s_val, "sum_squares_Q": q_int, "sd": f"{float(sd_cand):.6f}"})
                if len(valid_pairs) >= 10:
                    break
        if len(valid_pairs) >= 10:
            break

    return {
        "check_id": "4.8",
        "test": "GRIMMER",
        "n": n_int,
        "items": items_int,
        "reported_mean": str(mean),
        "reported_sd": str(sd),
        "mean_decimals": grim_res["decimals"],
        "sd_decimals": sd_dec,
        "grim_consistent": True,
        "grimmer_consistent": len(valid_pairs) > 0,
        "consistent": len(valid_pairs) > 0,
        "reason": "" if valid_pairs else "No integer sum-of-squares Q matches reported SD within rounding and parity bounds.",
        "candidate_pairs": valid_pairs,
    }


# ---------------------------------------------------------------------------
# Check 4.9 — Rounding-Aware Continuous & Categorical p-Value Checks
# ---------------------------------------------------------------------------


def _student_two_sided_p(n1: int, m1: float, sd1: float, n2: int, m2: float, sd2: float) -> float:
    df = n1 + n2 - 2
    if df <= 0:
        return 1.0
    sp2 = (((n1 - 1) * sd1 * sd1) + ((n2 - 1) * sd2 * sd2)) / df
    se = math.sqrt(max(0.0, sp2 * (1.0 / n1 + 1.0 / n2)))
    if se == 0.0:
        return 1.0 if abs(m1 - m2) == 0.0 else 0.0
    t_val = abs(m1 - m2) / se
    return float(max(0.0, min(1.0, 2.0 * scipy_stats.t.sf(t_val, df))))


def _welch_two_sided_p(n1: int, m1: float, sd1: float, n2: int, m2: float, sd2: float) -> float:
    v1 = (sd1 * sd1) / n1
    v2 = (sd2 * sd2) / n2
    se = math.sqrt(max(0.0, v1 + v2))
    if se == 0.0:
        return 1.0 if abs(m1 - m2) == 0.0 else 0.0
    t_val = abs(m1 - m2) / se
    den = (v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1)
    df = ((v1 + v2) ** 2) / den if den > 0 else float(n1 + n2 - 2)
    return float(max(0.0, min(1.0, 2.0 * scipy_stats.t.sf(t_val, df))))


def check_continuous_pvalue_consistency(
    n1: int,
    m1: float | int | str,
    sd1: float | int | str,
    n2: int,
    m2: float | int | str,
    sd2: float | int | str,
    reported_p: float | str,
    *,
    mean_decimals: Optional[int] = None,
    sd_decimals: Optional[int] = None,
    p_decimals: Optional[int] = None,
) -> dict[str, Any]:
    """Rounding-aware continuous two-sample t-test consistency checker (Mark Bolland parity)."""
    n1_i, n2_i = int(n1), int(n2)
    if n1_i <= 1 or n2_i <= 1:
        raise ValueError("Group sizes n1 and n2 must exceed 1.")

    dm1_dec, dec_m1 = _infer_decimal_spec(m1, mean_decimals)
    dm2_dec, dec_m2 = _infer_decimal_spec(m2, mean_decimals)
    ds1_dec, dec_s1 = _infer_decimal_spec(sd1, sd_decimals)
    ds2_dec, dec_s2 = _infer_decimal_spec(sd2, sd_decimals)
    rp_dec, dec_p = _infer_decimal_spec(reported_p, p_decimals)

    m1_f, m2_f = float(dm1_dec), float(dm2_dec)
    s1_f, s2_f = float(ds1_dec), float(ds2_dec)
    p_rep = float(rp_dec)

    if s1_f < 0 or s2_f < 0 or p_rep < 0.0 or p_rep > 1.0:
        return {
            "check_id": "4.9",
            "test": "continuous_t_test",
            "consistent": False,
            "error_flagged": True,
            "reason": "Impossible negative SD or out-of-range reported p-value.",
        }

    dm1_hw, dm2_hw = _half_width(dec_m1), _half_width(dec_m2)
    ds1_hw, ds2_hw = _half_width(dec_s1), _half_width(dec_s2)
    dp_hw = _half_width(dec_p)

    naive_student_p = _student_two_sided_p(n1_i, m1_f, s1_f, n2_i, m2_f, s2_f)
    naive_welch_p = _welch_two_sided_p(n1_i, m1_f, s1_f, n2_i, m2_f, s2_f)

    # Smallest possible p-value within rounding box: max |m1 - m2|, min SD1, min SD2
    diff_max = abs(m1_f - m2_f) + dm1_hw + dm2_hw
    s1_min = max(1e-12, s1_f - ds1_hw)
    s2_min = max(1e-12, s2_f - ds2_hw)
    p_min = min(
        _student_two_sided_p(n1_i, 0.0, s1_min, n2_i, diff_max, s2_min),
        _welch_two_sided_p(n1_i, 0.0, s1_min, n2_i, diff_max, s2_min),
    )

    # Largest possible p-value within rounding box: min |m1 - m2|, max SD1, max SD2
    diff_min = max(0.0, abs(m1_f - m2_f) - dm1_hw - dm2_hw)
    s1_max = s1_f + ds1_hw
    s2_max = s2_f + ds2_hw
    if diff_min == 0.0:
        p_max = 1.0
    else:
        p_max = max(
            _student_two_sided_p(n1_i, 0.0, s1_max, n2_i, diff_min, s2_max),
            _welch_two_sided_p(n1_i, 0.0, s1_max, n2_i, diff_min, s2_max),
        )

    p_rep_lo = max(0.0, p_rep - dp_hw)
    p_rep_hi = min(1.0, p_rep + dp_hw)
    consistent = (p_rep_hi >= p_min - 1e-12) and (p_rep_lo <= p_max + 1e-12)

    exact_repro = (
        abs(p_rep - naive_student_p) <= dp_hw + 1e-9
        or abs(p_rep - naive_welch_p) <= dp_hw + 1e-9
    )

    return {
        "check_id": "4.9",
        "test": "continuous_t_test",
        "naive_student_p": round(naive_student_p, 6),
        "naive_welch_p": round(naive_welch_p, 6),
        "p_min": round(p_min, 6),
        "p_max": round(p_max, 6),
        "reported_p": p_rep,
        "consistent": consistent,
        "error_flagged": not consistent,
        "exact_rounded_reproduction": exact_repro,
    }


def check_continuous_table_exact_repro_warning(
    row_results: Sequence[dict[str, Any]],
    *,
    min_rows: int = 3,
) -> dict[str, Any]:
    """Warn when ALL continuous table rows reproduce exact p-values from rounded stats alone."""
    rows = [r for r in row_results if isinstance(r, dict) and r.get("test") == "continuous_t_test"]
    n_rows = len(rows)
    exact_cnt = sum(1 for r in rows if r.get("exact_rounded_reproduction"))
    all_exact = n_rows >= min_rows and exact_cnt == n_rows
    return {
        "check_id": "4.9",
        "evaluated_rows": n_rows,
        "exact_reproduced_rows": exact_cnt,
        "all_exact_reproduction_warning": all_exact,
        "message": (
            f"All {n_rows} continuous variables reproduce p-values identically from rounded summary stats; "
            "verify whether summary stats rather than raw participant data were analyzed."
            if all_exact
            else ""
        ),
    }


def check_categorical_pvalue_consistency(
    table: Sequence[Sequence[int]],
    reported_p: Optional[float | str] = None,
    *,
    p_decimals: Optional[int] = None,
    per_row_reported_ps: Optional[Sequence[float]] = None,
    binary_mutually_exclusive: bool = False,
) -> dict[str, Any]:
    """Evaluate 5 categorical p-value tests and catch mutually exclusive split p-value errors."""
    mat = [[int(cell) for cell in row] for row in table]
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows else 0
    if n_rows < 2 or n_cols < 2 or any(len(r) != n_cols for r in mat):
        raise ValueError("Categorical table must be rectangular with shape >= 2x2.")

    test_ps: dict[str, float] = {}
    chi2_raw, p_chi2, _, _ = scipy_stats.chi2_contingency(mat, correction=False)
    test_ps["pearson_chi2"] = float(p_chi2)

    g_stat, p_g, _, _ = scipy_stats.chi2_contingency(mat, lambda_="log-likelihood", correction=False)
    test_ps["g_test_likelihood_ratio"] = float(p_g)

    if n_rows == 2 and n_cols == 2:
        _, p_yates, _, _ = scipy_stats.chi2_contingency(mat, correction=True)
        test_ps["yates_chi2"] = float(p_yates)

        _, p_fisher = scipy_stats.fisher_exact(mat)
        test_ps["fisher_exact"] = float(p_fisher)

        a, b = mat[0][0], mat[0][1]
        c, d = mat[1][0], mat[1][1]
        n_grp1 = a + c
        n_grp2 = b + d
        if n_grp1 > 0 and n_grp2 > 0:
            p1 = a / n_grp1
            p2 = b / n_grp2
            p_pool = (a + b) / (n_grp1 + n_grp2)
            se_pool = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n_grp1 + 1.0 / n_grp2)))
            if se_pool > 0:
                z_val = abs(p1 - p2) / se_pool
                test_ps["two_proportion_z_pooled"] = float(max(0.0, min(1.0, 2.0 * scipy_stats.norm.sf(z_val))))
            se_unpooled = math.sqrt(max(0.0, (p1 * (1.0 - p1)) / n_grp1 + (p2 * (1.0 - p2)) / n_grp2))
            if se_unpooled > 0:
                z_u = abs(p1 - p2) / se_unpooled
                test_ps["two_proportion_z_unpooled"] = float(max(0.0, min(1.0, 2.0 * scipy_stats.norm.sf(z_u))))

    split_error = False
    if binary_mutually_exclusive and n_rows == 2 and per_row_reported_ps and len(per_row_reported_ps) >= 2:
        distinct_ps = {round(float(x), 6) for x in per_row_reported_ps}
        if len(distinct_ps) >= 2:
            split_error = True

    matched_tests: list[str] = []
    consistent = True
    tol = 1e-4
    rep_p_f: Optional[float] = None
    if reported_p is not None:
        rp_dec, dec_p = _infer_decimal_spec(reported_p, p_decimals)
        rep_p_f = float(rp_dec)
        tol = max(1e-4, _half_width(dec_p) + 1e-5)
        for tname, tp in test_ps.items():
            if abs(tp - rep_p_f) <= tol:
                matched_tests.append(tname)
        consistent = (len(matched_tests) > 0) and (not split_error)
    elif split_error:
        consistent = False

    if per_row_reported_ps and len(per_row_reported_ps) >= 2 and not matched_tests:
        for rp in per_row_reported_ps:
            rp_f = float(rp)
            for tname, tp in test_ps.items():
                if abs(tp - rp_f) <= max(1e-4, tol) and tname not in matched_tests:
                    matched_tests.append(tname)
        if binary_mutually_exclusive and split_error:
            consistent = False

    return {
        "check_id": "4.9",
        "test": "categorical_table",
        "chi2_statistic": round(float(chi2_raw), 6),
        "g_statistic": round(float(g_stat), 6),
        "computed_p_values": {k: round(v, 6) for k, v in test_ps.items()},
        "reported_p": rep_p_f,
        "matched_tests": matched_tests,
        "split_binary_pvalue_error": split_error,
        "consistent": consistent,
        "error_flagged": not consistent,
    }


# ---------------------------------------------------------------------------
# Check 4.10 — Subgroup Consistency, Scale Bounds, & Logical Count Checks
# ---------------------------------------------------------------------------


def check_subgroup_consistency(
    overall_n: int,
    overall_mean: float | int | str,
    subgroups: Sequence[dict[str, Any]],
    *,
    overall_sd: Optional[float | int | str] = None,
    overall_mean_decimals: Optional[int] = None,
    overall_sd_decimals: Optional[int] = None,
) -> dict[str, Any]:
    """Rounding-aware consistency check comparing overall cohort (N, M, SD) vs subgroups."""
    n_tot = int(overall_n)
    ov_m_dec, dec_ov_m = _infer_decimal_spec(overall_mean, overall_mean_decimals)
    ov_m_f = float(ov_m_dec)
    hw_ov_m = _half_width(dec_ov_m)
    ov_lo, ov_hi = ov_m_f - hw_ov_m, ov_m_f + hw_ov_m

    sub_parsed: list[dict[str, Any]] = []
    sum_n = 0
    for sg in subgroups:
        ni = int(sg["n"])
        mi_dec, dec_mi = _infer_decimal_spec(sg["mean"], sg.get("mean_decimals"))
        mi_f = float(mi_dec)
        hw_mi = _half_width(dec_mi)
        si_f: Optional[float] = None
        hw_si = 0.0
        if sg.get("sd") is not None:
            si_dec, dec_si = _infer_decimal_spec(sg["sd"], sg.get("sd_decimals"))
            si_f = float(si_dec)
            hw_si = _half_width(dec_si)
        sub_parsed.append(
            {
                "n": ni,
                "mean": mi_f,
                "mean_lo": mi_f - hw_mi,
                "mean_hi": mi_f + hw_mi,
                "sd": si_f,
                "sd_lo": max(0.0, si_f - hw_si) if si_f is not None else None,
                "sd_hi": (si_f + hw_si) if si_f is not None else None,
            }
        )
        sum_n += ni

    n_match = sum_n == n_tot
    if not n_match or n_tot <= 0 or not sub_parsed:
        return {
            "check_id": "4.10",
            "test": "subgroup_consistency",
            "n_match": n_match,
            "subgroup_n_sum": sum_n,
            "overall_n": n_tot,
            "consistent": False,
            "contradiction_flagged": True,
            "reason": f"Subgroup sample sizes sum to {sum_n}, which != overall N={n_tot}.",
        }

    weighted_mean = sum(s["n"] * s["mean"] for s in sub_parsed) / n_tot
    sub_mean_min = sum(s["n"] * s["mean_lo"] for s in sub_parsed) / n_tot
    sub_mean_max = sum(s["n"] * s["mean_hi"] for s in sub_parsed) / n_tot
    mean_consistent = (sub_mean_max >= ov_lo - 1e-12) and (sub_mean_min <= ov_hi + 1e-12)

    sd_consistent = True
    pooled_sd_point: Optional[float] = None
    sd_bounds: Optional[list[float]] = None
    if overall_sd is not None and all(s["sd"] is not None for s in sub_parsed) and n_tot > 1:
        ov_sd_dec, dec_ov_sd = _infer_decimal_spec(overall_sd, overall_sd_decimals)
        ov_sd_f = float(ov_sd_dec)
        hw_ov_sd = _half_width(dec_ov_sd)

        ss_within_pt = sum((s["n"] - 1) * (s["sd"] ** 2) for s in sub_parsed)
        ss_between_pt = sum(s["n"] * ((s["mean"] - weighted_mean) ** 2) for s in sub_parsed)
        pooled_sd_point = round(math.sqrt((ss_within_pt + ss_between_pt) / (n_tot - 1)), 6)

        # Conservative bounding over subgroup rounding box
        ss_within_min = sum((s["n"] - 1) * (s["sd_lo"] ** 2) for s in sub_parsed)
        ss_within_max = sum((s["n"] - 1) * (s["sd_hi"] ** 2) for s in sub_parsed)

        center_lo = max(ov_lo, sub_mean_min) if mean_consistent else weighted_mean
        center_hi = min(ov_hi, sub_mean_max) if mean_consistent else weighted_mean
        all_overlap_lo = max(s["mean_lo"] for s in sub_parsed)
        all_overlap_hi = min(s["mean_hi"] for s in sub_parsed)
        if all_overlap_lo <= all_overlap_hi:
            ss_between_min = 0.0
        else:
            # Minimize sum n_i (mu_i - mu_bar)^2 roughly via clamping toward grand mean interval
            g_mid = 0.5 * (center_lo + center_hi)
            clamped = [min(s["mean_hi"], max(s["mean_lo"], g_mid)) for s in sub_parsed]
            w_clamped = sum(s["n"] * m for s, m in zip(sub_parsed, clamped)) / n_tot
            ss_between_min = sum(s["n"] * ((m - w_clamped) ** 2) for s, m in zip(sub_parsed, clamped))

        extreme_means = [
            s["mean_lo"] if s["mean"] < weighted_mean else s["mean_hi"]
            for s in sub_parsed
        ]
        w_ext = sum(s["n"] * m for s, m in zip(sub_parsed, extreme_means)) / n_tot
        ss_between_max = sum(s["n"] * ((m - w_ext) ** 2) for s, m in zip(sub_parsed, extreme_means))

        sd_min = math.sqrt(max(0.0, (ss_within_min + ss_between_min) / (n_tot - 1)))
        sd_max = math.sqrt(max(0.0, (ss_within_max + ss_between_max) / (n_tot - 1)))
        sd_bounds = [round(sd_min, 6), round(sd_max, 6)]
        sd_consistent = (sd_max >= max(0.0, ov_sd_f - hw_ov_sd) - 1e-12) and (sd_min <= ov_sd_f + hw_ov_sd + 1e-12)

    overall_ok = n_match and mean_consistent and sd_consistent
    return {
        "check_id": "4.10",
        "test": "subgroup_consistency",
        "n_match": n_match,
        "overall_n": n_tot,
        "reported_overall_mean": ov_m_f,
        "overall_mean_bounds": [round(ov_lo, 6), round(ov_hi, 6)],
        "weighted_subgroup_mean": round(weighted_mean, 6),
        "subgroup_mean_rounding_bounds": [round(sub_mean_min, 6), round(sub_mean_max, 6)],
        "mean_consistent": mean_consistent,
        "pooled_sd_point": pooled_sd_point,
        "subgroup_sd_rounding_bounds": sd_bounds,
        "sd_consistent": sd_consistent,
        "consistent": overall_ok,
        "contradiction_flagged": not overall_ok,
    }


def check_scale_bounds(
    mean: float | int | str,
    scale_min: float,
    scale_max: float,
    *,
    sd: Optional[float | int | str] = None,
    n: Optional[int] = None,
    mean_decimals: Optional[int] = None,
    sd_decimals: Optional[int] = None,
    population_sd: bool = False,
) -> dict[str, Any]:
    """Check whether reported mean falls within [a, b] and SD respects Bhatia-Davis inequality."""
    a, b = float(scale_min), float(scale_max)
    if b < a:
        raise ValueError("scale_max must be >= scale_min.")

    m_dec, dec_m = _infer_decimal_spec(mean, mean_decimals)
    m_f = float(m_dec)
    hw_m = _half_width(dec_m)
    m_lo, m_hi = m_f - hw_m, m_f + hw_m
    mean_in_bounds = (m_hi >= a - 1e-12) and (m_lo <= b + 1e-12)

    sd_in_bounds = True
    sd_max_allowed: Optional[float] = None
    sd_f: Optional[float] = None
    if sd is not None:
        sd_dec, dec_s = _infer_decimal_spec(sd, sd_decimals)
        sd_f = float(sd_dec)
        hw_s = _half_width(dec_s)
        if sd_f < 0:
            sd_in_bounds = False
            sd_max_allowed = 0.0
        elif mean_in_bounds:
            # Find point M inside [m_lo, m_hi] \cap [a, b] maximizing (M - a)(b - M)
            cl_lo = max(a, m_lo)
            cl_hi = min(b, m_hi)
            mid_scale = 0.5 * (a + b)
            m_best = mid_scale if cl_lo <= mid_scale <= cl_hi else (cl_lo if abs(cl_lo - mid_scale) < abs(cl_hi - mid_scale) else cl_hi)
            pop_var_max = max(0.0, (m_best - a) * (b - m_best))
            if not population_sd and n is not None and int(n) > 1:
                var_max = (float(n) / float(int(n) - 1)) * pop_var_max
            else:
                var_max = pop_var_max
            sd_max_allowed = round(math.sqrt(var_max), 6)
            sd_in_bounds = (sd_f - hw_s) <= sd_max_allowed + 1e-12
        else:
            sd_in_bounds = False

    return {
        "check_id": "4.10",
        "test": "scale_bounds",
        "scale_min": a,
        "scale_max": b,
        "reported_mean": m_f,
        "mean_in_bounds": mean_in_bounds,
        "reported_sd": sd_f,
        "bhatia_davis_max_sd": sd_max_allowed,
        "sd_in_bounds": sd_in_bounds,
        "consistent": mean_in_bounds and sd_in_bounds,
        "contradiction_flagged": not (mean_in_bounds and sd_in_bounds),
    }


def check_logical_counts(
    *,
    total_n: Optional[int] = None,
    category_counts: Optional[Sequence[int]] = None,
    event_pairs: Optional[Sequence[dict[str, Any]]] = None,
    hierarchy_constraints: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Verify logical arithmetic bounds (events <= n, category sum == N, subset <= superset)."""
    violations: list[str] = []

    if total_n is not None and category_counts is not None:
        cat_ints = [int(c) for c in category_counts]
        if any(c < 0 for c in cat_ints):
            violations.append(f"Negative count in category_counts={cat_ints}.")
        if sum(cat_ints) != int(total_n):
            violations.append(f"Mutually exclusive category_counts sum ({sum(cat_ints)}) != total_n ({total_n}).")

    for pair in event_pairs or []:
        if not isinstance(pair, dict):
            continue
        lbl = str(pair.get("label") or "event")
        ev = int(pair.get("events", 0))
        den = int(pair.get("n", 0))
        if ev < 0 or den < 0 or ev > den:
            violations.append(f"Impossible event/denominator for '{lbl}': events={ev} > n={den}.")

    for hc in hierarchy_constraints or []:
        if not isinstance(hc, dict):
            continue
        sub_lbl = str(hc.get("subset_label") or "subset")
        sup_lbl = str(hc.get("superset_label") or "superset")
        sub_c = int(hc.get("subset_count", 0))
        sup_c = int(hc.get("superset_count", 0))
        if sub_c < 0 or sup_c < 0 or sub_c > sup_c:
            violations.append(
                f"Impossible hierarchy count: '{sub_lbl}' ({sub_c}) exceeds '{sup_lbl}' ({sup_c})."
            )

    return {
        "check_id": "4.10",
        "test": "logical_counts",
        "consistent": len(violations) == 0,
        "contradiction_flagged": len(violations) > 0,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Checks 1.1-1.3, 3.1, & 4.7 Helpers
# ---------------------------------------------------------------------------


def _transpose_author_name(full_name: str) -> str:
    parts = [p for p in re.split(r"\s+", full_name.strip()) if p]
    if len(parts) < 2:
        return full_name.strip()
    if "," in parts[0]:
        last = parts[0].rstrip(",")
        rest = " ".join(parts[1:])
        return f"{rest} {last}".strip()
    return f"{parts[-1]} {' '.join(parts[:-1])}".strip()


def build_post_publication_queries(
    *,
    doi: Optional[str] = None,
    title: Optional[str] = None,
    first_author: Optional[str] = None,
    corresponding_author: Optional[str] = None,
    last_author: Optional[str] = None,
    middle_authors: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate Check 1.1-1.3 Retraction Watch Database & PubPeer queries (with name transpositions)."""
    queries: list[dict[str, str]] = []
    if doi and str(doi).strip():
        clean_doi = str(doi).strip()
        queries.append(
            {
                "check": "1.1/1.2",
                "target": "retractiondatabase.org",
                "query_type": "doi",
                "query": clean_doi,
                "url": f"https://retractiondatabase.org/RetractionSearch.aspx?AspxAutoDetectCookieSupport=1#?doi={quote_plus(clean_doi)}",
            }
        )
        queries.append(
            {
                "check": "1.2",
                "target": "pubpeer.com",
                "query_type": "doi",
                "query": clean_doi,
                "url": f"https://pubpeer.com/search?q={quote_plus(clean_doi)}",
            }
        )
    if title and str(title).strip():
        clean_title = str(title).strip()
        queries.append(
            {
                "check": "1.1/1.2",
                "target": "pubpeer.com",
                "query_type": "title",
                "query": clean_title,
                "url": f"https://pubpeer.com/search?q={quote_plus(clean_title)}",
            }
        )

    seen_authors: set[str] = set()
    for role, name in (
        ("first_author", first_author),
        ("corresponding_author", corresponding_author),
        ("last_author", last_author),
    ):
        if not name or not str(name).strip():
            continue
        clean_name = str(name).strip()
        transposed = _transpose_author_name(clean_name)
        for variant_lbl, q_name in (("normal", clean_name), ("transposed", transposed)):
            if not q_name or q_name.lower() in seen_authors:
                continue
            seen_authors.add(q_name.lower())
            queries.append(
                {
                    "check": "1.3",
                    "role": role,
                    "target": "retractiondatabase.org",
                    "query_type": f"author_{variant_lbl}",
                    "query": q_name,
                    "url": f"https://retractiondatabase.org/RetractionSearch.aspx?author={quote_plus(q_name)}",
                }
            )

    return {
        "database_policy": (
            "Search the official Retraction Watch Database at https://retractiondatabase.org/ "
            "(and journal website + PubPeer). Do NOT use the https://retractionwatch.com/ blog search, "
            "which does not query the full retraction database."
        ),
        "queries": queries,
        "middle_author_guidance": (
            f"Inspect contribution statements if concerns exist for middle authors: {list(middle_authors)}"
            if middle_authors
            else "Prioritize first, corresponding, and last authors; check contribution statements before weighting middle-author records."
        ),
    }


def scan_tortured_phrases(text: str) -> dict[str, Any]:
    """Scan manuscript text for known synonymized 'tortured phrases' (INSPECT-SR Check 3.1)."""
    clean_text = text or ""
    matches: list[dict[str, str]] = []
    for phrase, standard_term in _TORTURED_PHRASES:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        for m in pattern.finditer(clean_text):
            ctx = " ".join(clean_text[max(0, m.start() - 40) : m.end() + 40].split())
            matches.append(
                {
                    "tortured_phrase": m.group(0),
                    "expected_term": standard_term,
                    "context": ctx,
                }
            )

    return {
        "check_id": "3.1",
        "flagged": len(matches) > 0,
        "match_count": len(matches),
        "matches": matches,
        "note": (
            "Tortured phrases may indicate automated paraphrasing/plagiarism concealment; distinguish "
            "from legitimate non-native language editing software before assigning domain concerns."
            if matches
            else "No known tortured phrases detected."
        ),
    }


def scan_cross_study_duplication_and_outliers(
    studies: Sequence[dict[str, Any]],
    *,
    team_key: str = "author_team",
    divergence_ratio_threshold: float = 6.0,
) -> dict[str, Any]:
    """Detect duplicated treatment effects across trials and extreme team outlier CIs (Check 4.7).

    Each item in ``studies`` supports:
    - ``study_id`` (str)
    - ``author_team`` (str)
    - ``effects`` (dict[outcome, float]) OR single ``effect`` + ``ci_lower`` + ``ci_upper`` + ``se``/``weight``
    """
    study_list = [dict(s) for s in studies if isinstance(s, dict) and s.get("study_id")]
    duplicated_pairs: list[dict[str, Any]] = []

    # 1. Cross-trial multi-outcome effect duplication
    for s1, s2 in combinations(study_list, 2):
        e1 = s1.get("effects") or {}
        e2 = s2.get("effects") or {}
        if isinstance(e1, dict) and isinstance(e2, dict):
            shared = sorted(set(e1) & set(e2))
            near_exact: list[str] = []
            for out in shared:
                try:
                    v1, v2 = float(e1[out]), float(e2[out])
                    if abs(v1 - v2) <= max(1e-6, 0.01 * max(abs(v1), abs(v2), 1e-6)):
                        near_exact.append(out)
                except (TypeError, ValueError):
                    continue
            if len(near_exact) >= 2:
                duplicated_pairs.append(
                    {
                        "study_1": s1["study_id"],
                        "study_2": s2["study_id"],
                        "same_team": bool(s1.get(team_key) and s1.get(team_key) == s2.get(team_key)),
                        "matching_outcomes": near_exact,
                    }
                )

    # 2. Same-team extreme meta-analytic CI divergence (Check 4.7 Example 2)
    outlier_teams: list[dict[str, Any]] = []
    by_team: dict[str, list[dict[str, Any]]] = {}
    for st in study_list:
        tm = str(st.get(team_key) or "").strip()
        if tm and st.get("ci_lower") is not None and st.get("ci_upper") is not None:
            by_team.setdefault(tm, []).append(st)

    for tm, tm_studies in by_team.items():
        others = [
            st for st in study_list
            if str(st.get(team_key) or "").strip() != tm
            and st.get("ci_lower") is not None
            and st.get("ci_upper") is not None
        ]
        if len(tm_studies) < 2 or not others:
            continue

        # Inverse-variance pooled CI of remaining studies
        w_sum = 0.0
        wx_sum = 0.0
        for ost in others:
            lo = float(ost["ci_lower"])
            hi = float(ost["ci_upper"])
            est = float(ost.get("effect") if ost.get("effect") is not None else 0.5 * (lo + hi))
            se = float(ost["se"]) if ost.get("se") else max(1e-6, (hi - lo) / (2.0 * 1.96))
            w = float(ost["weight"]) if ost.get("weight") else (1.0 / (se * se))
            w_sum += w
            wx_sum += w * est

        if w_sum <= 0:
            continue
        rem_mean = wx_sum / w_sum
        rem_se = math.sqrt(1.0 / w_sum)
        rem_ci_lo = rem_mean - 1.96 * rem_se
        rem_ci_hi = rem_mean + 1.96 * rem_se

        lowest_tm_ci_lo = min(float(s["ci_lower"]) for s in tm_studies)
        highest_tm_ci_hi = max(float(s["ci_upper"]) for s in tm_studies)

        # Positive benefit scale divergence (lower CI of suspect team vs upper CI of remaining)
        if rem_ci_hi > 0 and lowest_tm_ci_lo > 0 and (lowest_tm_ci_lo / rem_ci_hi) > divergence_ratio_threshold:
            outlier_teams.append(
                {
                    "author_team": tm,
                    "team_study_ids": [s["study_id"] for s in tm_studies],
                    "lowest_team_ci_lower": round(lowest_tm_ci_lo, 4),
                    "remaining_pooled_ci": [round(rem_ci_lo, 4), round(rem_ci_hi, 4)],
                    "divergence_ratio": round(lowest_tm_ci_lo / rem_ci_hi, 3),
                }
            )
        elif rem_ci_lo < 0 and highest_tm_ci_hi < 0 and abs(highest_tm_ci_hi / rem_ci_lo) > divergence_ratio_threshold:
            outlier_teams.append(
                {
                    "author_team": tm,
                    "team_study_ids": [s["study_id"] for s in tm_studies],
                    "highest_team_ci_upper": round(highest_tm_ci_hi, 4),
                    "remaining_pooled_ci": [round(rem_ci_lo, 4), round(rem_ci_hi, 4)],
                    "divergence_ratio": round(abs(highest_tm_ci_hi / rem_ci_lo), 3),
                }
            )

    return {
        "check_id": "4.7",
        "flagged": bool(duplicated_pairs or outlier_teams),
        "duplicated_effect_pairs": duplicated_pairs,
        "outlier_teams": outlier_teams,
    }
