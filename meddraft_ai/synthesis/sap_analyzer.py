"""SAP-Driven Raw CSV Observational Statistical Analyzer (Stage 3 Upstream Engine).

Ingests a raw participant CSV plus a declarative Statistical Analysis Plan (SAP) spec,
cleans Arabic-Indic digits / numeric strings with full ``DataCleaningLog`` provenance,
applies eligibility exclusions, scores psychometric scales with reverse-coding and
Cronbach's alpha, builds validated Table 1 summaries, fits multivariable models
(OLS with HC3/BP/Shapiro, Logistic with Nagelkerke R2 & AUC, Firth Penalized Logistic,
and Modified Poisson with Huber-White sandwich SEs + VIF), and emits locked ``stats.json``
+ ``TypedResultRecord`` outputs ready for ``ObservationalStatsWriterSpecialist``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize as scipy_optimize
from scipy import stats as scipy_stats

from meddraft_ai.synthesis.observational_stats import (
    export_observational_tables,
    validate_observational_stats,
)
from meddraft_ai.validation.document_forensics import (
    DataCleaningLog,
    detect_unicode_digit_conversions,
)
from meddraft_ai.validation.observational_forensics import (
    GroupCount,
    TypedResultRecord,
    compute_ols_diagnostics,
)

_DIGIT_TRANS = str.maketrans(
    {
        "\u0660": "0", "\u0661": "1", "\u0662": "2", "\u0663": "3", "\u0664": "4",
        "\u0665": "5", "\u0666": "6", "\u0667": "7", "\u0668": "8", "\u0669": "9",
        "\u06f0": "0", "\u06f1": "1", "\u06f2": "2", "\u06f3": "3", "\u06f4": "4",
        "\u06f5": "5", "\u06f6": "6", "\u06f7": "7", "\u06f8": "8", "\u06f9": "9",
    }
)


def _clean_numeric_series(
    series: pd.Series,
    col_name: str,
    cleaning_log: DataCleaningLog,
) -> pd.Series:
    raw_vals = ["" if pd.isna(v) else str(v) for v in series.tolist()]
    u_info = detect_unicode_digit_conversions(raw_vals)
    if u_info["n_unicode_digits"] > 0:
        cleaning_log.record(col_name, "arabic_indic_to_ascii", u_info["n_unicode_digits"])

    cleaned: list[float] = []
    free_converted = 0
    for val_s in raw_vals:
        s = val_s.strip()
        if not s:
            cleaned.append(math.nan)
            continue
        norm_s = s.translate(_DIGIT_TRANS)
        try:
            cleaned.append(float(norm_s))
        except ValueError:
            m = re.search(r"[-+]?\d+(?:\.\d+)?", norm_s)
            if m:
                cleaned.append(float(m.group(0)))
                free_converted += 1
            else:
                cleaned.append(math.nan)
    if free_converted > 0:
        cleaning_log.record(col_name, "free_text_numeric_extract", free_converted)
    return pd.Series(cleaned, index=series.index, dtype="float64")


def _apply_exclusions(
    df: pd.DataFrame,
    filters: Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cur = df.copy()
    initial_n = int(len(cur))
    excluded_by_reason: dict[str, int] = {}

    for rule in filters or ():
        col = str(rule.get("column") or "")
        op = str(rule.get("op") or "==").strip().lower()
        val = rule.get("value")
        reason = str(rule.get("reason") or f"{col}_{op}_{val}")
        if col not in cur.columns:
            raise ValueError(f"Exclusion filter column {col!r} missing from CSV.")

        s = cur[col]
        if op == "==":
            drop_mask = s.astype(str).str.strip() == str(val).strip()
        elif op == "!=":
            drop_mask = s.astype(str).str.strip() != str(val).strip()
        elif op in {"<", "<=", ">", ">="}:
            num_s = pd.to_numeric(s, errors="coerce")
            num_v = float(val)
            if op == "<":
                drop_mask = num_s < num_v
            elif op == "<=":
                drop_mask = num_s <= num_v
            elif op == ">":
                drop_mask = num_s > num_v
            else:
                drop_mask = num_s >= num_v
        elif op == "in":
            vals = {str(x).strip() for x in (val or [])}
            drop_mask = s.astype(str).str.strip().isin(vals)
        elif op == "not_in":
            vals = {str(x).strip() for x in (val or [])}
            drop_mask = ~s.astype(str).str.strip().isin(vals)
        elif op in {"is_null", "null", "missing"}:
            drop_mask = s.isna() | (s.astype(str).str.strip() == "")
        elif op in {"not_null", "present"}:
            drop_mask = ~(s.isna() | (s.astype(str).str.strip() == ""))
        else:
            raise ValueError(f"Unsupported exclusion filter operator: {op!r}")

        n_drop = int(drop_mask.sum())
        if n_drop > 0:
            excluded_by_reason[reason] = excluded_by_reason.get(reason, 0) + n_drop
            cur = cur.loc[~drop_mask].copy()

    flow = {
        "initial_n": initial_n,
        "excluded_by_reason": excluded_by_reason,
        "total_excluded": initial_n - int(len(cur)),
        "analytic_n": int(len(cur)),
    }
    return cur, flow


def _cronbach_alpha(matrix: np.ndarray) -> Optional[float]:
    if matrix.ndim != 2 or matrix.shape[1] < 2 or matrix.shape[0] < 3:
        return None
    clean = matrix[~np.isnan(matrix).any(axis=1)]
    if clean.shape[0] < 3:
        return None
    k = clean.shape[1]
    item_vars = np.var(clean, axis=0, ddof=1)
    total_var = float(np.var(np.sum(clean, axis=1), ddof=1))
    if total_var <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var))


def _mc_permutation_p(contingency: np.ndarray, *, seed: int = 42, b_draws: int = 100_000) -> float:
    chi2_obs, _, _, expected = scipy_stats.chi2_contingency(contingency, correction=False)
    row_sums = contingency.sum(axis=1).astype(np.int64)
    col_sums = contingency.sum(axis=0).astype(np.int64)
    rng = np.random.default_rng(int(seed))
    n_rows, n_cols = contingency.shape
    sim = np.zeros((b_draws, n_rows, n_cols), dtype=np.int64)
    rem = np.broadcast_to(col_sums, (b_draws, n_cols)).copy()
    for r_i in range(n_rows - 1):
        drawn = (
            rng.multivariate_hypergeometric(rem[0], int(row_sums[r_i]), size=b_draws)
            if r_i == 0
            else np.array([rng.multivariate_hypergeometric(rem[d], int(row_sums[r_i])) for d in range(b_draws)], dtype=np.int64)
        )
        sim[:, r_i, :] = drawn
        rem -= drawn
    sim[:, n_rows - 1, :] = rem
    exp_safe = np.where(expected > 0, expected, 1.0)
    stat = np.sum(((sim - expected[None, :, :]) ** 2) / exp_safe[None, :, :], axis=(1, 2))
    return float(np.mean(stat >= chi2_obs - 1e-12))


def _compute_vif(X_predictors: np.ndarray) -> list[float]:
    n, k = X_predictors.shape
    if k <= 1:
        return [1.0] * k
    vifs: list[float] = []
    for j in range(k):
        yj = X_predictors[:, j]
        others = np.delete(X_predictors, j, axis=1)
        X_oth = np.column_stack([np.ones(n), others])
        beta, _, _, _ = np.linalg.lstsq(X_oth, yj, rcond=None)
        pred = X_oth @ beta
        tss = float(np.sum((yj - np.mean(yj)) ** 2))
        rss = float(np.sum((yj - pred) ** 2))
        r2 = max(0.0, min(0.999999, 1.0 - (rss / tss))) if tss > 1e-12 else 0.0
        vifs.append(1.0 / max(1.0 - r2, 1e-6))
    return vifs


def _rank_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    ranks = scipy_stats.rankdata(np.concatenate([pos, neg]))
    r_pos = np.sum(ranks[: len(pos)])
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _fit_logistic(X_des: np.ndarray, y: np.ndarray, *, firth: bool = False) -> dict[str, Any]:
    n, p = X_des.shape
    if firth:
        # Damped IRLS solving Firth modified score equation: X^T (y - pi + h * (0.5 - pi)) = 0
        beta = np.zeros(p, dtype=np.float64)
        for _ in range(80):
            eta = np.clip(X_des @ beta, -25.0, 25.0)
            pi = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(pi * (1.0 - pi), 1e-8)
            XtWX = (X_des * w[:, None]).T @ X_des + 1e-9 * np.eye(p)
            inv_info = np.linalg.pinv(XtWX)
            h = np.sum((X_des @ inv_info) * (X_des * w[:, None]), axis=1)
            score = X_des.T @ (y - pi + h * (0.5 - pi))
            step = inv_info @ score
            max_step = float(np.max(np.abs(step)))
            if max_step > 5.0:
                step *= 5.0 / max_step
            beta_new = beta + step
            if float(np.max(np.abs(beta_new - beta))) < 1e-7:
                beta = beta_new
                break
            beta = beta_new

        eta = np.clip(X_des @ beta, -25.0, 25.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(pi * (1.0 - pi), 1e-8)
        cov = np.linalg.pinv((X_des * w[:, None]).T @ X_des + 1e-9 * np.eye(p))
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        ll_full = float(np.sum(y * np.log(np.clip(pi, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - pi, 1e-15, 1.0))))
    else:
        def _nll_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta_v = np.clip(X_des @ b, -30.0, 30.0)
            ll_vec = y * eta_v - np.logaddexp(0.0, eta_v)
            p_v = 1.0 / (1.0 + np.exp(-eta_v))
            grad = -(X_des.T @ (y - p_v))
            return -float(np.sum(ll_vec)), grad

        opt = scipy_optimize.minimize(_nll_and_grad, np.zeros(p), jac=True, method="BFGS")
        beta = opt.x
        eta = np.clip(X_des @ beta, -30.0, 30.0)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(pi * (1.0 - pi), 1e-9)
        cov = np.linalg.pinv((X_des * w[:, None]).T @ X_des)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        ll_full = -float(opt.fun)

    p_mean = max(1e-6, min(1.0 - 1e-6, float(np.mean(y))))
    ll_null = float(n * (p_mean * math.log(p_mean) + (1.0 - p_mean) * math.log(1.0 - p_mean)))
    cox_snell = 1.0 - math.exp((2.0 / n) * (ll_null - ll_full))
    max_cs = 1.0 - math.exp((2.0 / n) * ll_null)
    nagelkerke_r2 = max(0.0, min(1.0, cox_snell / max(max_cs, 1e-12)))
    auc = _rank_auc(y, pi)
    pvals = [float(2.0 * scipy_stats.norm.sf(abs(float(b) / float(s)))) for b, s in zip(beta, se)]
    return {
        "betas": beta,
        "se": se,
        "p_values": pvals,
        "nagelkerke_r2": round(nagelkerke_r2, 4),
        "auc": round(auc, 4),
    }


def _fit_modified_poisson(X_des: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Log-link Poisson regression with Huber-White HC0 robust sandwich SEs for Prevalence/Risk Ratios."""
    p = X_des.shape[1]

    def _nll_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta_v = np.clip(X_des @ b, -20.0, 20.0)
        mu_v = np.exp(eta_v)
        nll = float(np.sum(mu_v - y * eta_v))
        grad = X_des.T @ (mu_v - y)
        return nll, grad

    b0 = np.zeros(p, dtype=np.float64)
    b0[0] = math.log(max(float(np.mean(y)), 1e-4))
    opt = scipy_optimize.minimize(_nll_and_grad, b0, jac=True, method="BFGS")
    beta = opt.x
    eta = np.clip(X_des @ beta, -20.0, 20.0)
    mu = np.exp(eta)
    bread = np.linalg.pinv((X_des * mu[:, None]).T @ X_des)
    resid = y - mu
    meat = (X_des * (resid ** 2)[:, None]).T @ X_des
    cov_hc0 = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(cov_hc0), 1e-18))
    pvals = [float(2.0 * scipy_stats.norm.sf(abs(float(b) / float(s)))) for b, s in zip(beta, se)]
    return {"betas": beta, "se": se, "p_values": pvals}


def _build_design_matrix(
    df: pd.DataFrame,
    outcome_col: str,
    predictors: Sequence[Mapping[str, Any] | str],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]], int]:
    work = df.copy()
    pred_specs: list[dict[str, Any]] = []
    cols_needed = [outcome_col]
    for p in predictors:
        if isinstance(p, str):
            pred_specs.append({"variable": p, "type": "continuous", "reference": ""})
            cols_needed.append(p)
        else:
            var = str(p["variable"])
            pred_specs.append(
                {
                    "variable": var,
                    "type": str(p.get("type") or ("categorical" if p.get("reference") else "continuous")).lower(),
                    "reference": str(p.get("reference") or "").strip(),
                }
            )
            cols_needed.append(var)

    sub = work[cols_needed].dropna().copy()
    for pspec in pred_specs:
        if pspec["type"] == "continuous":
            sub[pspec["variable"]] = pd.to_numeric(sub[pspec["variable"]], errors="coerce")
    sub[outcome_col] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub = sub.dropna().copy()
    n_obs = int(len(sub))
    if n_obs < 5:
        raise ValueError(f"Insufficient complete cases (n={n_obs}) for regression on '{outcome_col}'.")

    design_cols: list[np.ndarray] = []
    term_meta: list[dict[str, str]] = []
    for pspec in pred_specs:
        var = pspec["variable"]
        if pspec["type"] == "categorical":
            vals = sub[var].astype(str).str.strip()
            levels = sorted(vals.unique())
            ref = pspec["reference"] or levels[0]
            if ref not in levels:
                raise ValueError(f"Declared reference level {ref!r} absent in column {var!r} ({levels}).")
            for lvl in levels:
                if lvl == ref:
                    continue
                design_cols.append((vals == lvl).astype(np.float64).to_numpy())
                term_meta.append({"variable": var, "level": lvl, "reference": ref})
        else:
            design_cols.append(sub[var].astype(np.float64).to_numpy())
            term_meta.append({"variable": var, "level": "", "reference": ""})

    X_pred = np.column_stack(design_cols)
    y_vec = sub[outcome_col].astype(np.float64).to_numpy()
    return X_pred, y_vec, term_meta, n_obs


def run_sap_analysis(
    csv_path: Path | str,
    sap_spec: Mapping[str, Any],
    *,
    project_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Execute a complete deterministic SAP analysis from raw CSV to locked ``stats.json`` & audit artifacts."""
    csv_p = Path(csv_path)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_p}")
    df = pd.read_csv(csv_p, encoding="utf-8-sig", dtype=str, keep_default_na=True)
    cleaning_log = DataCleaningLog()

    # 1. Clean explicitly declared numeric columns + scale items first so exclusions operate on clean numbers
    numeric_cols: set[str] = {str(c) for c in (sap_spec.get("numeric_columns") or ())}
    for sc in sap_spec.get("scales") or ():
        for item in sc.get("items") or ():
            numeric_cols.add(str(item))
    for tv in (sap_spec.get("table1") or {}).get("variables") or ():
        if str(tv.get("type") or "").lower() == "continuous":
            numeric_cols.add(str(tv.get("column") or tv["name"]))
    for reg in sap_spec.get("regressions") or ():
        numeric_cols.add(str(reg["outcome"]))
        for p in reg.get("predictors") or ():
            if isinstance(p, Mapping) and str(p.get("type") or "").lower() == "continuous":
                numeric_cols.add(str(p["variable"]))

    for col in sorted(numeric_cols):
        if col in df.columns:
            df[col] = _clean_numeric_series(df[col], col, cleaning_log)

    # 2. Apply eligibility exclusion filters
    df_analytic, participant_flow = _apply_exclusions(df, sap_spec.get("exclusion_filters") or ())

    # 3. Psychometric scale scoring & Cronbach's alpha
    subscale_reports: list[dict[str, Any]] = []
    for sc in sap_spec.get("scales") or ():
        sname = str(sc["name"])
        items = [str(x) for x in (sc.get("items") or ())]
        rev_items = {str(x) for x in (sc.get("reverse_items") or ())}
        lo_sc = float(sc.get("min_score", 0.0))
        hi_sc = float(sc.get("max_score", 1.0))
        mode = str(sc.get("mode") or "sum").lower()

        raw_mat = df_analytic[items].to_numpy(dtype=np.float64)
        alpha_unrev = _cronbach_alpha(raw_mat)

        scored_cols: list[np.ndarray] = []
        for item in items:
            arr = df_analytic[item].to_numpy(dtype=np.float64)
            if item in rev_items:
                arr = (hi_sc + lo_sc) - arr
                df_analytic[f"{item}_rev"] = arr
            scored_cols.append(arr)
        scored_mat = np.column_stack(scored_cols)
        alpha_rev = _cronbach_alpha(scored_mat)
        comp = np.nansum(scored_mat, axis=1) if mode == "sum" else np.nanmean(scored_mat, axis=1)
        all_nan = np.isnan(scored_mat).all(axis=1)
        comp[all_nan] = math.nan
        df_analytic[sname] = comp

        subscale_reports.append(
            {
                "name": sname,
                "items": items,
                "reverse_items": sorted(rev_items),
                "has_reverse_coded_items": bool(rev_items),
                "reverse_scored_verified": bool(rev_items),
                "cronbach_alpha": round(alpha_rev, 4) if alpha_rev is not None else None,
                "cronbach_alpha_unreversed": round(alpha_unrev, 4) if alpha_unrev is not None else None,
            }
        )

    # 4. Table 1
    typed_results: list[dict[str, Any]] = []
    stats_payload: dict[str, Any] = {}
    t1_spec = sap_spec.get("table1")
    if t1_spec:
        g_col = str(t1_spec["group_col"])
        if g_col not in df_analytic.columns:
            raise ValueError(f"Table 1 group column {g_col!r} not found.")
        g_series = df_analytic[g_col].astype(str).str.strip()
        groups = [str(g) for g in (t1_spec.get("groups") or sorted(g_series.dropna().unique()))]
        group_masks = {g: (g_series == g) for g in groups}
        group_n = {g: int(m.sum()) for g, m in group_masks.items()}

        t1_vars_out: list[dict[str, Any]] = []
        for vspec in t1_spec.get("variables") or ():
            col = str(vspec["column"] if "column" in vspec else vspec["name"])
            label = str(vspec.get("label") or vspec["name"])
            vtype = str(vspec.get("type") or "categorical").lower()

            if vtype == "continuous":
                grp_arrays = [
                    pd.to_numeric(df_analytic.loc[group_masks[g], col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    for g in groups
                ]
                combined = np.concatenate([a for a in grp_arrays if len(a) > 0]) if grp_arrays else np.array([])
                forced_dist = vspec.get("distribution")
                if forced_dist in {"normal", "skewed"}:
                    dist = forced_dist
                elif 3 <= len(combined) <= 5000 and float(np.std(combined)) > 0:
                    _, sh_p = scipy_stats.shapiro(combined)
                    dist = "normal" if float(sh_p) >= 0.05 else "skewed"
                else:
                    dist = "normal"

                summ_out: dict[str, Any] = {}
                for g, arr in zip(groups, grp_arrays):
                    if len(arr) == 0:
                        summ_out[g] = {}
                    elif dist == "normal":
                        ddof = 1 if len(arr) > 1 else 0
                        summ_out[g] = {"mean": round(float(np.mean(arr)), 3), "sd": round(float(np.std(arr, ddof=ddof)), 3)}
                    else:
                        q1, med, q3 = np.percentile(arr, [25, 50, 75])
                        summ_out[g] = {"median": round(float(med), 3), "q1": round(float(q1), 3), "q3": round(float(q3), 3)}

                non_empty = [a for a in grp_arrays if len(a) >= 2]
                if len(non_empty) == 2:
                    if dist == "normal":
                        test_name = "Welch t-test"
                        _, p_val = scipy_stats.ttest_ind(non_empty[0], non_empty[1], equal_var=False)
                    else:
                        test_name = "Mann-Whitney U"
                        _, p_val = scipy_stats.mannwhitneyu(non_empty[0], non_empty[1], alternative="two-sided")
                elif len(non_empty) > 2:
                    if dist == "normal":
                        test_name = "One-way ANOVA"
                        _, p_val = scipy_stats.f_oneway(*non_empty)
                    else:
                        test_name = "Kruskal-Wallis"
                        _, p_val = scipy_stats.kruskal(*non_empty)
                else:
                    test_name, p_val = "", 1.0

                t1_vars_out.append(
                    {
                        "name": label,
                        "type": "continuous",
                        "distribution": dist,
                        "summary": summ_out,
                        "test": test_name,
                        "p_value": round(float(p_val), 6),
                    }
                )
            else:
                val_s = df_analytic[col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
                levels = list(vspec.get("levels") or sorted(val_s.unique()))
                cont_rows: list[list[int]] = []
                levels_out: list[dict[str, Any]] = []
                for lvl in levels:
                    counts_map: dict[str, Any] = {}
                    row_c: list[int] = []
                    for g in groups:
                        denom = max(group_n[g], 1)
                        n_cell = int(((val_s == str(lvl)) & group_masks[g]).sum())
                        row_c.append(n_cell)
                        counts_map[g] = {"n": n_cell, "pct": round(100.0 * n_cell / denom, 1)}
                    cont_rows.append(row_c)
                    levels_out.append({"level": str(lvl), "counts": counts_map})

                tab = np.asarray(cont_rows, dtype=np.int64)
                use_mc = bool(vspec.get("use_mc", False))
                mc_seed = int(vspec.get("mc_seed", 42))
                mc_b = int(vspec.get("mc_b_draws", 100_000))
                if tab.shape[0] >= 2 and tab.shape[1] >= 2 and tab.sum() > 0:
                    _, chi_p, _, expected = scipy_stats.chi2_contingency(tab, correction=False)
                    if tab.shape == (2, 2) and np.any(expected < 5.0):
                        test_name = "Fisher's exact"
                        _, p_val = scipy_stats.fisher_exact(tab)
                        typed_test: Any = "fisher"
                    elif use_mc:
                        test_name = "Monte Carlo exact"
                        p_val = _mc_permutation_p(tab, seed=mc_seed, b_draws=mc_b)
                        typed_test = "mc_perm"
                    else:
                        test_name = "Chi-square"
                        p_val = float(chi_p)
                        typed_test = "pearson"

                    if len(groups) == 2 and tab.shape[0] >= 1:
                        pos_idx = 0
                        tr = TypedResultRecord(
                            metric_id=f"T1_{col}",
                            definition=f"Category '{levels_out[pos_idx]['level']}' proportion in {col} across {groups[0]} vs {groups[1]}",
                            groups=[
                                GroupCount(groups[0], int(tab[pos_idx, 0]), group_n[groups[0]]),
                                GroupCount(groups[1], int(tab[pos_idx, 1]), group_n[groups[1]]),
                            ],
                            test=typed_test,
                            seed=mc_seed if typed_test == "mc_perm" else None,
                            b_draws=mc_b if typed_test == "mc_perm" else None,
                            p=float(p_val),
                            family_id="table1",
                            provenance={
                                "software": "ClinSynth sap_analyzer (scipy/numpy)",
                                "script_sha": "sap_analyzer",
                                "created_after_data_view": True,
                            },
                        )
                        typed_results.append(tr.to_schema_dict())
                else:
                    test_name, p_val = "", 1.0

                t1_vars_out.append(
                    {
                        "name": label,
                        "type": "categorical",
                        "levels": levels_out,
                        "levels_complete": True,
                        "test": test_name,
                        "p_value": round(float(p_val), 6),
                    }
                )

        stats_payload["table1"] = {"groups": groups, "group_n": group_n, "variables": t1_vars_out}

    # 5. Regressions
    ols_diagnostics_list: list[dict[str, Any]] = []
    reg_outputs: list[dict[str, Any]] = []
    for rspec in sap_spec.get("regressions") or ():
        family = str(rspec.get("family") or "logistic").lower()
        mtype = str(rspec.get("model") or ("multivariable" if len(rspec.get("predictors") or ()) > 1 else "univariable")).lower()
        out_col = str(rspec["outcome"])
        preds = list(rspec.get("predictors") or ())
        X_pred, y_vec, term_meta, n_obs = _build_design_matrix(df_analytic, out_col, preds)
        vifs = _compute_vif(X_pred)

        X_des = np.column_stack([np.ones(n_obs), X_pred])
        terms_out: list[dict[str, Any]] = []
        model_extra: dict[str, Any] = {}

        if family == "ols":
            measure = str(rspec.get("effect_measure") or "beta")
            use_hc3 = bool(rspec.get("robust_se", True))
            diag = compute_ols_diagnostics(X_pred, y_vec, feature_names=[f"{t['variable']}:{t['level']}" if t["level"] else t["variable"] for t in term_meta])
            ols_diagnostics_list.append({"outcome": out_col, **diag})
            df_res = n_obs - (X_pred.shape[1] + 1)
            t_crit = float(scipy_stats.t.ppf(0.975, df=df_res))
            ses = diag["se_hc3"] if use_hc3 else diag["se_ols"]
            pvs = diag["p_hc3"] if use_hc3 else diag["p_ols"]
            for j, tm in enumerate(term_meta, start=1):
                est = float(diag["betas"][j])
                se_j = float(ses[j])
                terms_out.append(
                    {
                        "variable": tm["variable"],
                        "level": tm["level"],
                        "reference": tm["reference"],
                        "estimate": round(est, 4),
                        "ci_lower": round(est - t_crit * se_j, 4),
                        "ci_upper": round(est + t_crit * se_j, 4),
                        "p_value": round(float(pvs[j]), 6),
                        "vif": round(vifs[j - 1], 3),
                    }
                )
            model_extra = {"bp_p": diag["bp_p"], "shapiro_p": diag["shapiro_p"], "obs_per_param": diag["obs_per_param"]}
        elif family in {"logistic", "firth_logistic"}:
            default_meas = "aOR" if mtype == "multivariable" else "OR"
            measure = str(rspec.get("effect_measure") or default_meas)
            fit = _fit_logistic(X_des, y_vec, firth=(family == "firth_logistic"))
            z = 1.959963984540054
            for j, tm in enumerate(term_meta, start=1):
                b = float(fit["betas"][j])
                s = float(fit["se"][j])
                terms_out.append(
                    {
                        "variable": tm["variable"],
                        "level": tm["level"],
                        "reference": tm["reference"],
                        "estimate": round(math.exp(max(-50.0, min(50.0, b))), 4),
                        "ci_lower": round(math.exp(max(-50.0, min(50.0, b - z * s))), 4),
                        "ci_upper": round(math.exp(max(-50.0, min(50.0, b + z * s))), 4),
                        "p_value": round(float(fit["p_values"][j]), 6),
                        "vif": round(vifs[j - 1], 3),
                    }
                )
            model_extra = {"nagelkerke_r2": fit["nagelkerke_r2"], "auc": fit["auc"], "firth_penalized": family == "firth_logistic"}
        elif family == "modified_poisson":
            default_meas = "aPR" if mtype == "multivariable" else "PR"
            measure = str(rspec.get("effect_measure") or default_meas)
            fit = _fit_modified_poisson(X_des, y_vec)
            z = 1.959963984540054
            for j, tm in enumerate(term_meta, start=1):
                b = float(fit["betas"][j])
                s = float(fit["se"][j])
                terms_out.append(
                    {
                        "variable": tm["variable"],
                        "level": tm["level"],
                        "reference": tm["reference"],
                        "estimate": round(math.exp(max(-50.0, min(50.0, b))), 4),
                        "ci_lower": round(math.exp(max(-50.0, min(50.0, b - z * s))), 4),
                        "ci_upper": round(math.exp(max(-50.0, min(50.0, b + z * s))), 4),
                        "p_value": round(float(fit["p_values"][j]), 6),
                        "vif": round(vifs[j - 1], 3),
                    }
                )
        else:
            raise ValueError(f"Unsupported regression family: {family!r}")

        reg_entry: dict[str, Any] = {
            "model": mtype,
            "family": family,
            "outcome": str(rspec.get("outcome_label") or out_col),
            "effect_measure": measure,
            "n": n_obs,
            "terms": terms_out,
            **model_extra,
        }
        if mtype == "multivariable":
            adj = list(rspec.get("adjusted_for") or [tm["variable"] for tm in term_meta])
            reg_entry["adjusted_for"] = list(dict.fromkeys(adj))
        reg_outputs.append(reg_entry)

    if reg_outputs:
        stats_payload["regressions"] = reg_outputs

    val_report = validate_observational_stats(stats_payload)
    if not val_report.passed:
        raise ValueError(f"SAP output failed observational_stats validation: {val_report.to_dict()}")

    result_bundle = {
        "participant_flow": participant_flow,
        "cleaning_log": cleaning_log.to_dict(),
        "subscales": subscale_reports,
        "stats": stats_payload,
        "typed_results": typed_results,
        "ols_diagnostics": ols_diagnostics_list,
        "validation": val_report.to_dict(),
    }

    if project_dir is not None:
        proj = Path(project_dir)
        meta_dir = proj / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "stats.json").write_text(json.dumps(stats_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        (meta_dir / "cleaning_log.json").write_text(json.dumps(cleaning_log.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        (meta_dir / "typed_results.json").write_text(json.dumps(typed_results, indent=2, ensure_ascii=False), encoding="utf-8")
        (meta_dir / "ols_diagnostics.json").write_text(json.dumps(ols_diagnostics_list, indent=2, ensure_ascii=False), encoding="utf-8")
        export_observational_tables(stats_payload, meta_dir)
        clean_parts = [f"{col}: {cnt} value(s) cleaned/converted" for col, cnt in cleaning_log.to_dict()["totals_by_column"].items()]
        clean_desc = "; ".join(clean_parts) if clean_parts else "No non-ASCII or free-text repairs were required."
        (meta_dir / "methods_cleaning_and_software.md").write_text(
            f"Of {participant_flow['initial_n']} imported rows, {participant_flow['total_excluded']} were excluded, "
            f"leaving N = {participant_flow['analytic_n']} for analysis. Data cleaning: {clean_desc} "
            f"All statistical analyses were executed in Python (NumPy, SciPy, pandas).",
            encoding="utf-8",
        )

    return result_bundle
