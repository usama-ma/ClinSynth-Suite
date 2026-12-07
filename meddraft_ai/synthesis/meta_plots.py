"""Publication-grade Forest and Funnel plots (300-DPI PNG / SVG) for ``meta_pooling``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from meddraft_ai.synthesis.meta_pooling import PooledMetaResult

_RATIO_MEASURES = {"OR", "RR", "HR"}


def _coerce_meta_result(res: PooledMetaResult | Mapping[str, Any]) -> PooledMetaResult:
    return res if isinstance(res, PooledMetaResult) else PooledMetaResult.model_validate(res)


def _save_figure(fig: Any, out_path: Path | str) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fmt = out.suffix.lstrip(".").lower() or "png"
    kw: dict[str, Any] = {"bbox_inches": "tight"}
    if fmt != "svg":
        kw["dpi"] = 300
    fig.savefig(out, format=fmt, **kw)
    plt.close(fig)
    return out


def plot_forest(
    result: PooledMetaResult | Mapping[str, Any],
    out_path: Path | str,
    *,
    show_prediction_interval: bool = True,
    title: Optional[str] = None,
) -> Path:
    """Render a classic study-level forest plot with pooled diamond, weights, and heterogeneity footer."""
    r = _coerce_meta_result(result)
    is_ratio = r.effect_measure in _RATIO_MEASURES
    null_w = 0.0

    # Working-scale values for symmetric plotting
    study_y = [s.yi for s in r.studies]
    study_lo = [math.log(s.ci_lower) if is_ratio else s.ci_lower for s in r.studies]
    study_hi = [math.log(s.ci_upper) if is_ratio else s.ci_upper for s in r.studies]
    pool_y = math.log(r.effect_estimate) if is_ratio else r.effect_estimate
    pool_lo = math.log(r.ci_lower) if is_ratio else r.ci_lower
    pool_hi = math.log(r.ci_upper) if is_ratio else r.ci_upper

    all_x = study_lo + study_hi + [pool_lo, pool_hi, null_w]
    if show_prediction_interval and r.pi_lower is not None and r.pi_upper is not None:
        pi_lo_w = math.log(r.pi_lower) if is_ratio else r.pi_lower
        pi_hi_w = math.log(r.pi_upper) if is_ratio else r.pi_upper
        all_x.extend([pi_lo_w, pi_hi_w])
    else:
        pi_lo_w, pi_hi_w = None, None

    xmin, xmax = min(all_x), max(all_x)
    span = max(xmax - xmin, 0.5)
    plot_left = xmin - 0.15 * span
    plot_right = xmax + 0.15 * span

    n_studies = len(r.studies)
    fig_h = max(3.6, 0.48 * (n_studies + 3) + 1.4)
    fig, ax = plt.subplots(figsize=(10.5, fig_h), dpi=300)

    y_positions = list(range(n_studies, 0, -1))
    for ypos, st, sy, slo, shi in zip(y_positions, r.studies, study_y, study_lo, study_hi):
        ax.plot([slo, shi], [ypos, ypos], color="#2C3E50", lw=1.4)
        ms = 5.0 + 0.12 * st.weight_pct
        ax.plot(sy, ypos, marker="s", markersize=min(12.0, ms), color="#1F4E78")

    # Pooled diamond at y = 0
    diamond_y = 0.0
    if pi_lo_w is not None and pi_hi_w is not None:
        ax.plot([pi_lo_w, pi_hi_w], [diamond_y, diamond_y], color="#D64545", lw=1.6, ls="--", zorder=2)
    dx = [pool_lo, pool_y, pool_hi, pool_y]
    dy = [diamond_y, diamond_y + 0.28, diamond_y, diamond_y - 0.28]
    ax.fill(dx, dy, color="#0B5394", edgecolor="#073763", zorder=3)

    ax.axvline(null_w, color="#666666", lw=1.0, ls=":")
    ax.set_xlim(plot_left - 0.55 * span, plot_right + 0.72 * span)
    ax.set_ylim(-0.9, n_studies + 0.9)

    # Left labels (study_id) & right labels (effect [95% CI] | Wt%)
    left_x = plot_left - 0.50 * span
    right_x = plot_right + 0.08 * span
    for ypos, st in zip(y_positions, r.studies):
        ax.text(left_x, ypos, st.study_id, va="center", ha="left", fontsize=8.5, color="#111111")
        ax.text(
            right_x,
            ypos,
            f"{st.effect:.2f} [{st.ci_lower:.2f}, {st.ci_upper:.2f}] ({st.weight_pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#111111",
        )

    ax.text(left_x, diamond_y, f"Pooled ({r.model.upper()} {r.tau2_estimator.upper()})", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax.text(
        right_x,
        diamond_y,
        f"{r.effect_estimate:.2f} [{r.ci_lower:.2f}, {r.ci_upper:.2f}] (100%)",
        va="center",
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color="#0B5394",
    )

    ax.set_yticks([])
    xticks = [plot_left, null_w, plot_right]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{(math.exp(x) if is_ratio else x):.2f}" for x in xticks], fontsize=8.5)
    ax.set_xlabel(f"{r.effect_measure} ({'log scale' if is_ratio else 'linear scale'})", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.set_title(title or f"Forest Plot: {r.outcome} (N = {r.total_participants})", fontsize=11, fontweight="bold", pad=10)
    footer = f"I² = {r.i2_percent:.1f}%, τ² = {r.tau2:.4f}, Q = {r.q_stat:.2f} (p = {r.p_value:.4g})"
    if r.pi_lower is not None and r.pi_upper is not None:
        footer += f" | 95% PI [{r.pi_lower:.2f}, {r.pi_upper:.2f}]"
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8.0, color="#444444")

    return _save_figure(fig, out_path)


def plot_funnel(
    result: PooledMetaResult | Mapping[str, Any],
    out_path: Path | str,
    *,
    title: Optional[str] = None,
) -> Path:
    """Render an inverted-SE funnel plot with pseudo-95% confidence bounds and Egger p-value."""
    r = _coerce_meta_result(result)
    is_ratio = r.effect_measure in _RATIO_MEASURES
    pool_w = math.log(r.effect_estimate) if is_ratio else r.effect_estimate

    xs = [s.yi for s in r.studies]
    ses = [s.sei for s in r.studies]
    max_se = max(ses) * 1.15 if ses else 1.0

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=300)
    ax.scatter(xs, ses, color="#1F4E78", s=38, alpha=0.88, edgecolors="white", linewidth=0.6, zorder=3)
    ax.axvline(pool_w, color="#0B5394", lw=1.3, zorder=2)

    se_grid = [0.0, max_se]
    ax.plot([pool_w - 1.96 * s for s in se_grid], se_grid, color="#666666", lw=1.0, ls="--")
    ax.plot([pool_w + 1.96 * s for s in se_grid], se_grid, color="#666666", lw=1.0, ls="--")

    ax.invert_yaxis()
    ax.set_xlabel(f"{'log(' + r.effect_measure + ')' if is_ratio else r.effect_measure}", fontsize=9.5)
    ax.set_ylabel("Standard Error", fontsize=9.5)
    sub = f" (Egger p = {r.egger_p_value:.3f})" if r.egger_p_value is not None else ""
    ax.set_title(title or f"Funnel Plot: {r.outcome}{sub}", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return _save_figure(fig, out_path)
