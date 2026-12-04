"""Publication-grade GRADE Summary & Decision-Threshold Plots (300-DPI PNG + SVG).

Renders headless Matplotlib figures for GRADE Book 2026 & Cochrane SoF reporting:
1. GRADE Evidence & Domain Matrix Plot (outcomes x 5 downgrades + upgrading + Overall Certainty).
2. Absolute Effect vs. Decision Threshold Plot (horizontal forest panels over shaded
   Trivial / Small / Moderate / Large symmetrical benefit & harm bands).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from meddraft_ai.synthesis.grade_engine import GRADEOutcomeProfile


_CERT_COLORS: dict[str, tuple[str, str]] = {
    "High": ("#2E9E47", "white"),
    "Moderate": ("#8BC34A", "black"),
    "Low": ("#F2C94C", "black"),
    "Very Low": ("#D64545", "white"),
}

_DOMAIN_CELL_COLORS: dict[int, tuple[str, str]] = {
    0: ("#E2EFDA", "#1E5631"),
    -1: ("#FFF2CC", "#7F6000"),
    -2: ("#FCE4D6", "#9C0006"),
    -3: ("#C00000", "#FFFFFF"),
    1: ("#DDEBF7", "#1F4E78"),
    2: ("#BDD7EE", "#1F4E78"),
}


def _coerce_profiles(profiles: Sequence[GRADEOutcomeProfile | dict[str, Any]]) -> list[GRADEOutcomeProfile]:
    return [
        p if isinstance(p, GRADEOutcomeProfile) else GRADEOutcomeProfile.model_validate(p)
        for p in profiles
    ]


def _save_fig(fig: Any, out_path: Path | str) -> Path:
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


def plot_grade_evidence_matrix(
    profiles: Sequence[GRADEOutcomeProfile | dict[str, Any]],
    out_path: Path | str,
    *,
    title: Optional[str] = None,
) -> Path:
    """Render GRADE Evidence & Domain Matrix across outcomes and all 5+3+Overall columns."""
    typed = _coerce_profiles(profiles)
    if not typed:
        raise ValueError("Cannot render GRADE Evidence Matrix from empty profiles.")

    cols = ["RoB", "Incons.", "Indir.", "Imprec.", "Pub Bias", "Upgrade", "Certainty"]
    n_rows = len(typed)
    fig_w = 11.2
    fig_h = max(3.4, 0.58 * n_rows + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

    ax.set_xlim(-4.6, len(cols) + 0.4)
    ax.set_ylim(-0.6, n_rows + 0.8)
    ax.axis("off")

    for j, col in enumerate(cols):
        ax.text(j + 0.5, n_rows + 0.25, col, ha="center", va="center", fontweight="bold", fontsize=9.5, color="#002D64")

    for r_idx, prof in enumerate(reversed(typed)):
        y = r_idx + 0.45
        lbl = prof.outcome if len(prof.outcome) <= 36 else prof.outcome[:33] + "..."
        ax.text(-4.5, y, f"{lbl}\n(k={prof.num_studies}, N={prof.total_participants})", ha="left", va="center", fontsize=8.3, color="#111111")

        down_keys = ["risk_of_bias", "inconsistency", "indirectness", "imprecision", "publication_bias"]
        for j, dk in enumerate(down_keys):
            dj = prof.downgrades[dk]
            adj = int(dj.adjustment)
            bg, fg = _DOMAIN_CELL_COLORS.get(adj, ("#F3F4F6", "#111111"))
            rect = patches.FancyBboxPatch(
                (j + 0.08, y - 0.34),
                0.84,
                0.68,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=bg,
                edgecolor="#D1D5DB",
                linewidth=0.8,
            )
            ax.add_patch(rect)
            cell_txt = "None (0)" if dk == "inconsistency" and dj.rating == "None" else (f"{adj:+d}" if adj != 0 else "0")
            ax.text(j + 0.5, y, cell_txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=fg)

        up_sum = sum(u.adjustment for u in prof.upgrades.values())
        ubg, ufg = _DOMAIN_CELL_COLORS.get(min(2, up_sum), ("#F3F4F6", "#111111"))
        u_rect = patches.FancyBboxPatch((5.08, y - 0.34), 0.84, 0.68, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=ubg, edgecolor="#D1D5DB", linewidth=0.8)
        ax.add_patch(u_rect)
        ax.text(5.5, y, f"+{up_sum}" if up_sum > 0 else "0", ha="center", va="center", fontsize=8.5, fontweight="bold", color=ufg)

        cbg, cfg = _CERT_COLORS.get(prof.certainty, ("#B0BEC5", "black"))
        c_rect = patches.FancyBboxPatch((6.05, y - 0.34), 0.90, 0.68, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=cbg, edgecolor="white", linewidth=1.0)
        ax.add_patch(c_rect)
        ax.text(6.5, y, prof.certainty, ha="center", va="center", fontsize=8.5, fontweight="bold", color=cfg)

    ax.set_title(title or "GRADE Evidence Profile & Certainty Matrix", fontsize=11.5, fontweight="bold", color="#002D64", pad=10)
    return _save_fig(fig, out_path)


def plot_grade_effect_thresholds(
    profiles: Sequence[GRADEOutcomeProfile | dict[str, Any]],
    out_path: Path | str,
    *,
    title: Optional[str] = None,
) -> Path:
    """Render horizontal absolute-effect intervals overlaid on shaded GRADE Guidance 42 thresholds."""
    typed = _coerce_profiles(profiles)
    plottable: list[tuple[GRADEOutcomeProfile, float, float, float]] = []
    for p in typed:
        if p.absolute_effects and p.absolute_effects[0].get("ard") is not None:
            ae = p.absolute_effects[0]
            pt = float(ae["ard"]) * 1000.0
            lo = float(ae.get("ard_ci_lower") if ae.get("ard_ci_lower") is not None else ae["ard"]) * 1000.0
            hi = float(ae.get("ard_ci_upper") if ae.get("ard_ci_upper") is not None else ae["ard"]) * 1000.0
            plottable.append((p, pt, lo, hi))
        elif p.effect_measure.upper() in {"MD", "RD"} and p.effect_estimate is not None:
            pt = float(p.effect_estimate)
            lo = float(p.ci_lower if p.ci_lower is not None else pt)
            hi = float(p.ci_upper if p.ci_upper is not None else pt)
            plottable.append((p, pt, lo, hi))

    if not plottable:
        # Render informative empty placeholder cleanly if only narrative outcomes exist
        fig, ax = plt.subplots(figsize=(8.0, 2.8), dpi=300)
        ax.text(0.5, 0.5, "No quantitative absolute effects available to plot against decision thresholds.", ha="center", va="center", fontsize=10)
        ax.axis("off")
        return _save_fig(fig, out_path)

    n = len(plottable)
    fig, axes = plt.subplots(n, 1, figsize=(9.4, max(3.0, 1.55 * n + 0.8)), dpi=300, squeeze=False)

    for idx, (prof, pt, lo, hi) in enumerate(plottable):
        ax = axes[idx, 0]
        t = prof.decision_thresholds
        scale = 1000.0 if (prof.absolute_effects and prof.absolute_effects[0].get("ard") is not None) else 1.0
        unit_lbl = "per 1,000" if scale == 1000.0 else "units"

        if t is not None:
            ts = t.trivial_small * scale
            sm = t.small_moderate * scale
            ml = t.moderate_large * scale
            max_x = max(abs(lo), abs(hi), ml * 1.25, 1.0)
            ax.axvspan(-ts, ts, color="#F3F4F6", alpha=0.9, label="Trivial" if idx == 0 else None)
            ax.axvspan(-sm, -ts, color="#E2EFDA", alpha=0.85, label="Small benefit/harm" if idx == 0 else None)
            ax.axvspan(ts, sm, color="#FCE4D6", alpha=0.65)
            ax.axvspan(-ml, -sm, color="#C6EFCE", alpha=0.8, label="Moderate" if idx == 0 else None)
            ax.axvspan(sm, ml, color="#F8CBAD", alpha=0.65)
            ax.axvspan(-max_x, -ml, color="#A9D08E", alpha=0.75, label="Large" if idx == 0 else None)
            ax.axvspan(ml, max_x, color="#F4B084", alpha=0.75)
        else:
            max_x = max(abs(lo), abs(hi), 1.0) * 1.2

        ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.0)
        ax.errorbar([pt], [0.5], xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o", color="#002D64", ecolor="#002D64", elinewidth=2.0, capsize=4, markersize=6, zorder=4)
        ax.set_xlim(-max_x, max_x)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{prof.outcome} ({prof.certainty}) — {pt:+.1f} [{lo:+.1f}, {hi:+.1f}] {unit_lbl}", loc="left", fontsize=9.5, fontweight="bold", color="#002D64")
        if idx == n - 1:
            ax.set_xlabel(f"Absolute Difference ({unit_lbl}; 0 = No Difference)", fontsize=9)

    fig.suptitle(title or "Absolute Effects vs. GRADE Decision Thresholds", fontsize=11.5, fontweight="bold", color="#002D64", y=1.01)
    return _save_fig(fig, out_path)


def export_grade_figures(
    profiles: Sequence[GRADEOutcomeProfile | dict[str, Any]],
    *,
    figures_dir: Path | str,
) -> dict[str, Path]:
    """Generate both 300-DPI ``.png`` and ``.svg`` GRADE plots in ``figures_dir``."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    for ext in ("png", "svg"):
        generated[f"grade_evidence_matrix_{ext}"] = plot_grade_evidence_matrix(
            profiles, out_dir / f"grade_evidence_matrix.{ext}"
        )
        generated[f"grade_effect_thresholds_{ext}"] = plot_grade_effect_thresholds(
            profiles, out_dir / f"grade_effect_thresholds.{ext}"
        )
    return generated
