"""Publication-ready Risk-of-Bias plots (``robvis`` / Cochrane ``ROB2_IRPG_beta_v9`` parity).

Renders high-resolution (300-DPI ``.png``) and vector (``.svg``) figures for both
**Cochrane RoB 2.0** (5 domains + Overall) and **ROBINS-I V2** (6 domains + Overall):
- Traffic-light dot matrices (`+` Low / Low-except-uncontrolled, `!` Some concerns /
  Moderate, `-` High / Serious, `x` Critical, `—` Skipped).
- Weighted and unweighted 100% stacked horizontal summary bar charts.
- Automatic splitting of ITT vs Per-Protocol (RoB 2) and Variant A vs Variant B
  (ROBINS-I V2) figures into ``projects/<study>/outputs/figures/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from meddraft_ai.appraisal.inspect_sr import (
    INSPECT_SR_DOMAINS,
    InspectSRStudyResult,
    resolve_inspect_sr_judgement,
)
from meddraft_ai.appraisal.rob2 import (
    ROB2_DOMAINS,
    RoB2Result,
    compute_rob2_weighted_summary,
)
from meddraft_ai.appraisal.robins_i import (
    ROBINS_I_V2_DOMAINS,
    ROBINS_I_V2_LOW_CONFOUNDING,
    ROBINS_I_V2_SKIPPED,
    RobinsIResult,
    compute_robins_i_weighted_summary,
)


# (facecolor_hex, symbol, text_color)
_DOT_STYLES: dict[str, tuple[str, str, str]] = {
    "Low": ("#2E9E47", "+", "black"),
    ROBINS_I_V2_LOW_CONFOUNDING: ("#2E9E47", "+", "black"),
    "No concerns": ("#2E9E47", "+", "black"),
    "Some concerns": ("#F2C94C", "!", "black"),
    "Moderate": ("#F2C94C", "!", "black"),
    "High": ("#D64545", "-", "black"),
    "Serious": ("#D64545", "-", "black"),
    "Serious concerns": ("#D64545", "-", "black"),
    "Critical": ("#7F0000", "x", "white"),
    ROBINS_I_V2_SKIPPED: ("#9E9E9E", "—", "black"),
    "Not assessed (early termination)": ("#9E9E9E", "—", "black"),
    "No information": ("#B0BEC5", "?", "black"),
}

_ROB2_BAR_LABELS: dict[str, str] = {
    "D1_randomization": "Randomization process",
    "D2_deviations": "Deviations from intended interventions",
    "D3_missing_data": "Missing outcome data",
    "D4_measurement": "Measurement of the outcome",
    "D5_reported_result": "Selection of the reported result",
    "Overall": "Overall bias",
}

_ROBINS_V2_BAR_LABELS: dict[str, str] = {
    "D1_confounding": "Bias due to confounding",
    "D2_classification": "Classification of interventions",
    "D3_selection": "Selection of participants",
    "D4_missing_data": "Bias due to missing data",
    "D5_measurement": "Measurement of the outcome",
    "D6_reported_result": "Selection of the reported result",
    "Overall": "Overall bias",
}


def _coerce_results(
    results: Sequence[Any],
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"],
) -> list[Any]:
    if tool == "rob2":
        return [r if isinstance(r, RoB2Result) else RoB2Result.model_validate(r) for r in results]
    if tool in {"inspect-sr", "inspect_sr"}:
        return [r if isinstance(r, InspectSRStudyResult) else InspectSRStudyResult.model_validate(r) for r in results]
    return [r if isinstance(r, RobinsIResult) else RobinsIResult.model_validate(r) for r in results]


def _save_figure(fig: Any, out_path: Path | str) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fmt = out.suffix.lstrip(".").lower() or "png"
    save_kw: dict[str, Any] = {"bbox_inches": "tight"}
    if fmt != "svg":
        save_kw["dpi"] = 300
    fig.savefig(out, format=fmt, **save_kw)
    plt.close(fig)
    return out


def plot_inspect_sr_traffic_light(
    results: Sequence[Any],
    *,
    out_path: Path | str,
    title: Optional[str] = None,
) -> Path:
    """Render an INSPECT-SR v1.1.2 traffic-light matrix across D1-D4 and Overall Trustworthiness."""
    typed = _coerce_results(results, "inspect-sr")
    if not typed:
        raise ValueError("Cannot render inspect-sr traffic-light plot from empty results.")

    col_headers = ["D1", "D2", "D3", "D4", "Overall"]
    n_rows = len(typed)
    fig_w = max(8.5, 4.0 + 0.85 * len(col_headers))
    fig_h = max(3.0, 0.52 * n_rows + 1.9)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(-3.8, len(col_headers) + 0.6)
    ax.set_ylim(-1.1, n_rows + 0.9)
    ax.axis("off")

    for j, hdr in enumerate(col_headers):
        ax.text(j + 0.5, n_rows + 0.3, hdr, ha="center", va="center", fontweight="bold", fontsize=10, color="#111111")

    for i, rec in enumerate(reversed(typed)):
        y = i + 0.45
        label = rec.study_id[:35] + "..." if len(rec.study_id) > 38 else rec.study_id
        ax.text(-3.7, y, label, ha="left", va="center", fontsize=8.8, color="#111111")
        ax.plot([-3.75, len(col_headers) + 0.25], [y - 0.5, y - 0.5], color="#ECECEC", lw=0.6, zorder=0)

        row_vals = [
            str(rec.domains[dk].judgement) if dk in rec.domains else "Unclear"
            for dk in INSPECT_SR_DOMAINS
        ]
        row_vals.append(resolve_inspect_sr_judgement(rec))
        for j, val in enumerate(row_vals):
            if val in _DOT_STYLES:
                hx, sym, tc = _DOT_STYLES[val]
                circ = patches.Circle((j + 0.5, y), radius=0.28, facecolor=hx, edgecolor="white", lw=1.1, zorder=2)
                ax.add_patch(circ)
                ax.text(j + 0.5, y, sym, ha="center", va="center", fontweight="bold", fontsize=10.5, color=tc, zorder=3)

    legend_items = [
        ("#2E9E47", "+", "black", "No concerns"),
        ("#F2C94C", "!", "black", "Some concerns"),
        ("#D64545", "-", "black", "Serious concerns"),
        ("#9E9E9E", "—", "black", "Early-terminated"),
    ]
    start_x = -2.2
    step_x = (len(col_headers) + 2.4) / len(legend_items)
    for k, (hx, sym, tc, lbl) in enumerate(legend_items):
        lx = start_x + k * step_x
        ax.add_patch(patches.Circle((lx, -0.55), radius=0.16, facecolor=hx, edgecolor="white", lw=0.8))
        ax.text(lx, -0.55, sym, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(lx + 0.25, -0.55, lbl, ha="left", va="center", fontsize=8.2, color="#222222")

    ax.set_title(title or "INSPECT-SR v1.1.2 Trustworthiness Traffic-Light Plot", fontsize=11, fontweight="bold", pad=10)
    return _save_figure(fig, out_path)


def plot_traffic_light(
    results: Sequence[Any],
    *,
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"] = "rob2",
    out_path: Path | str,
    title: Optional[str] = None,
) -> Path:
    """Render a traffic-light dot matrix figure for RoB 2, ROBINS-I V2, or INSPECT-SR."""
    if tool in {"inspect-sr", "inspect_sr"}:
        return plot_inspect_sr_traffic_light(results, out_path=out_path, title=title)
    typed = _coerce_results(results, tool)
    if not typed:
        raise ValueError(f"Cannot render {tool} traffic-light plot from empty results.")

    is_rob2 = tool == "rob2"
    dom_keys = list(ROB2_DOMAINS if is_rob2 else ROBINS_I_V2_DOMAINS)
    col_headers = [f"D{i + 1}" for i in range(len(dom_keys))] + ["Overall"]

    n_rows = len(typed)
    fig_w = max(8.5, 4.0 + 0.85 * len(col_headers))
    fig_h = max(3.0, 0.52 * n_rows + 1.9)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

    ax.set_xlim(-3.8, len(col_headers) + 0.6)
    ax.set_ylim(-1.1, n_rows + 0.9)
    ax.axis("off")

    for j, hdr in enumerate(col_headers):
        ax.text(
            j + 0.5,
            n_rows + 0.3,
            hdr,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=10,
            color="#111111",
        )

    for i, rec in enumerate(reversed(typed)):
        y = i + 0.45
        label = f"{rec.study_id} ({rec.outcome})" if rec.outcome else rec.study_id
        if len(label) > 38:
            label = label[:35] + "..."
        ax.text(-3.7, y, label, ha="left", va="center", fontsize=8.8, color="#111111")

        # Subtle horizontal divider line for readability
        ax.plot([-3.75, len(col_headers) + 0.25], [y - 0.5, y - 0.5], color="#ECECEC", lw=0.6, zorder=0)

        row_vals: list[str] = []
        for dk in dom_keys:
            d_obj = rec.domains.get(dk)
            row_vals.append(str(d_obj.assessor_judgement or d_obj.rating) if d_obj else "")
        row_vals.append(str(rec.assessor_overall or rec.overall_rating))

        for j, val in enumerate(row_vals):
            if val in _DOT_STYLES:
                hex_col, sym, txt_col = _DOT_STYLES[val]
                circ = patches.Circle(
                    (j + 0.5, y),
                    radius=0.28,
                    facecolor=hex_col,
                    edgecolor="white",
                    lw=1.1,
                    zorder=2,
                )
                ax.add_patch(circ)
                ax.text(
                    j + 0.5,
                    y,
                    sym,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    fontsize=10.5,
                    color=txt_col,
                    zorder=3,
                )

    # Bottom Legend
    if is_rob2:
        legend_items = [
            ("#2E9E47", "+", "black", "Low risk"),
            ("#F2C94C", "!", "black", "Some concerns"),
            ("#D64545", "-", "black", "High risk"),
        ]
    else:
        legend_items = [
            ("#2E9E47", "+", "black", "Low / Low (unconf.)"),
            ("#F2C94C", "!", "black", "Moderate"),
            ("#D64545", "-", "black", "Serious"),
            ("#7F0000", "x", "white", "Critical"),
            ("#9E9E9E", "—", "black", "Skipped"),
        ]

    start_x = -2.2
    step_x = (len(col_headers) + 2.4) / max(1, len(legend_items))
    for k, (hx, sym, tc, lbl) in enumerate(legend_items):
        lx = start_x + k * step_x
        c_leg = patches.Circle((lx, -0.55), radius=0.16, facecolor=hx, edgecolor="white", lw=0.8)
        ax.add_patch(c_leg)
        ax.text(lx, -0.55, sym, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(lx + 0.25, -0.55, lbl, ha="left", va="center", fontsize=8.2, color="#222222")

    default_title = "RoB 2.0 Traffic-Light Plot" if is_rob2 else "ROBINS-I V2 Traffic-Light Plot"
    ax.set_title(title or default_title, fontsize=11, fontweight="bold", pad=10)
    return _save_figure(fig, out_path)


_INSPECT_BAR_LABELS: dict[str, str] = {
    "D1_post_publication": "D1: Post-publication notices",
    "D2_conduct_governance": "D2: Conduct, governance & transparency",
    "D3_text_figures": "D3: Text & figures",
    "D4_results": "D4: Results in the study",
    "Overall": "Overall trustworthiness",
}


def plot_summary_bars(
    results: Sequence[Any],
    *,
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"] = "rob2",
    weighted: bool = True,
    out_path: Path | str,
    title: Optional[str] = None,
) -> Path:
    """Render weighted or unweighted 100% stacked horizontal summary bar charts."""
    typed = _coerce_results(results, tool)
    if not typed:
        raise ValueError(f"Cannot render {tool} summary bar chart from empty results.")

    is_rob2 = tool == "rob2"
    is_insp = tool in {"inspect-sr", "inspect_sr"}
    if not weighted and not is_insp:
        typed = [r.model_copy(update={"weight": 1.0}) for r in typed]

    if is_rob2:
        stats = compute_rob2_weighted_summary(typed)
        dom_order = ["Overall", *reversed(ROB2_DOMAINS)]
        labels = [
            "Overall bias" if d == "Overall" else _ROB2_BAR_LABELS[d]
            for d in dom_order
        ]
        series = [
            ("Low risk", "#2E9E47", [stats[d]["Low"] for d in dom_order]),
            ("Some concerns", "#F2C94C", [stats[d]["Some concerns"] for d in dom_order]),
            ("High risk", "#D64545", [stats[d]["High"] for d in dom_order]),
        ]
    elif is_insp:
        dom_order = ["Overall", *reversed(INSPECT_SR_DOMAINS)]
        labels = [_INSPECT_BAR_LABELS[d] for d in dom_order]
        cats = ("No concerns", "Some concerns", "Serious concerns", "Not assessed (early termination)")
        pcts: dict[str, dict[str, float]] = {}
        n_tot = max(1, len(typed))
        for col in dom_order:
            cnt = {c: 0 for c in cats}
            for rec in typed:
                if col == "Overall":
                    v = resolve_inspect_sr_judgement(rec)
                else:
                    v = str(rec.domains[col].judgement) if col in rec.domains else "Some concerns"
                if v in cnt:
                    cnt[v] += 1
                else:
                    cnt["Some concerns"] += 1
            pcts[col] = {c: round(100.0 * cnt[c] / n_tot, 1) for c in cats}
        series = [
            ("No concerns", "#2E9E47", [pcts[d]["No concerns"] for d in dom_order]),
            ("Some concerns", "#F2C94C", [pcts[d]["Some concerns"] for d in dom_order]),
            ("Serious concerns", "#D64545", [pcts[d]["Serious concerns"] for d in dom_order]),
            ("Early-terminated", "#9E9E9E", [pcts[d]["Not assessed (early termination)"] for d in dom_order]),
        ]
    else:
        stats = compute_robins_i_weighted_summary(typed)
        dom_order = ["Overall", *reversed(ROBINS_I_V2_DOMAINS)]
        labels = [
            "Overall bias" if d == "Overall" else _ROBINS_V2_BAR_LABELS[d]
            for d in dom_order
        ]
        series = [
            ("Low / Low (unconf.)", "#2E9E47", [stats[d]["Low"] for d in dom_order]),
            ("Moderate", "#F2C94C", [stats[d]["Moderate"] for d in dom_order]),
            ("Serious", "#D64545", [stats[d]["Serious"] for d in dom_order]),
            ("Critical", "#7F0000", [stats[d]["Critical"] for d in dom_order]),
            ("No information", "#B0BEC5", [stats[d]["No information"] for d in dom_order]),
        ]

    fig_h = max(3.6, 0.58 * len(dom_order) + 1.4)
    fig, ax = plt.subplots(figsize=(9.2, fig_h), dpi=300)
    y_pos = list(range(len(dom_order)))
    left_acc = [0.0] * len(dom_order)

    for leg_lbl, color_hex, vals in series:
        if any(v > 0 for v in vals) or leg_lbl in {"Low risk", "Some concerns", "High risk", "No concerns", "Serious concerns", "Low / Low (unconf.)", "Moderate", "Serious", "Critical"}:
            ax.barh(y_pos, vals, left=left_acc, height=0.62, color=color_hex, edgecolor="white", linewidth=0.7, label=leg_lbl)
        left_acc = [a + b for a, b in zip(left_acc, vals)]

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 100)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(
        "Percentage of trials (%)" if is_insp else ("Weighted percentage of results (%)" if weighted else "Unweighted percentage of results (%)"),
        fontsize=9.5,
    )
    prefix = "Weighted" if weighted else "Unweighted"
    default_title = (
        "INSPECT-SR v1.1.2 Summary"
        if is_insp
        else (f"{prefix} RoB 2.0 Summary" if is_rob2 else f"{prefix} ROBINS-I V2 Summary")
    )
    ax.set_title(title or default_title, fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=min(5, len(series)), frameon=False, fontsize=8.5)
    return _save_figure(fig, out_path)


def export_appraisal_figures(
    results: Sequence[Any],
    *,
    tool: Literal["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"] = "rob2",
    figures_dir: Path | str,
) -> dict[str, Path]:
    """Generate split ITT/PP (or Variant A/B) or INSPECT-SR Traffic-Light & Summary PNG + SVG plots."""
    typed = _coerce_results(results, tool)
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    if not typed:
        return generated

    if tool in {"inspect-sr", "inspect_sr"}:
        for ext in ("png", "svg"):
            generated[f"inspect_sr_traffic_light_{ext}"] = plot_inspect_sr_traffic_light(
                typed,
                out_path=out_dir / f"inspect_sr_traffic_light.{ext}",
            )
            generated[f"inspect_sr_summary_{ext}"] = plot_summary_bars(
                typed,
                tool="inspect-sr",
                weighted=False,
                out_path=out_dir / f"inspect_sr_summary.{ext}",
            )
        return generated

    if tool == "rob2":
        subsets = [
            ("itt", "Intention-to-Treat (ITT)", [r for r in typed if r.effect_of_interest == "assignment"]),
            ("pp", "Per-Protocol (PP)", [r for r in typed if r.effect_of_interest == "adhering"]),
        ]
        tool_slug = "rob2"
        tool_disp = "RoB 2.0"
    else:
        subsets = [
            ("variant_a", "Variant A (ITT)", [r for r in typed if r.variant == "A"]),
            ("variant_b", "Variant B (Per-Protocol)", [r for r in typed if r.variant == "B"]),
        ]
        tool_slug = "robins_i"
        tool_disp = "ROBINS-I V2"

    for key, label, sub in subsets:
        if not sub:
            continue
        for ext in ("png", "svg"):
            tl_p = out_dir / f"{tool_slug}_{key}_traffic_light.{ext}"
            generated[f"{key}_traffic_light_{ext}"] = plot_traffic_light(
                sub,
                tool=tool,
                out_path=tl_p,
                title=f"{tool_disp} Traffic-Light — {label}",
            )
            ws_p = out_dir / f"{tool_slug}_{key}_weighted_summary.{ext}"
            generated[f"{key}_weighted_summary_{ext}"] = plot_summary_bars(
                sub,
                tool=tool,
                weighted=True,
                out_path=ws_p,
                title=f"{tool_disp} Weighted Summary — {label}",
            )
            us_p = out_dir / f"{tool_slug}_{key}_unweighted_summary.{ext}"
            generated[f"{key}_unweighted_summary_{ext}"] = plot_summary_bars(
                sub,
                tool=tool,
                weighted=False,
                out_path=us_p,
                title=f"{tool_disp} Unweighted Summary — {label}",
            )

    return generated
