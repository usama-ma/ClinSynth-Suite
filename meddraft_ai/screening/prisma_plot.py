"""Publication-grade PRISMA 2020, PRISMA-ScR, and PRIOR Flow Diagram Plotter.

Renders multi-stage identification, screening, eligibility, and included boxes with
arrow connections at 300 DPI PNG and vector SVG without interactive GUI backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from meddraft_ai.screening.db import ScreeningDB
from meddraft_ai.screening.prisma_exporter import FRAMEWORK_LABELS, compute_prisma_stats


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#1F3B63",
    fontsize: float = 8.5,
    fontweight: str = "normal",
    text_color: str = "#111827",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=0.8",
        linewidth=1.1,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=text_color,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#1F3B63",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        linewidth=1.15,
        color=color,
        zorder=2,
    )
    ax.add_patch(arr)


def render_prisma_flow_diagram(
    stats_or_db: ScreeningDB | Mapping[str, Any],
    output_path: Path | str,
    *,
    framework: str = "prisma2020",
    formats: Sequence[str] = ("png", "svg"),
    title: str | None = None,
    strict: bool = False,
) -> list[Path]:
    """Render a vector/300-DPI PRISMA 2020 / PRISMA-ScR / PRIOR flow diagram.

    Args:
        stats_or_db: Either a ``ScreeningDB`` instance or stats dictionary matching
            ``compute_prisma_stats()``.
        output_path: Destination file path (stem used when emitting multiple formats).
        framework: ``"prisma2020"``, ``"prisma_scr"``, or ``"prior"``.
        formats: Sequence of output formats, e.g. ``("png", "svg")``.
        title: Optional custom figure title.
        strict: Passed to ``compute_prisma_stats`` when given a ``ScreeningDB``.
    """
    fw_key = (framework or "prisma2020").strip().lower().replace("-", "_")
    if fw_key not in FRAMEWORK_LABELS:
        raise ValueError(
            f"Unsupported framework {framework!r}. Expected one of {sorted(FRAMEWORK_LABELS)}."
        )
    labels = FRAMEWORK_LABELS[fw_key]

    if isinstance(stats_or_db, ScreeningDB):
        stats = dict(compute_prisma_stats(stats_or_db, strict=strict))
    elif isinstance(stats_or_db, Mapping):
        stats = dict(stats_or_db)
    else:
        raise TypeError("stats_or_db must be a ScreeningDB instance or mapping of PRISMA counts.")

    id_db = int(stats.get("identified_databases", 0) or 0)
    id_reg = int(stats.get("identified_registers", 0) or 0)
    id_oth = int(stats.get("identified_other", 0) or 0)
    id_tot = int(stats.get("identified_total", id_db + id_reg + id_oth) or 0)
    dup_rem = int(stats.get("duplicates_removed", 0) or 0)
    screened = int(stats.get("records_screened", max(id_tot - dup_rem, 0)) or 0)
    excl_ta = int(stats.get("records_excluded_ta", 0) or 0)
    sought = int(stats.get("reports_sought", 0) or 0)
    not_ret = int(stats.get("reports_not_retrieved", 0) or 0)
    assessed = int(stats.get("reports_assessed", max(sought - not_ret, 0)) or 0)
    excl_ft = int(stats.get("reports_excluded_ft", 0) or 0)
    included = int(stats.get("studies_included", 0) or 0)
    nct_links = int(stats.get("nct_cross_links", 0) or 0)
    reasons_map = dict(stats.get("ft_exclusion_reasons") or {})

    fig, ax = plt.subplots(figsize=(10.5, 11.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    fig_title = title or f"{labels['framework_name']} Flow Diagram"
    ax.text(
        50,
        97.2,
        fig_title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
    )

    # Left-side phase bars
    _draw_box(ax, 2.5, 79.0, 7.5, 14.0, "I\nd\ne\nn\nt\ni\nf.", facecolor="#DBEAFE", edgecolor="#1E40AF", fontsize=8.0, fontweight="bold", text_color="#1E3A8A")
    _draw_box(ax, 2.5, 25.0, 7.5, 50.0, "S\nc\nr\ne\ne\nn\ni\nn\ng", facecolor="#E0F2FE", edgecolor="#0369A1", fontsize=8.5, fontweight="bold", text_color="#0C4A6E")
    _draw_box(ax, 2.5, 6.0, 7.5, 15.0, "I\nn\nc\nl.", facecolor="#DCFCE7", edgecolor="#15803D", fontsize=8.0, fontweight="bold", text_color="#14532D")

    # Row 1: Identification
    id_text = (
        f"Records identified from:\n"
        f"• Databases: n = {id_db}\n"
        f"• Registers: n = {id_reg}\n"
        f"• Other sources: n = {id_oth}\n"
        f"(Total identified: n = {id_tot})"
    )
    _draw_box(ax, 13.5, 79.0, 38.0, 14.0, id_text, facecolor="#F8FAFC")

    dup_text = f"Records removed before screening:\n{labels['duplicates_removed']}\n(n = {dup_rem})"
    _draw_box(ax, 58.0, 80.5, 38.0, 11.0, dup_text, facecolor="#FEF3C7", edgecolor="#B45309")
    _draw_arrow(ax, 51.5, 86.0, 58.0, 86.0)

    # Row 2: Records screened -> excluded TA
    scr_text = f"{labels['records_screened']}\n(n = {screened})"
    _draw_box(ax, 13.5, 64.5, 38.0, 10.0, scr_text)
    _draw_arrow(ax, 32.5, 79.0, 32.5, 74.5)

    excl_ta_text = f"{labels['records_excluded_ta']}\n(n = {excl_ta})"
    _draw_box(ax, 58.0, 64.5, 38.0, 10.0, excl_ta_text, facecolor="#FEE2E2", edgecolor="#B91C1C")
    _draw_arrow(ax, 51.5, 69.5, 58.0, 69.5)

    # Row 3: Reports sought -> not retrieved
    sought_text = f"{labels['reports_sought']}\n(n = {sought})"
    _draw_box(ax, 13.5, 50.0, 38.0, 10.0, sought_text)
    _draw_arrow(ax, 32.5, 64.5, 32.5, 60.0)

    not_ret_text = f"{labels['reports_not_retrieved']}\n(n = {not_ret})"
    _draw_box(ax, 58.0, 50.0, 38.0, 10.0, not_ret_text, facecolor="#FEE2E2", edgecolor="#B91C1C")
    _draw_arrow(ax, 51.5, 55.0, 58.0, 55.0)

    # Row 4: Reports assessed -> excluded FT with reasons breakdown
    ass_text = f"{labels['reports_assessed']}\n(n = {assessed})"
    _draw_box(ax, 13.5, 29.0, 38.0, 14.5, ass_text)
    _draw_arrow(ax, 32.5, 50.0, 32.5, 43.5)

    reason_lines = [
        f"• {code}: n = {cnt}"
        for code, cnt in list(reasons_map.items())[:5]
    ]
    if len(reasons_map) > 5:
        reason_lines.append(f"• (+{len(reasons_map) - 5} other reason categories)")
    reason_block = "\n".join(reason_lines) if reason_lines else "• Detailed reasons in audit CSV 04"
    excl_ft_text = f"{labels['reports_excluded_ft']} (n = {excl_ft}):\n{reason_block}"
    _draw_box(
        ax,
        58.0,
        26.5,
        38.0,
        19.5,
        excl_ft_text,
        facecolor="#FEE2E2",
        edgecolor="#B91C1C",
        fontsize=8.0,
    )
    _draw_arrow(ax, 51.5, 36.25, 58.0, 36.25)

    # Row 5: Included studies
    nct_note = f"\nRegistry cross-links: n = {nct_links}" if nct_links else ""
    incl_text = f"{labels['studies_included']}\n(n = {included}){nct_note}"
    _draw_box(
        ax,
        13.5,
        7.5,
        38.0,
        13.5,
        incl_text,
        facecolor="#ECFDF5",
        edgecolor="#047857",
        fontsize=9.2,
        fontweight="bold",
    )
    _draw_arrow(ax, 32.5, 29.0, 32.5, 21.0)

    out_base = Path(output_path)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    req_formats = [str(f).strip().lower().lstrip(".") for f in formats if str(f).strip()]
    if not req_formats:
        req_formats = [out_base.suffix.lstrip(".").lower() or "png"]

    for fmt in req_formats:
        dest = out_base.with_suffix(f".{fmt}")
        save_kw: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if fmt != "svg":
            save_kw["dpi"] = 300
        fig.savefig(dest, format=fmt, **save_kw)
        written.append(dest)

    plt.close(fig)
    return written


__all__ = ["render_prisma_flow_diagram"]
