"""Corrected Covered Area (CCA) primary-study overlap matrix & discordance writer for Umbrella Reviews.

Deterministic Python constructs the primary-study-by-review citation matrix,
computes overall and pairwise Pieper et al. (2014) CCA values:
    CCA = (N - r) / (r * c - r)
and assigns Pieper interpretation bands (``slight``, ``moderate``, ``high``,
``very high``). ``DiscordanceWriter`` routes through ``WRITING_MODEL`` solely
to explain why overlapping reviews reach divergent conclusions.

Exports ``meta/overlap_cca.json``, ``meta/overlap_cca.md``, and
``audit_exports/overlap_matrix.csv``.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path


CCABand = Literal["slight", "moderate", "high", "very high"]


def pieper_cca_band(cca: float) -> CCABand:
    """Classify CCA percentage using Pieper et al. (2014) thresholds."""
    if cca < 0.05:
        return "slight"
    if cca < 0.10:
        return "moderate"
    if cca < 0.15:
        return "high"
    return "very high"


def _canonical_primary_study_key(raw: str) -> str:
    """Normalize author/year/DOI strings to unify identical primary studies across reviews."""
    text = (raw or "").strip().lower()
    if text.startswith("doi:"):
        text = text[4:].strip()
    text = re.sub(r"https?://(?:dx\.)?doi\.org/", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


class ReviewMetadataForCCA(BaseModel):
    """Optional systematic review context for discordance analysis."""

    review_id: str
    citation: str = ""
    search_date: str = ""
    eligibility_criteria: str = ""
    pooling_model: str = ""
    amstar2_rating: str = ""
    robis_rating: str = ""
    conclusion_direction: str = ""
    effect_summary: str = ""
    primary_studies: list[str] = Field(default_factory=list)


class PairwiseCCAResult(BaseModel):
    review_a: str
    review_b: str
    r_unique_union: int
    n_occurrences: int
    shared_studies: int
    cca: float
    cca_percent: float
    band: CCABand


class CCAAnalysisResult(BaseModel):
    review_ids: list[str]
    primary_study_keys: list[str]
    primary_study_labels: dict[str, str]
    matrix: dict[str, dict[str, int]]  # study_key -> {review_id: 0|1}
    c_reviews: int
    r_unique_primary_studies: int
    n_total_occurrences: int
    overall_cca: float
    overall_cca_percent: float
    overall_band: CCABand
    pairwise_cca: list[PairwiseCCAResult] = Field(default_factory=list)
    discordance_narrative: str = ""


def compute_cca_overlap(
    review_to_primary_studies: dict[str, Sequence[str]],
    *,
    normalize_keys: bool = True,
) -> CCAAnalysisResult:
    """Deterministically build the primary-study x review matrix and calculate overall & pairwise CCA."""
    review_ids = sorted(review_to_primary_studies.keys())
    c = len(review_ids)

    labels_by_key: dict[str, str] = {}
    review_sets: dict[str, set[str]] = {}

    for rid in review_ids:
        seen: set[str] = set()
        for raw_study in review_to_primary_studies[rid]:
            raw_clean = str(raw_study).strip()
            if not raw_clean:
                continue
            key = _canonical_primary_study_key(raw_clean) if normalize_keys else raw_clean
            if key not in labels_by_key:
                labels_by_key[key] = raw_clean
            seen.add(key)
        review_sets[rid] = seen

    all_keys = sorted(labels_by_key.keys())
    r = len(all_keys)

    matrix: dict[str, dict[str, int]] = {}
    n_total = 0
    for key in all_keys:
        row: dict[str, int] = {}
        for rid in review_ids:
            present = 1 if key in review_sets[rid] else 0
            row[rid] = present
            n_total += present
        matrix[key] = row

    if c < 2 or r == 0 or (r * c - r) <= 0:
        overall_cca = 0.0
    else:
        overall_cca = max(0.0, min(1.0, (n_total - r) / float(r * c - r)))

    overall_pct = round(overall_cca * 100.0, 2)
    overall_band = pieper_cca_band(overall_cca)

    pairwise: list[PairwiseCCAResult] = []
    for ra, rb in itertools.combinations(review_ids, 2):
        sa, sb = review_sets[ra], review_sets[rb]
        union = sa | sb
        r_pair = len(union)
        n_pair = len(sa) + len(sb)
        shared = len(sa & sb)
        if r_pair == 0:
            pair_cca = 0.0
        else:
            pair_cca = max(0.0, min(1.0, (n_pair - r_pair) / float(2 * r_pair - r_pair)))
        pairwise.append(
            PairwiseCCAResult(
                review_a=ra,
                review_b=rb,
                r_unique_union=r_pair,
                n_occurrences=n_pair,
                shared_studies=shared,
                cca=round(pair_cca, 6),
                cca_percent=round(pair_cca * 100.0, 2),
                band=pieper_cca_band(pair_cca),
            )
        )

    return CCAAnalysisResult(
        review_ids=review_ids,
        primary_study_keys=all_keys,
        primary_study_labels=labels_by_key,
        matrix=matrix,
        c_reviews=c,
        r_unique_primary_studies=r,
        n_total_occurrences=n_total,
        overall_cca=round(overall_cca, 6),
        overall_cca_percent=overall_pct,
        overall_band=overall_band,
        pairwise_cca=pairwise,
    )


class DiscordanceWriter:
    """``WRITING_MODEL`` specialist drafting structured discordance analyses for overlapping reviews."""

    def __init__(self, *, llm_client: Optional[LLMClient] = None) -> None:
        self.llm = llm_client or LLMClient(default_stage="writing")
        prompt_path = resolve_prompt_path("discordance-writer", "SKILL.md")
        if prompt_path and prompt_path.is_file():
            self._system_prompt = prompt_path.read_text(encoding="utf-8-sig")
        else:
            self._system_prompt = (
                "You are an Umbrella Review Discordance Writer routed to WRITING_MODEL.\n"
                "Explain why overlapping systematic reviews reached divergent conclusions using the Jadad decision "
                "framework: compare search cutoff dates, eligibility criteria, statistical pooling models, primary-study "
                "overlap (CCA), and methodological quality (AMSTAR 2 / ROBIS).\n"
                "Do NOT recompute or alter any CCA percentages or AMSTAR 2 ratings provided in the prompt."
            )

    def has_discordance(self, reviews: Sequence[ReviewMetadataForCCA]) -> bool:
        directions = {
            r.conclusion_direction.strip().lower()
            for r in reviews
            if r.conclusion_direction and r.conclusion_direction.strip()
        }
        return len(directions) > 1

    def draft_discordance_explanation(
        self,
        cca_result: CCAAnalysisResult,
        reviews: Sequence[ReviewMetadataForCCA],
    ) -> str:
        review_blocks = []
        for rv in reviews:
            review_blocks.append(
                f"- Review `{rv.review_id}` ({rv.citation or 'no citation'}):\n"
                f"  - Search date: {rv.search_date or 'Not reported'}\n"
                f"  - Eligibility criteria: {rv.eligibility_criteria or 'Not reported'}\n"
                f"  - Pooling model: {rv.pooling_model or 'Not reported'}\n"
                f"  - AMSTAR 2: {rv.amstar2_rating or 'Not appraised'} | ROBIS: {rv.robis_rating or 'Not appraised'}\n"
                f"  - Conclusion direction: {rv.conclusion_direction or 'Not specified'}\n"
                f"  - Effect summary: {rv.effect_summary or 'Not reported'}"
            )
        pair_lines = "\n".join(
            f"- {p.review_a} vs {p.review_b}: shared={p.shared_studies}/{p.r_unique_union}, CCA={p.cca_percent:.2f}% ({p.band})"
            for p in cca_result.pairwise_cca
        )
        user_prompt = (
            f"=== OVERLAP METRICS (LOCKED PYTHON OUTPUT) ===\n"
            f"Overall CCA = {cca_result.overall_cca_percent:.2f}% ({cca_result.overall_band}; "
            f"N={cca_result.n_total_occurrences}, r={cca_result.r_unique_primary_studies}, c={cca_result.c_reviews})\n"
            f"Pairwise CCA:\n{pair_lines or 'None'}\n\n"
            f"=== INCLUDED REVIEWS ===\n" + "\n".join(review_blocks)
            + "\n\nDraft a concise, structured Markdown Discordance Assessment explaining differences in conclusions."
        )
        return self.llm.query(self._system_prompt, user_prompt, stage="writing")


def format_cca_markdown(
    cca_result: CCAAnalysisResult,
    reviews: Sequence[ReviewMetadataForCCA] = (),
) -> str:
    """Render ``meta/overlap_cca.md`` summarizing CCA metrics, pairwise table, and discordance."""
    lines: list[str] = [
        "# Umbrella Review Primary-Study Overlap (CCA) Report",
        "",
        f"- **Included systematic reviews ($c$):** {cca_result.c_reviews}",
        f"- **Unique primary studies ($r$):** {cca_result.r_unique_primary_studies}",
        f"- **Total primary-study occurrences ($N$):** {cca_result.n_total_occurrences}",
        f"- **Overall Corrected Covered Area (CCA):** {cca_result.overall_cca_percent:.2f}% (**{cca_result.overall_band}** overlap; Pieper et al., 2014)",
        "",
        "## Pairwise Review Overlap",
        "",
        "| Review A | Review B | Shared Primary Studies | Union ($r_{pair}$) | Pairwise CCA (%) | Interpretation |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for p in cca_result.pairwise_cca:
        lines.append(
            f"| {p.review_a} | {p.review_b} | {p.shared_studies} | {p.r_unique_union} | {p.cca_percent:.2f}% | {p.band} |"
        )
    if not cca_result.pairwise_cca:
        lines.append("| — | — | 0 | 0 | 0.00% | slight |")

    if reviews:
        lines.extend(["", "## Review Characteristics & Quality", ""])
        lines.append("| Review ID | Search Date | Pooling Model | AMSTAR 2 | ROBIS | Direction |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for rv in reviews:
            lines.append(
                f"| {rv.review_id} | {rv.search_date or '-'} | {rv.pooling_model or '-'} | "
                f"{rv.amstar2_rating or '-'} | {rv.robis_rating or '-'} | {rv.conclusion_direction or '-'} |"
            )

    if cca_result.discordance_narrative:
        lines.extend(["", "## Structured Discordance Analysis", "", cca_result.discordance_narrative.strip()])

    lines.append("")
    return "\n".join(lines)


def export_cca_outputs(
    cca_result: CCAAnalysisResult,
    *,
    meta_json_path: Path | str,
    meta_md_path: Path | str,
    csv_path: Path | str,
    reviews: Sequence[ReviewMetadataForCCA] = (),
) -> tuple[Path, Path, Path]:
    """Export ``meta/overlap_cca.json``, ``meta/overlap_cca.md``, and ``audit_exports/overlap_matrix.csv``."""
    json_out = Path(meta_json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(cca_result.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_out = Path(meta_md_path)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(format_cca_markdown(cca_result, reviews=reviews), encoding="utf-8")

    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["primary_study_key", "primary_study_label", *cca_result.review_ids, "citation_count", "human_verified", "human_override"]
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for key in cca_result.primary_study_keys:
            row_map = cca_result.matrix.get(key, {})
            row: dict[str, Any] = {
                "primary_study_key": key,
                "primary_study_label": cca_result.primary_study_labels.get(key, key),
                "citation_count": sum(row_map.get(rid, 0) for rid in cca_result.review_ids),
                "human_verified": "false",
                "human_override": "",
            }
            for rid in cca_result.review_ids:
                row[rid] = row_map.get(rid, 0)
            writer.writerow(row)

    return json_out, md_out, csv_out
