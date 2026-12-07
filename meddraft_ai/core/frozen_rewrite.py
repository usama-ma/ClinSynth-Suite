"""Frozen-block protection & drift-guarded prose rewriting (Stage 4.5 / Phase 6).

Protects Markdown tables, fenced code/math blocks, and References/Bibliography
sections from LLM proofreading or humanization mutations by replacing them with
inert HTML comment sentinels prior to rewriting, restoring them verbatim afterward,
and auditing entity / P-value / table-block drift via ``safe_ops``.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

from meddraft_ai.core.safe_ops import (
    EntityDriftReport,
    diff_entities_and_pvalues,
)
from meddraft_ai.validation.document_forensics import diff_markdown_tables

_FENCED_CODE_RE = re.compile(r"(^```[^\n]*\n[\s\S]*?\n```[ \t]*$|^~~~[^\n]*\n[\s\S]*?\n~~~[ \t]*$)", re.MULTILINE)
_DISPLAY_MATH_RE = re.compile(r"(^\$\$[\s\S]*?\$\$[ \t]*$)", re.MULTILINE)
_SENTINEL_FMT = "<!-- CLINSYNTH_FROZEN_{idx:04d}_{kind} -->"


def _find_table_block_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """Return 0-based [start, end) line index ranges for Markdown pipe tables."""
    ranges: list[tuple[int, int]] = []
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i].rstrip("\r\n")
        if line.lstrip().startswith("|") and line.count("|") >= 2:
            # Check for standard pipe table header + separator row
            if i + 1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1].rstrip("\r\n")):
                j = i + 2
                while j < n and lines[j].lstrip().startswith("|") and lines[j].count("|") >= 2:
                    j += 1
                ranges.append((i, j))
                i = j
                continue
        i += 1
    return ranges


def _find_reference_section_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """Return 0-based [start, end) line index ranges for References / Bibliography sections."""
    ranges: list[tuple[int, int]] = []
    heading_re = re.compile(
        r"^\s*(#{1,6})\s+(?:References?|Bibliography|Literature\s+Cited)\b.*$",
        re.IGNORECASE,
    )
    any_heading_re = re.compile(r"^\s*(#{1,6})\s+\S+")
    n = len(lines)
    i = 0
    while i < n:
        m = heading_re.match(lines[i].rstrip("\r\n"))
        if m:
            level = len(m.group(1))
            j = i + 1
            while j < n:
                hm = any_heading_re.match(lines[j].rstrip("\r\n"))
                if hm and len(hm.group(1)) <= level:
                    break
                j += 1
            ranges.append((i, j))
            i = j
            continue
        i += 1
    return ranges


def freeze_non_prose_blocks(markdown_text: str) -> tuple[str, dict[str, str]]:
    """Replace fenced code, display math, References sections, and Markdown tables with sentinels.

    Returns ``(frozen_text, sentinel_map)``. When no non-prose blocks exist, returns the
    exact original ``markdown_text`` and an empty dict so prose-only spy inputs stay unchanged.
    """
    text = markdown_text or ""
    if not text:
        return text, {}

    counter = 0
    sentinel_map: dict[str, str] = {}

    def _next_sentinel(kind: str, payload: str) -> str:
        nonlocal counter
        counter += 1
        token = _SENTINEL_FMT.format(idx=counter, kind=kind)
        sentinel_map[token] = payload
        return token

    # Pass 1: Fenced code blocks & $$ display math (prevents pipes inside code from triggering table matching)
    working = _FENCED_CODE_RE.sub(lambda m: _next_sentinel("CODE", m.group(0)), text)
    working = _DISPLAY_MATH_RE.sub(lambda m: _next_sentinel("MATH", m.group(0)), working)

    # Pass 2: Reference sections (line-oriented)
    lines = working.splitlines(keepends=True)
    ref_ranges = _find_reference_section_ranges(lines)
    if ref_ranges:
        rebuilt: list[str] = []
        cursor = 0
        for start, end in ref_ranges:
            rebuilt.extend(lines[cursor:start])
            payload = "".join(lines[start:end])
            trailing_nl = "\n" if payload.endswith("\n") else ""
            rebuilt.append(_next_sentinel("REFS", payload.rstrip("\r\n")) + trailing_nl)
            cursor = end
        rebuilt.extend(lines[cursor:])
        lines = rebuilt

    # Pass 3: Markdown pipe tables
    tbl_ranges = _find_table_block_ranges(lines)
    if tbl_ranges:
        rebuilt_tbl: list[str] = []
        cursor = 0
        for start, end in tbl_ranges:
            rebuilt_tbl.extend(lines[cursor:start])
            payload = "".join(lines[start:end])
            trailing_nl = "\n" if payload.endswith("\n") else ""
            rebuilt_tbl.append(_next_sentinel("TABLE", payload.rstrip("\r\n")) + trailing_nl)
            cursor = end
        rebuilt_tbl.extend(lines[cursor:])
        lines = rebuilt_tbl

    if not sentinel_map:
        return text, {}
    return "".join(lines), sentinel_map


def restore_non_prose_blocks(
    polished_text: str,
    frozen_map: Mapping[str, str],
    *,
    strict: bool = True,
) -> str:
    """Restore frozen sentinels verbatim in ``polished_text``.

    When ``strict=True`` (default), raises ``ValueError`` if any sentinel was dropped
    or duplicated by a rewriter.
    """
    text = polished_text or ""
    if not frozen_map:
        return text

    missing = [tok for tok in frozen_map if tok not in text]
    if missing and strict:
        raise ValueError(
            f"Missing frozen block sentinel(s) after prose rewrite: {', '.join(missing)}"
        )

    restored = text
    for token, payload in frozen_map.items():
        if token in restored:
            count = restored.count(token)
            if count != 1 and strict:
                raise ValueError(
                    f"Expected exactly 1 occurrence of frozen sentinel '{token}', found {count}."
                )
            restored = restored.replace(token, payload, 1)
    return restored


def safe_polish_markdown(
    draft_text: str,
    rewrite_fn: Callable[[str], str],
    *,
    rollback_on_drift: bool = False,
    extra_entity_patterns: Sequence[str] = (),
) -> dict[str, Any]:
    """Rewrite ``draft_text`` with frozen non-prose blocks and entity/P-value drift audit.

    Returns a dictionary containing:
    - ``final_text``: restored polished text, or original ``draft_text`` when rolled back
    - ``restored_text``: post-rewrite text prior to rollback
    - ``rolled_back``: bool
    - ``rollback_reason``: str
    - ``frozen_count``: int
    - ``missing_sentinels``: list[str]
    - ``entity_drift``: ``EntityDriftReport.to_dict()``
    - ``table_diff``: dict from ``diff_markdown_tables``
    """
    baseline = draft_text or ""
    frozen_input, frozen_map = freeze_non_prose_blocks(baseline)
    raw_rewritten = rewrite_fn(frozen_input)

    missing_sentinels = [tok for tok in frozen_map if tok not in (raw_rewritten or "")]
    restored = restore_non_prose_blocks(raw_rewritten, frozen_map, strict=False)
    if missing_sentinels:
        # Preserve lost non-prose payloads by appending only if non-empty and missing
        restored_parts = [restored.rstrip()]
        for tok in missing_sentinels:
            restored_parts.append(frozen_map[tok])
        restored = "\n\n".join(p for p in restored_parts if p) + ("\n" if baseline.endswith("\n") else "")

    drift_report: EntityDriftReport = diff_entities_and_pvalues(
        baseline,
        restored,
        extra_entity_patterns=extra_entity_patterns,
    )
    table_diff = diff_markdown_tables(baseline, restored)

    reasons: list[str] = []
    if missing_sentinels:
        reasons.append(f"Dropped {len(missing_sentinels)} frozen sentinel(s): {', '.join(missing_sentinels)}")
    if drift_report.verdict == "FAIL":
        reasons.append(
            "Entity/P-value drift detected "
            f"(lost_entities={drift_report.lost_entities}, spurious_entities={drift_report.spurious_entities}, "
            f"lost_pvalues={drift_report.lost_pvalues}, spurious_pvalues={drift_report.spurious_pvalues})"
        )
    if table_diff.get("verdict") == "FAIL":
        reasons.append(f"Markdown table block drift detected ({table_diff.get('findings', [])[:2]})")

    rolled_back = False
    rollback_reason = ""
    final_text = restored
    if rollback_on_drift and reasons:
        rolled_back = True
        rollback_reason = "; ".join(reasons)
        final_text = baseline

    return {
        "final_text": final_text,
        "restored_text": restored,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "frozen_count": len(frozen_map),
        "missing_sentinels": missing_sentinels,
        "entity_drift": drift_report.to_dict(),
        "table_diff": table_diff,
        "drift_detected": bool(reasons),
    }


__all__ = [
    "freeze_non_prose_blocks",
    "restore_non_prose_blocks",
    "safe_polish_markdown",
]
