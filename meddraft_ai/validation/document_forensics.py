"""Phase 5E Guardrails G5, G6, G7, G9, and G10 for document, governance & runtime forensics.

Covers inline range/fraction arithmetic & table block hash/cell diffs & reference section
field diffs & abstract word-count checks (G5), provenance-concept lexicon & analysis
timeline post-hoc detection (G6), third-party import quarantine & ethics/PII governance (G7),
generic bracket placeholder inventory & Arabic-Indic cleaning logs & DOCX pagination/dedup &
SHA-256 artifact registry (G9), and request-coverage matrix, reference retrieval tiers,
sign-off blocker gates, and runtime preflight checks (G10).
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from docx import Document

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text

# ---------------------------------------------------------------------------
# G5: Inline Range/Fraction Audit, Table Diff, Reference Parser & Abstract Count
# ---------------------------------------------------------------------------

_FRACTION_PCT_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)")
_BARE_FRACTION_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
_PCT_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%?\s*(?:[-–—]|\bto\b)\s*(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_STANDALONE_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_HEADING_LINE_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_REFERENCES_SEC_RE = re.compile(r"^(?:References?|Bibliography|Literature\s+Cited)\b", re.IGNORECASE)
_ABSTRACT_SEC_RE = re.compile(r"^(?:Title\s+and\s+)?Abstract\b", re.IGNORECASE)


def audit_inline_ranges_and_fractions(
    text: str,
    *,
    tolerance_pct: float = 0.2,
) -> dict[str, Any]:
    """Verify inline n/N (%) math and check stated min-max % ranges against listed values."""
    norm = normalize_scientific_text(text or "")
    if not norm.strip():
        return {"verdict": "VACUOUS", "passed": True, "checks": 0, "findings": []}

    findings: list[dict[str, Any]] = []
    checks = 0

    for m in _FRACTION_PCT_RE.finditer(norm):
        num, den, rep_pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
        if den <= 0:
            continue
        checks += 1
        true_pct = 100.0 * float(num) / float(den)
        if abs(true_pct - rep_pct) > tolerance_pct:
            findings.append(
                {
                    "code": "INLINE_FRACTION_PCT_MISMATCH",
                    "fraction": f"{num}/{den}",
                    "reported_pct": rep_pct,
                    "computed_pct": round(true_pct, 2),
                    "message": f"Inline percentage {num}/{den} = {true_pct:.1f}%, but {rep_pct}% was stated.",
                }
            )

    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+", norm):
        s = sent.strip()
        if not s:
            continue
        rm = _PCT_RANGE_RE.search(s)
        if not rm:
            continue
        stated_lo = float(rm.group(1))
        stated_hi = float(rm.group(2))
        if stated_lo > stated_hi:
            stated_lo, stated_hi = stated_hi, stated_lo

        # Gather percentages outside the range token span from inline fractions or standalone %
        outside = s[: rm.start()] + " " + s[rm.end() :]
        derived_pcts: list[float] = []
        frac_spans: list[tuple[int, int]] = []
        for fm in _BARE_FRACTION_RE.finditer(outside):
            n_val, d_val = int(fm.group(1)), int(fm.group(2))
            if 0 < n_val <= d_val <= 10000 and d_val >= 2:
                derived_pcts.append(100.0 * float(n_val) / float(d_val))
                frac_spans.append(fm.span())

        for pm in _STANDALONE_PCT_RE.finditer(outside):
            p_val = float(pm.group(1))
            if not derived_pcts or not any(abs(p_val - dp) <= 0.6 for dp in derived_pcts):
                derived_pcts.append(p_val)

        if len(derived_pcts) >= 2:
            checks += 1
            real_lo = min(derived_pcts)
            real_hi = max(derived_pcts)
            if real_lo + tolerance_pct < stated_lo or real_hi - tolerance_pct > stated_hi:
                findings.append(
                    {
                        "code": "INLINE_RANGE_MISMATCH",
                        "stated_range": [stated_lo, stated_hi],
                        "computed_range": [round(real_lo, 1), round(real_hi, 1)],
                        "sentence": s,
                        "message": (
                            f"Stated range {stated_lo:.1f}%–{stated_hi:.1f}% disagrees with listed values "
                            f"spanning {real_lo:.1f}%–{real_hi:.1f}%."
                        ),
                    }
                )

    verdict: TriStateVerdict = "FAIL" if findings else ("VACUOUS" if checks == 0 else "PASS")
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checks": checks,
        "findings": findings,
    }


@dataclass
class TableBlockSnapshot:
    table_index: int
    header_line: str
    sha256: str
    rows: list[list[str]] = field(default_factory=list)


def extract_markdown_table_blocks(text: str) -> list[TableBlockSnapshot]:
    """Parse Markdown pipe-table blocks cleanly with canonical SHA-256 hashes and cell matrices."""
    lines = (text or "").splitlines()
    blocks: list[TableBlockSnapshot] = []
    i = 0
    t_idx = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        raw_block: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            raw_block.append(lines[i].strip())
            i += 1
        if len(raw_block) < 2:
            continue
        t_idx += 1
        canonical = "\n".join(raw_block)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        parsed_rows: list[list[str]] = []
        for row_ln in raw_block:
            if re.fullmatch(r"[\|\s:\-]+", row_ln):
                continue
            cells = [c.strip() for c in row_ln.strip("|").split("|")]
            parsed_rows.append(cells)
        blocks.append(
            TableBlockSnapshot(
                table_index=t_idx,
                header_line=raw_block[0],
                sha256=digest,
                rows=parsed_rows,
            )
        )
    return blocks


def diff_markdown_tables(
    baseline_text: str,
    edited_text: str,
    *,
    claim_byte_identical: bool = False,
    max_unreviewed_changed_lines: Optional[int] = None,
) -> dict[str, Any]:
    """Hash every table block, diff cells word-for-word, and guard against vacuous table-identity sign-offs."""
    base_tables = extract_markdown_table_blocks(baseline_text)
    edit_tables = extract_markdown_table_blocks(edited_text)
    findings: list[dict[str, Any]] = []
    cell_diffs: list[dict[str, Any]] = []

    if len(base_tables) != len(edit_tables):
        findings.append(
            {
                "code": "TABLE_STRUCTURE_CHANGED",
                "message": f"Table block count changed from {len(base_tables)} to {len(edit_tables)}.",
            }
        )

    for tb, te in zip(base_tables, edit_tables):
        if tb.sha256 != te.sha256:
            max_r = max(len(tb.rows), len(te.rows))
            for r_i in range(max_r):
                r_old = tb.rows[r_i] if r_i < len(tb.rows) else []
                r_new = te.rows[r_i] if r_i < len(te.rows) else []
                max_c = max(len(r_old), len(r_new))
                for c_i in range(max_c):
                    c_old = r_old[c_i] if c_i < len(r_old) else ""
                    c_new = r_new[c_i] if c_i < len(r_new) else ""
                    if c_old != c_new:
                        cell_diffs.append(
                            {
                                "table_index": tb.table_index,
                                "row": r_i,
                                "col": c_i,
                                "old_cell": c_old,
                                "new_cell": c_new,
                            }
                        )
            findings.append(
                {
                    "code": "TABLE_CELL_CHANGED",
                    "table_index": tb.table_index,
                    "old_sha256": tb.sha256[:12],
                    "new_sha256": te.sha256[:12],
                    "message": f"Table {tb.table_index} hash changed ({len(cell_diffs)} cell diff(s) total).",
                }
            )
            if claim_byte_identical:
                findings.append(
                    {
                        "code": "VACUOUS_BYTE_IDENTICAL_CLAIM",
                        "table_index": tb.table_index,
                        "message": f"Table {tb.table_index} claimed byte-identical, but SHA-256 differs ({tb.sha256[:12]} -> {te.sha256[:12]}).",
                    }
                )

    sm = difflib.SequenceMatcher(None, (baseline_text or "").splitlines(), (edited_text or "").splitlines())
    changed_lines = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed_lines += max(i2 - i1, j2 - j1)

    if max_unreviewed_changed_lines is not None and changed_lines > max_unreviewed_changed_lines:
        findings.append(
            {
                "code": "LARGE_UNREVIEWED_DIFF",
                "changed_lines": changed_lines,
                "max_allowed": max_unreviewed_changed_lines,
                "message": f"Revision modified {changed_lines} lines (> unreviewed cap {max_unreviewed_changed_lines}); perform full diff review.",
            }
        )

    has_inputs = bool(base_tables or edit_tables or max_unreviewed_changed_lines is not None)
    verdict: TriStateVerdict = "FAIL" if findings else ("VACUOUS" if not has_inputs else "PASS")
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "baseline_table_count": len(base_tables),
        "edited_table_count": len(edit_tables),
        "changed_lines_count": changed_lines,
        "cell_diffs": cell_diffs,
        "findings": findings,
    }


@dataclass
class ParsedReferenceEntry:
    index: int
    raw_line: str
    lead_author: str = ""
    year: str = ""
    title: str = ""
    doi: str = ""


def parse_reference_section_fields(text: str) -> list[ParsedReferenceEntry]:
    """Parse numbered reference entries strictly inside the References/Bibliography section only."""
    in_refs = False
    entries: list[ParsedReferenceEntry] = []
    auto_idx = 0

    for raw in (text or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        hm = _HEADING_LINE_RE.match(s)
        if hm:
            sec_title = hm.group(2).strip()
            in_refs = bool(_REFERENCES_SEC_RE.match(sec_title))
            continue
        if _REFERENCES_SEC_RE.fullmatch(s):
            in_refs = True
            continue
        if not in_refs:
            continue

        auto_idx += 1
        num_m = re.match(r"^(?:\[(\d+)\]|(\d+)\.)\s+(.+)$", s)
        idx = int(num_m.group(1) or num_m.group(2)) if num_m else auto_idx
        body = num_m.group(3).strip() if num_m else s

        ym = re.search(r"\b((?:19|20)\d{2})[a-z]?\b", body)
        year = ym.group(1) if ym else ""
        dm = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", body, re.IGNORECASE)
        doi = dm.group(0).rstrip(".,;:]") if dm else ""

        # Lead author before first comma/period/year
        lead_m = re.match(r"^([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s'\-.]{1,40}?)(?:,|\.|;|\s+(?:et\s+al|(?:19|20)\d{2}))", body)
        lead_author = lead_m.group(1).strip() if lead_m else body.split()[0]

        # Extract title heuristically between author block and year/journal
        title_seg = body
        if "." in body:
            parts = [p.strip() for p in body.split(".") if p.strip()]
            if len(parts) >= 2:
                title_seg = parts[1]

        entries.append(
            ParsedReferenceEntry(
                index=idx,
                raw_line=s,
                lead_author=lead_author,
                year=year,
                title=title_seg,
                doi=doi,
            )
        )
    return entries


def diff_reference_sections(baseline_text: str, edited_text: str) -> dict[str, Any]:
    """Compare parsed reference sections field-by-field by reference index."""
    base_map = {e.index: e for e in parse_reference_section_fields(baseline_text)}
    edit_map = {e.index: e for e in parse_reference_section_fields(edited_text)}
    if not base_map and not edit_map:
        return {"verdict": "VACUOUS", "changed_entries": [], "added_indices": [], "removed_indices": []}

    changed: list[dict[str, Any]] = []
    added = sorted(set(edit_map) - set(base_map))
    removed = sorted(set(base_map) - set(edit_map))

    for idx in sorted(set(base_map) & set(edit_map)):
        eb, ee = base_map[idx], edit_map[idx]
        diffs: dict[str, tuple[str, str]] = {}
        for fld in ("lead_author", "year", "title", "doi", "raw_line"):
            vb, ve = getattr(eb, fld), getattr(ee, fld)
            if vb != ve:
                diffs[fld] = (vb, ve)
        if diffs:
            changed.append({"index": idx, "changed_fields": diffs})

    has_changes = bool(changed or added or removed)
    return {
        "verdict": "PASS",
        "reference_list_changed": has_changes,
        "changed_entries": changed,
        "added_indices": added,
        "removed_indices": removed,
    }


def verify_abstract_word_count(
    text: str,
    *,
    claimed_word_count: Optional[int] = None,
    max_words: Optional[int] = None,
) -> dict[str, Any]:
    """Count Abstract words directly from current Markdown and flag stale counts or limit overruns."""
    in_abs = False
    abs_lines: list[str] = []
    for raw in (text or "").splitlines():
        hm = _HEADING_LINE_RE.match(raw)
        if hm:
            sec = hm.group(2).strip()
            in_abs = bool(_ABSTRACT_SEC_RE.match(sec))
            continue
        if in_abs:
            abs_lines.append(raw)

    abs_body = "\n".join(abs_lines).strip()
    if not abs_body:
        findings = []
        if claimed_word_count is not None:
            findings.append(
                {
                    "code": "MISSING_ABSTRACT_SECTION",
                    "message": f"Claimed abstract word count {claimed_word_count}, but no Abstract section found.",
                }
            )
            return {"verdict": "FAIL", "passed": False, "word_count": 0, "findings": findings}
        return {"verdict": "VACUOUS", "passed": True, "word_count": 0, "findings": []}

    wc = len(abs_body.split())
    findings = []
    if claimed_word_count is not None and int(claimed_word_count) != wc:
        findings.append(
            {
                "code": "STALE_ABSTRACT_WORD_COUNT",
                "claimed_word_count": int(claimed_word_count),
                "actual_word_count": wc,
                "message": f"Quoted Abstract length {claimed_word_count} words disagrees with current {wc} words.",
            }
        )
    if max_words is not None and wc > int(max_words):
        findings.append(
            {
                "code": "ABSTRACT_WORD_LIMIT_EXCEEDED",
                "word_count": wc,
                "max_words": int(max_words),
                "message": f"Abstract has {wc} words, exceeding cap of {max_words}.",
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "word_count": wc,
        "claimed_word_count": claimed_word_count,
        "max_words": max_words,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# G6: Provenance-Concept Lexicon & Analysis Timeline
# ---------------------------------------------------------------------------

PROVENANCE_CONCEPT_LEXICON: dict[str, tuple[str, ...]] = {
    "intent": (
        "trap",
        "traps",
        "probe",
        "probes",
        "deliberate",
        "deliberately",
        "intentionally",
        "designed to catch",
        "trick item",
        "decoy",
    ),
    "prespecification": (
        "prespecified",
        "pre-specified",
        "a priori",
        "hierarchy was specified",
        "planned sensitivity",
        "protocol-specified",
    ),
    "adjudication": (
        "adjudicated",
        "faculty adjudication",
        "independently confirmed",
    ),
}


@dataclass
class AnalysisTimelineEntry:
    analysis_id: str
    created_at: str
    trigger: str = ""
    declared_status: Literal["prespecified", "primary", "planned", "post_hoc", "exploratory"] = "post_hoc"
    created_after_data_view: Optional[bool] = None
    has_sap_protocol: bool = False


class AnalysisTimeline:
    """Tracks analysis creation timestamps against first data-view timestamp to prevent false prespecification."""

    def __init__(self, data_first_viewed_at: str, entries: Optional[Iterable[AnalysisTimelineEntry]] = None) -> None:
        self.data_first_viewed_at = (data_first_viewed_at or "").strip()
        self.entries: list[AnalysisTimelineEntry] = list(entries or [])

    def add(self, entry: AnalysisTimelineEntry) -> None:
        self.entries.append(entry)

    def effective_status(self, entry: AnalysisTimelineEntry) -> str:
        after_view = entry.created_after_data_view
        if after_view is None and self.data_first_viewed_at and entry.created_at:
            after_view = entry.created_at.strip() > self.data_first_viewed_at
        if after_view and not entry.has_sap_protocol:
            return "post_hoc"
        return entry.declared_status

    def audit_timeline(self) -> dict[str, Any]:
        if not self.entries:
            return {"verdict": "VACUOUS", "passed": True, "findings": []}

        findings: list[dict[str, Any]] = []
        classified: list[dict[str, Any]] = []
        for entry in self.entries:
            eff = self.effective_status(entry)
            classified.append(
                {
                    "analysis_id": entry.analysis_id,
                    "declared_status": entry.declared_status,
                    "effective_status": eff,
                }
            )
            if eff == "post_hoc" and entry.declared_status in {"prespecified", "primary", "planned"}:
                findings.append(
                    {
                        "code": "FALSE_PRESPECIFICATION",
                        "analysis_id": entry.analysis_id,
                        "message": (
                            f"Analysis '{entry.analysis_id}' was created after viewing data ({entry.created_at} > "
                            f"{self.data_first_viewed_at}) without a prior SAP, so '{entry.declared_status}' is invalid."
                        ),
                    }
                )

        verdict: TriStateVerdict = "FAIL" if findings else "PASS"
        return {
            "verdict": verdict,
            "passed": verdict != "FAIL",
            "entries": classified,
            "findings": findings,
        }


def lint_provenance_and_timeline(
    text: str,
    *,
    timeline: Optional[AnalysisTimeline] = None,
    sourced_claim_ids: Iterable[str] = (),
    intent_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Detect unverified intent vocabulary, false prespecification claims, and unbacked adjudication phrases."""
    norm = normalize_scientific_text(text or "")
    tl_res = timeline.audit_timeline() if timeline is not None else None
    if not norm.strip() and (tl_res is None or tl_res["verdict"] == "VACUOUS"):
        return {"verdict": "VACUOUS", "passed": True, "findings": []}

    findings: list[dict[str, Any]] = list(tl_res["findings"]) if tl_res else []
    sourced_set = {str(x).strip() for x in sourced_claim_ids if str(x).strip()}
    valid_intent = [
        r for r in (intent_records or ()) if str(r.get("person") or "").strip() and str(r.get("date") or "").strip()
    ]
    valid_pre_tl = bool(
        timeline
        and any(timeline.effective_status(e) in {"prespecified", "primary", "planned"} for e in timeline.entries)
    )

    intent_re = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in PROVENANCE_CONCEPT_LEXICON["intent"]) + r")\b",
        re.IGNORECASE,
    )
    prespec_re = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in PROVENANCE_CONCEPT_LEXICON["prespecification"]) + r")\b",
        re.IGNORECASE,
    )
    adj_re = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in PROVENANCE_CONCEPT_LEXICON["adjudication"]) + r")\b",
        re.IGNORECASE,
    )

    for ln, line in enumerate(norm.splitlines(), start=1):
        im = intent_re.search(line)
        if im and not valid_intent:
            findings.append(
                {
                    "code": "UNVERIFIED_INTENT_LANGUAGE",
                    "line_number": ln,
                    "matched_term": im.group(0),
                    "message": (
                        f"Line {ln} uses unverified intent term '{im.group(0)}' without a named-person + date record."
                    ),
                }
            )
        pm = prespec_re.search(line)
        if pm and not valid_pre_tl and "prespecification" not in sourced_set:
            # Avoid duplicate code if timeline itself already emitted FALSE_PRESPECIFICATION on the exact analysis? Still flag line occurrence!
            findings.append(
                {
                    "code": "FALSE_PRESPECIFICATION",
                    "line_number": ln,
                    "matched_term": pm.group(0),
                    "message": (
                        f"Line {ln} asserts '{pm.group(0)}' without a pre-data-view SAP/protocol timeline entry."
                    ),
                }
            )
        am = adj_re.search(line)
        if am and "adjudication" not in sourced_set and not valid_intent:
            findings.append(
                {
                    "code": "UNBACKED_PROVENANCE_VERB",
                    "line_number": ln,
                    "matched_term": am.group(0),
                    "message": f"Line {ln} asserts '{am.group(0)}' without a sourced adjudication record.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "finding_count": len(findings),
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# G7: Third-Party Import Quarantine & Ethics / PII Governance
# ---------------------------------------------------------------------------

_CONFIRMATION_CLAIM_RE = re.compile(
    r"\b(?:"
    r"you\s+(?:already\s+)?(?:confirmed|stated|said|agreed|approved|settled)"
    r"|(?:consent|authorship)\s+(?:is\s+|was\s+)?already\s+settled"
    r"|faculty\s+adjudication"
    r"|pagination\s+stayed\s+identical"
    r"|(?:everything|issues?)\s+(?:is|are)\s+completely\s+closed"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class QuarantinedClaim:
    claim_id: str
    text: str
    source_assistant: str
    status: str = "THIRD_PARTY_UNVERIFIED"
    references_user_confirmation: bool = False
    verified_in_transcript: bool = False


def quarantine_third_party_text(
    pasted_text: str,
    *,
    source_assistant: str = "third_party",
    transcript_messages: Sequence[str] = (),
) -> dict[str, Any]:
    """Quarantine pasted assistant output as THIRD_PARTY_UNVERIFIED and verify transcript attributions."""
    norm = normalize_scientific_text(pasted_text or "").strip()
    if not norm:
        return {"verdict": "VACUOUS", "passed": True, "claims": [], "findings": []}

    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+", norm) if s.strip()]
    claims: list[QuarantinedClaim] = []
    findings: list[dict[str, Any]] = []
    tx_joined = "\n".join(normalize_scientific_text(m).lower() for m in transcript_messages or ())

    stop_words = {"you", "already", "confirmed", "stated", "said", "agreed", "that", "were", "have", "this", "with", "from"}

    for idx, sent in enumerate(raw_sentences, start=1):
        cid = f"TP-{idx:03d}"
        m = _CONFIRMATION_CLAIM_RE.search(sent)
        refs_user = bool(m)
        verified = False
        if refs_user and tx_joined:
            tail = sent[m.start() :].lower()
            content_toks = [t for t in re.findall(r"[a-z0-9]{4,}", tail) if t not in stop_words]
            if content_toks:
                hits = sum(1 for tok in content_toks if tok in tx_joined)
                verified = hits >= min(2, len(content_toks))

        qc = QuarantinedClaim(
            claim_id=cid,
            text=sent,
            source_assistant=source_assistant,
            status="SOURCED" if (refs_user and verified) else "THIRD_PARTY_UNVERIFIED",
            references_user_confirmation=refs_user,
            verified_in_transcript=verified,
        )
        claims.append(qc)
        if refs_user and not verified:
            findings.append(
                {
                    "code": "UNVERIFIED_TRANSCRIPT_CLAIM",
                    "claim_id": cid,
                    "message": f"Third-party claim '{sent}' asserts prior confirmation/settlement absent from transcript.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "quarantined_count": len(claims),
        "claims": [asdict(c) for c in claims],
        "findings": findings,
    }


_PII_COL_RE = re.compile(
    r"(?:^|[_\s-])(?:name|full_name|participant_name|email|e-mail|phone|mobile|telephone|whatsapp|national_id|ssn|address)(?:$|[_\s-])",
    re.IGNORECASE,
)
_EMAIL_VAL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_VAL_RE = re.compile(r"\+?\d[\d\s\-()]{8,}\d")
_IRB_GRANTED_RE = re.compile(
    r"\b(?:IRB|ethics(?:\s+committee)?|institutional\s+review\s+board)\b[^.\n]{0,80}\b(?:granted|approved|obtained)\b"
    r"|\bexemption\s+was\s+(?:sought\s+and\s+)?granted\b",
    re.IGNORECASE,
)


def audit_ethics_and_pii_governance(
    manuscript_text: str,
    *,
    governance_records: Optional[Mapping[str, Any]] = None,
    csv_headers: Sequence[str] = (),
    csv_sample_rows: Sequence[Mapping[str, Any]] = (),
    pii_irb_covered: bool = False,
    required_governance_keys: Sequence[str] = ("irb_letter", "authorship_consent"),
) -> dict[str, Any]:
    """Enforce IRB/consent governance artifacts, premature ethics-granted blocks, and PII export safety."""
    findings: list[dict[str, Any]] = []
    gov = dict(governance_records or {})
    norm_ms = normalize_scientific_text(manuscript_text or "")

    for k in required_governance_keys or ():
        val = gov.get(k)
        if not val:
            findings.append(
                {
                    "code": "MISSING_GOVERNANCE_RECORD",
                    "key": str(k),
                    "message": f"Required governance artifact '{k}' is missing or empty.",
                }
            )

    has_irb_placeholder = bool(re.search(r"\[[^\]]*\b(?:IRB|ethics|approval)\b[^\]]*\]", norm_ms, re.IGNORECASE))
    if _IRB_GRANTED_RE.search(norm_ms) and (has_irb_placeholder or not gov.get("irb_letter")):
        findings.append(
            {
                "code": "PREMATURE_ETHICS_GRANTED_CLAIM",
                "message": "Manuscript asserts IRB/exemption was 'granted' while IRB placeholder remains or irb_letter record is absent.",
            }
        )

    pii_cols_found = [str(h) for h in (csv_headers or ()) if _PII_COL_RE.search(str(h))]
    pii_val_detected = False
    for row in csv_sample_rows or ():
        for col_k, raw_v in row.items():
            s_v = str(raw_v or "")
            if _EMAIL_VAL_RE.search(s_v) or (_PHONE_VAL_RE.search(s_v) and not re.search(r"score|age|year", str(col_k), re.I)):
                pii_val_detected = True
                break
        if pii_val_detected:
            break

    if (pii_cols_found or pii_val_detected) and not pii_irb_covered:
        findings.append(
            {
                "code": "UNCONSENTED_PII_EXPOSURE",
                "pii_columns": pii_cols_found,
                "message": f"Identifiable PII columns/values ({pii_cols_found or ['value_pattern']}) uploaded without confirmed IRB/exemption coverage.",
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "pii_columns_detected": pii_cols_found,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# G9: Generic Placeholders, Arabic-Indic Cleaning Log, DOCX Dedup & SHA Registry
# ---------------------------------------------------------------------------

_BRACKET_TOKEN_RE = re.compile(r"\[([^\]\n]{1,120})\]")
_DEFAULT_BRACKET_ALLOWLIST = {"ci", "iqr", "sd", "se", "or", "aor", "rr", "arr", "hr", "ahr", "pr", "apr", "95% ci", "sic", "ref", "refs", "n/n"}


def scan_generic_placeholders(
    text: str,
    *,
    allowlist: Iterable[str] = (),
) -> dict[str, Any]:
    """Detect all bracketed placeholder tokens without relying on hand-tuned prefix lists."""
    src = text or ""
    if not src.strip():
        return {"verdict": "VACUOUS", "passed": True, "count": 0, "tokens": [], "findings": []}

    allowed = set(_DEFAULT_BRACKET_ALLOWLIST) | {str(a).strip().lower() for a in allowlist if str(a).strip()}
    tokens: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    for ln, raw_line in enumerate(src.splitlines(), start=1):
        for m in _BRACKET_TOKEN_RE.finditer(raw_line):
            end_pos = m.end()
            # Ignore markdown link [text](url) or [text][ref]
            if end_pos < len(raw_line) and raw_line[end_pos] in "([":
                continue
            inner = m.group(1).strip()
            inner_low = inner.lower()
            if not inner or inner.startswith("^"):
                continue
            # Ignore task list checkboxes [x] / [ ]
            if inner_low in {"x", ""}:
                continue
            # Ignore pure numeric citations [1], [1-3], [1, 2] or numeric intervals [1.31, 3.36]
            if re.fullmatch(r"[\d.,;\s\-–+−]+", inner):
                continue
            if inner_low in allowed:
                continue
            full_tok = m.group(0)
            tokens.append({"line_number": ln, "token": full_tok})
            findings.append(
                {
                    "code": "GENERIC_PLACEHOLDER_TOKEN",
                    "line_number": ln,
                    "token": full_tok,
                    "message": f"Unresolved placeholder token '{full_tok}' found at line {ln}.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "count": len(tokens),
        "tokens": tokens,
        "findings": findings,
    }


@dataclass
class CleaningRuleEntry:
    column: str
    rule: str
    n_changed: int
    detail: str = ""


class DataCleaningLog:
    """Logs exact per-column row repair counts for cross-checking against Methods prose."""

    def __init__(self, entries: Optional[Iterable[CleaningRuleEntry]] = None) -> None:
        self.entries: list[CleaningRuleEntry] = list(entries or [])

    def record(self, column: str, rule: str, n_changed: int, detail: str = "") -> None:
        self.entries.append(CleaningRuleEntry(column=column, rule=rule, n_changed=int(n_changed), detail=detail))

    def total_changed_for_column(self, column: str) -> int:
        col_low = column.strip().lower()
        return sum(e.n_changed for e in self.entries if e.column.strip().lower() == col_low)

    def to_dict(self) -> dict[str, Any]:
        totals: dict[str, int] = {}
        for e in self.entries:
            totals[e.column] = totals.get(e.column, 0) + e.n_changed
        return {"entries": [asdict(e) for e in self.entries], "totals_by_column": totals}


_ARABIC_INDIC_RE = re.compile(r"[\u0660-\u0669\u06f0-\u06f9]")
_ASCII_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$", re.ASCII)


def detect_unicode_digit_conversions(values: Sequence[Any]) -> dict[str, Any]:
    """Identify Arabic-Indic/Extended-Arabic-Indic numeric strings and free-text entries separately."""
    n_ascii = 0
    n_unicode = 0
    n_free_text = 0
    for v in values or ():
        s = str(v if v is not None else "").strip()
        if not s:
            continue
        if _ASCII_NUM_RE.fullmatch(s):
            n_ascii += 1
        elif _ARABIC_INDIC_RE.search(s):
            n_unicode += 1
        else:
            n_free_text += 1
    return {
        "n_ascii_numeric": n_ascii,
        "n_unicode_digits": n_unicode,
        "n_free_text": n_free_text,
        "total_unparseable": n_unicode + n_free_text,
    }


def audit_cleaning_log_against_methods(cleaning_log: DataCleaningLog, methods_text: str) -> dict[str, Any]:
    """Compare logged column repair counts against Methods cleaning claims (catches silent Unicode conversions)."""
    if not cleaning_log.entries:
        return {"verdict": "VACUOUS", "passed": True, "findings": []}

    norm = normalize_scientific_text(methods_text or "")
    findings: list[dict[str, Any]] = []
    cols = sorted({e.column for e in cleaning_log.entries})

    for col in cols:
        logged_total = cleaning_log.total_changed_for_column(col)
        col_pat = re.escape(col.strip())
        # Look for numeric counts paired with the column name around repair/clean/convert/parse verbs
        rx = re.compile(
            rf"(\d+)\s+(?:[\w-]+\s+){{0,4}}{col_pat}\w*(?:\s+[\w-]+){{0,4}}\s+(?:repaired|cleaned|converted|parsed|entries|values|strings|rows)"
            rf"|(?:repaired|cleaned|converted|parsed)\s+(\d+)\s+(?:[\w-]+\s+){{0,4}}{col_pat}"
            rf"|{col_pat}\w*(?:\s+[\w-]+){{0,3}}\s*\(\s*(?:n\s*=\s*)?(\d+)\s*\)(?:\s+[\w-]+){{0,4}}\s+(?:repaired|cleaned|converted|parsed)",
            re.IGNORECASE,
        )
        matches = list(rx.finditer(norm))
        if matches:
            for m in matches:
                stated = int(m.group(1) or m.group(2) or m.group(3))
                if stated != logged_total:
                    findings.append(
                        {
                            "code": "CLEANING_LOG_METHODS_MISMATCH",
                            "column": col,
                            "stated_count": stated,
                            "logged_total": logged_total,
                            "message": (
                                f"Methods states {stated} repaired/cleaned entries for column '{col}', "
                                f"but cleaning log recorded {logged_total} changed entries."
                            ),
                        }
                    )
        elif logged_total > 0:
            findings.append(
                {
                    "code": "CLEANING_LOG_METHODS_OMITTED",
                    "column": col,
                    "logged_total": logged_total,
                    "message": f"Cleaning log repaired {logged_total} entries in '{col}', omitted from Methods.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "totals_by_column": cleaning_log.to_dict()["totals_by_column"],
        "findings": findings,
    }


def _read_docx_app_counts(docx_path: str | Path) -> dict[str, int]:
    """Read Pages/Words extended properties directly from docProps/app.xml inside a .docx archive."""
    pages, words = 0, 0
    try:
        with zipfile.ZipFile(Path(docx_path), "r") as zf:
            if "docProps/app.xml" in zf.namelist():
                root = ET.fromstring(zf.read("docProps/app.xml"))
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1].lower()
                    if tag == "pages" and elem.text and elem.text.strip().isdigit():
                        pages = int(elem.text.strip())
                    elif tag == "words" and elem.text and elem.text.strip().isdigit():
                        words = int(elem.text.strip())
    except Exception:
        pass
    return {"pages": pages, "words": words}


def extract_docx_tables_dedup(docx_path: str | Path) -> list[list[list[str]]]:
    """Extract tables from a .docx file deduplicating merged cells by underlying XML _tc element."""
    doc = Document(str(docx_path))
    extracted: list[list[list[str]]] = []
    for tbl in doc.tables:
        t_rows: list[list[str]] = []
        for row in tbl.rows:
            seen_tcs: set[int] = set()
            r_cells: list[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id not in seen_tcs:
                    seen_tcs.add(tc_id)
                    r_cells.append(cell.text.strip())
            t_rows.append(r_cells)
        extracted.append(t_rows)
    return extracted


def audit_docx_pagination_and_strobe(
    strobe_text: str,
    *,
    docx_path: Optional[str | Path] = None,
    docx_metadata: Optional[Mapping[str, Any]] = None,
    final_pdf_verified: bool = False,
) -> dict[str, Any]:
    """Check DOCX pagination reliability, STROBE total-page consistency, and pre-PDF 'Page N' citations."""
    norm_s = normalize_scientific_text(strobe_text or "")
    meta = dict(docx_metadata) if docx_metadata is not None else (_read_docx_app_counts(docx_path) if docx_path else {})
    findings: list[dict[str, Any]] = []

    pages_meta = meta.get("pages")
    words_meta = meta.get("words")
    if meta and pages_meta is not None and words_meta is not None:
        if int(pages_meta) <= 1 and int(words_meta) == 0:
            findings.append(
                {
                    "code": "DOCX_UNRELIABLE_PAGINATION",
                    "pages": int(pages_meta),
                    "words": int(words_meta),
                    "message": "DOCX extended metadata reports Pages=1 and Words=0; pagination cannot be verified from DOCX.",
                }
            )

    page_total_m = re.search(r"\b(?:total\s*(?:of|:|=)?\s*)?(\d+)\s+pages?\b", norm_s, re.IGNORECASE)
    if page_total_m and pages_meta is not None and int(pages_meta) > 1:
        strobe_pages = int(page_total_m.group(1))
        if strobe_pages != int(pages_meta):
            findings.append(
                {
                    "code": "STROBE_PAGE_COUNT_MISMATCH",
                    "strobe_pages": strobe_pages,
                    "docx_pages": int(pages_meta),
                    "message": f"STROBE declares {strobe_pages} pages, disagreeing with metadata pages={pages_meta}.",
                }
            )

    page_cites = re.findall(r"\bPage\s+\d+\b", norm_s, re.IGNORECASE)
    if page_cites and not final_pdf_verified:
        findings.append(
            {
                "code": "PREMATURE_PAGE_CITATIONS_BEFORE_PDF",
                "citation_count": len(page_cites),
                "message": f"Found {len(page_cites)} 'Page N' citation(s) without a verified journal-formatted PDF.",
            }
        )

    if not norm_s.strip() and not meta:
        return {"verdict": "VACUOUS", "passed": True, "findings": []}

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "docx_metadata": meta,
        "page_citations_found": len(page_cites),
        "findings": findings,
    }


class ArtifactVersionRegistry:
    """SHA-256 keyed artifact version registry preventing ambiguous same-name/lookalike overwrites."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def register_bytes(self, logical_name: str, data: bytes, *, role: str = "artifact") -> str:
        sha = hashlib.sha256(data).hexdigest()
        self.records[sha] = {"sha256": sha, "name": logical_name, "role": role, "size": len(data)}
        return sha

    def register_file(self, path: str | Path, *, role: str = "artifact") -> str:
        p = Path(path)
        return self.register_bytes(p.name, p.read_bytes(), role=role)

    def detect_name_collisions(self) -> list[dict[str, Any]]:
        by_name: dict[str, list[str]] = {}
        for sha, info in self.records.items():
            by_name.setdefault(info["name"], []).append(sha)
        return [
            {"name": name, "distinct_hashes": shas, "message": f"Multiple SHA-256 hashes share filename '{name}'."}
            for name, shas in sorted(by_name.items())
            if len(shas) > 1
        ]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"records": self.records}, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ArtifactVersionRegistry":
        reg = cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        reg.records = dict(raw.get("records") or {})
        return reg


# ---------------------------------------------------------------------------
# G10: Request-Coverage Matrix, Retrieval Tiers, Sign-Off Gate & Preflight
# ---------------------------------------------------------------------------


def audit_request_coverage(
    requested_items: Sequence[Mapping[str, Any] | str],
    report_text_or_sections: str | Mapping[str, str],
) -> dict[str, Any]:
    """Ensure every requested audit/analysis sub-item is addressed in output or flagged unaddressed."""
    if not requested_items:
        return {"verdict": "VACUOUS", "passed": True, "coverage": [], "findings": []}

    combined = (
        normalize_scientific_text(report_text_or_sections)
        if isinstance(report_text_or_sections, str)
        else normalize_scientific_text("\n".join(report_text_or_sections.values()))
    ).lower()

    coverage: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    for pos, raw in enumerate(requested_items, start=1):
        if isinstance(raw, str):
            item_id = f"REQ_{pos}"
            label = raw
            keywords = [k for k in re.findall(r"[a-z0-9]{3,}", raw.lower())]
        else:
            item_id = str(raw.get("id") or f"REQ_{pos}")
            label = str(raw.get("label") or item_id)
            kws_raw = list(raw.get("keywords") or [])
            keywords = [str(k).strip().lower() for k in kws_raw if str(k).strip()] or [
                k for k in re.findall(r"[a-z0-9]{3,}", label.lower())
            ]

        matched = [kw for kw in keywords if kw in combined]
        addressed = len(matched) > 0
        coverage.append({"id": item_id, "label": label, "addressed": addressed, "matched_keywords": matched})
        if not addressed:
            findings.append(
                {
                    "code": "UNADDRESSED_REQUEST_ITEM",
                    "id": item_id,
                    "label": label,
                    "message": f"Requested item '{label}' ({item_id}) has no coverage section in output.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "coverage": coverage,
        "findings": findings,
    }


def audit_reference_retrieval_tiers(
    references: Sequence[Mapping[str, Any]],
    *,
    require_fulltext: bool = True,
    require_retraction_check: bool = True,
) -> dict[str, Any]:
    """Audit DOI -> abstract -> fulltext -> retraction tier coverage across all cited references."""
    if not references:
        return {"verdict": "VACUOUS", "passed": True, "checked_count": 0, "findings": []}

    findings: list[dict[str, Any]] = []
    for pos, ref in enumerate(references, start=1):
        rid = str(ref.get("id") or ref.get("ref_id") or f"Ref_{pos}")
        doi_ok = bool(ref.get("doi_resolved", False))
        abs_ok = bool(ref.get("abstract_checked", False))
        ft_ok = bool(ref.get("fulltext_checked", False))
        ret_ok = bool(ref.get("retraction_checked", False))

        if not doi_ok or not abs_ok:
            findings.append(
                {
                    "code": "INCOMPLETE_REFERENCE_TIER_COVERAGE",
                    "ref_id": rid,
                    "message": f"Reference '{rid}' lacks completed DOI/abstract verification (doi={doi_ok}, abstract={abs_ok}).",
                }
            )
        if require_fulltext and not ft_ok:
            findings.append(
                {
                    "code": "MISSING_FULLTEXT_CHECK",
                    "ref_id": rid,
                    "message": f"Reference '{rid}' was checked only at DOI/abstract level without full-text verification.",
                }
            )
        if require_retraction_check and not ret_ok:
            findings.append(
                {
                    "code": "MISSING_RETRACTION_CHECK",
                    "ref_id": rid,
                    "message": f"Reference '{rid}' lacks a retraction-database check.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": len(references),
        "finding_count": len(findings),
        "findings": findings,
    }


_PREMATURE_CLOSURE_RE = re.compile(
    r"\b(?:"
    r"no\s+scientific\s+work\s+remains"
    r"|science\s+is\s+(?:finished|done|complete)"
    r"|completely\s+closed"
    r"|ready\s+to\s+submit"
    r"|all\s+issues?\s+(?:are\s+)?(?:resolved|closed)"
    r"|essentially\s+done"
    r")\b",
    re.IGNORECASE,
)


def evaluate_signoff_readiness(
    signoff_text: str,
    *,
    open_blockers: Sequence[str] = (),
    target_journal_known: bool = True,
    formatting_requested: bool = False,
) -> dict[str, Any]:
    """Block premature submission sign-offs while open blockers remain or target journal is unknown."""
    norm = normalize_scientific_text(signoff_text or "")
    blockers = [str(b).strip() for b in (open_blockers or ()) if str(b).strip()]
    findings: list[dict[str, Any]] = []

    if blockers and _PREMATURE_CLOSURE_RE.search(norm):
        findings.append(
            {
                "code": "PREMATURE_SIGNOFF_WITH_OPEN_BLOCKERS",
                "open_blockers": blockers,
                "message": f"Sign-off asserts completion despite {len(blockers)} open blocker(s): {', '.join(blockers)}.",
            }
        )
    if blockers:
        missing_in_text = [b for b in blockers if b not in norm]
        if missing_in_text:
            findings.append(
                {
                    "code": "OPEN_BLOCKERS_NOT_ENUMERATED",
                    "missing_blockers": missing_in_text,
                    "message": f"Sign-off failed to enumerate open blocker IDs: {', '.join(missing_in_text)}.",
                }
            )

    if formatting_requested and not target_journal_known:
        findings.append(
            {
                "code": "FORMATTING_BEFORE_TARGET_JOURNAL",
                "message": "Final length/table formatting requested while target journal limits remain unspecified.",
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "open_blockers": blockers,
        "findings": findings,
    }


def run_runtime_preflight(
    *,
    required_files: Sequence[str | Path] = (),
    required_packages: Sequence[str] = (),
    check_utf8: bool = True,
) -> dict[str, Any]:
    """Verify required files, Python package availability, and UTF-8 serialization before pipeline execution."""
    findings: list[dict[str, Any]] = []

    for f in required_files or ():
        p = Path(f)
        if not p.exists():
            findings.append({"code": "MISSING_REQUIRED_FILE", "path": str(p), "message": f"Required file missing: {p}"})

    for pkg in required_packages or ():
        try:
            importlib.import_module(str(pkg))
        except ImportError as exc:
            findings.append({"code": "MISSING_REQUIRED_PACKAGE", "package": str(pkg), "message": f"Package '{pkg}' unavailable: {exc}"})

    if check_utf8:
        probe = json.dumps({"arrow": "→", "minus": "−", "alpha": "α"}, ensure_ascii=False)
        probe.encode("utf-8")

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "findings": findings,
    }
