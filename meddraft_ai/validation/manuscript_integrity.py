"""Manuscript structure, citation placement, float-order, and bidirectional citation gates.

Implements strict tri-state verification (``PASS``, ``FAIL``, ``VACUOUS``):
any detector given an empty input set returns ``VACUOUS`` rather than a false
``PASS``. Excludes each Figure/Table's own caption line when scanning body
text for float citations, enforces Abstract/word-split/nested-paren placement
rules, and parses Unicode accented surnames, multi-work parentheses, and
author-less entries.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

from meddraft_ai.core.safe_ops import TriStateVerdict

_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_REFERENCES_HEADING_RE = re.compile(r"^(?:References|Bibliography)\b", re.IGNORECASE)
_ABSTRACT_HEADING_RE = re.compile(r"^(?:Title\s+and\s+)?Abstract\b", re.IGNORECASE)

# Captions always have punctuation/formatting separating label+number from caption text
_CAPTION_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2})?(Figure|Fig\.|Table|Supplementary\s+Figure|Supplementary\s+Table)"
    r"\s+(S?\d+)\s*(?:\*{1,2})?\s*[:.\-\u2013\u2014]\s*\S",
    re.IGNORECASE,
)

# Body mentions support singles, ranges ("Figures 1-3"), and lists ("Tables 1 and 2")
_BODY_FLOAT_GROUP_RE = re.compile(
    r"\b((?:Supplementary\s+)?(?:Figures?|Figs?\.?|Tables?))\s+"
    r"(S?\d+(?:\s*(?:[-–]|and|,)\s*S?\d+)*)",
    re.IGNORECASE,
)

_PARENS_WITH_YEAR_RE = re.compile(
    r"\(([^()\n]*?(?:19|20)\d{2}[a-z]?[^()\n]*)\)"
)
_NARRATIVE_CITE_RE = re.compile(
    r"\b((?:van\s+der\s+|von\s+|de\s+|la\s+)?[^\W\d_]{2,}(?:[-'][^\W\d_]+)?)"
    r"(?:\s+(?:et\s+al\.?|and\s+[^\W\d_]+|&\s+[^\W\d_]+))?"
    r"\s*\(\s*((?:19|20)\d{2})[a-z]?\s*\)",
    re.UNICODE,
)
_BRACKET_NUM_CITE_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
_PANDOC_KEY_RE = re.compile(r"(?<![A-Za-z0-9._%+-])-?@([A-Za-z_][A-Za-z0-9_.:-]*)\b")
_WORD_SPLIT_CITE_RE = re.compile(
    r"\b[^\W\d_]{2,}\s+\([^\n()]*?(?:19|20)\d{2}[a-z]?\)[A-Za-z]{1,4}\b"
    r"|\b[^\W\d_]{2,}\[\d+(?:\s*[-–,]\s*\d+)*\][A-Za-z]{1,4}\b",
    re.UNICODE,
)
_NESTED_PAREN_CITE_RE = re.compile(
    r"\([^()\n]*\([^()\n]*(?:19|20)\d{2}[a-z]?[^()\n]*\)[^()\n]*\)"
)
_DECIMAL_ADJ_CITE_RE = re.compile(
    r"(?<![A-Za-z0-9/._-])(?:0?\.\d{1,3})\.(\d{1,3})(?=[\s,;)\]]|$)"
    r"|(?<![A-Za-z0-9/._-])\d+\.\d+(?:\[(\d+(?:\s*[-–,]\s*\d+)*)\]|<sup>(\d+(?:\s*[-–,]\s*\d+)*)</sup>)",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", re.IGNORECASE)


def _fold_unicode(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


@dataclass
class IntegrityFinding:
    check_name: str
    code: str
    message: str
    line_number: Optional[int] = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubCheckResult:
    name: str
    verdict: TriStateVerdict = "VACUOUS"
    checked_count: int = 0
    findings: list[IntegrityFinding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "verdict": self.verdict,
            "checked_count": self.checked_count,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": dict(self.metrics),
        }


@dataclass
class ManuscriptIntegrityReport:
    verdict: TriStateVerdict = "VACUOUS"
    checks: dict[str, SubCheckResult] = field(default_factory=dict)
    vacuous_checks: list[str] = field(default_factory=list)
    findings: list[IntegrityFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "vacuous_checks": list(self.vacuous_checks),
            "finding_count": len(self.findings),
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Manuscript Integrity Gate: {self.verdict}",
            "",
            f"- Findings: {len(self.findings)}",
            f"- Vacuous sub-checks: {', '.join(self.vacuous_checks) or 'none'}",
            "",
        ]
        for cname, sub in self.checks.items():
            lines.append(f"- **{cname}**: `{sub.verdict}` (checked={sub.checked_count})")
        if self.findings:
            lines.append("")
            lines.append("## Findings")
            for f in self.findings:
                loc = f"L{f.line_number} " if f.line_number else ""
                lines.append(f"- **[{f.check_name} | {f.code}]** {loc}{f.message}")
        return "\n".join(lines).strip() + "\n"


def _parse_float_key(raw_prefix: str, label_num: str) -> tuple[str, int, str]:
    low = raw_prefix.lower()
    is_supp = "supp" in low or label_num.upper().startswith("S")
    kind = "Table" if "table" in low else "Figure"
    bucket = f"{'S_' if is_supp else ''}{kind}"
    num = int(re.sub(r"[^0-9]", "", label_num))
    canon = f"{bucket}:{num}"
    return bucket, num, canon


def _expand_float_numbers(raw_prefix: str, tail: str) -> list[tuple[str, int, str]]:
    is_supp = "supp" in raw_prefix.lower()
    items = [tok.strip() for tok in re.split(r"\s*(?:,|and)\s*", tail) if tok.strip()]
    results: list[tuple[str, int, str]] = []
    for item in items:
        range_m = re.match(r"^(S?)(\d+)\s*[-–]\s*(S?)(\d+)$", item, re.IGNORECASE)
        if range_m:
            sflag = range_m.group(1) or range_m.group(3) or ("S" if is_supp else "")
            lo, hi = int(range_m.group(2)), int(range_m.group(4))
            if hi >= lo and hi - lo <= 30:
                for n in range(lo, hi + 1):
                    results.append(_parse_float_key(raw_prefix, f"{sflag}{n}"))
            continue
        single_m = re.match(r"^(S?\d+)$", item, re.IGNORECASE)
        if single_m:
            results.append(_parse_float_key(raw_prefix, single_m.group(1)))
    return results


def _split_sections(text: str) -> tuple[str, list[tuple[int, str, str]], dict[str, str]]:
    """Return ``(abstract_text, non_reference_lines, references_text_lines)``."""
    abstract_lines: list[str] = []
    body_lines: list[tuple[int, str, str]] = []
    ref_lines: list[tuple[int, str]] = []

    current_sec = "Document"
    in_refs = False
    in_abs = False

    for ln, raw in enumerate((text or "").splitlines(), start=1):
        hm = _HEADING_RE.match(raw)
        if hm:
            current_sec = hm.group(2).strip()
            in_refs = bool(_REFERENCES_HEADING_RE.match(current_sec))
            in_abs = bool(_ABSTRACT_HEADING_RE.match(current_sec))
            continue
        if in_refs:
            ref_lines.append((ln, raw))
        else:
            body_lines.append((ln, current_sec, raw))
            if in_abs:
                abstract_lines.append(raw)

    return (
        "\n".join(abstract_lines).strip(),
        body_lines,
        {"references": "\n".join(r for _, r in ref_lines), "has_abstract": str(bool(abstract_lines or in_abs))},
    )


def check_float_order_and_citations(text: str) -> SubCheckResult:
    """Detect uncited Figures/Tables and out-of-order first body mentions.

    Explicitly excludes every Figure/Table's own caption line and the References
    section so a caption never counts as citing itself. Returns ``VACUOUS`` when
    no captions and no body float citations exist.
    """
    res = SubCheckResult(name="float_order_and_citations")
    _, body_lines, _ = _split_sections(text or "")

    caption_lines: set[int] = set()
    captions: dict[str, tuple[str, int, int, str]] = {}  # canon -> (bucket, num, line_no, display)
    for ln, _sec, raw in body_lines:
        cm = _CAPTION_LINE_RE.match(raw)
        if cm:
            bucket, num, canon = _parse_float_key(cm.group(1), cm.group(2))
            caption_lines.add(ln)
            captions.setdefault(canon, (bucket, num, ln, f"{cm.group(1)} {cm.group(2)}"))

    first_seen: dict[str, tuple[str, int, int, str]] = {}
    mention_order_by_bucket: dict[str, list[tuple[int, int, str]]] = {}

    for ln, _sec, raw in body_lines:
        if ln in caption_lines:
            continue
        for fm in _BODY_FLOAT_GROUP_RE.finditer(raw):
            for bucket, num, canon in _expand_float_numbers(fm.group(1), fm.group(2)):
                if canon not in first_seen:
                    disp = f"{bucket.replace('S_', 'Supplementary ')} {num}"
                    first_seen[canon] = (bucket, num, ln, disp)
                    mention_order_by_bucket.setdefault(bucket, []).append((num, ln, disp))

    res.checked_count = len(captions) + len(first_seen)
    res.metrics = {
        "captions_found": sorted(captions.keys()),
        "body_mentions_found": sorted(first_seen.keys()),
        "mention_sequences": {
            b: [n for n, _ln, _d in seq] for b, seq in mention_order_by_bucket.items()
        },
    }

    if not captions and not first_seen:
        res.verdict = "VACUOUS"
        return res

    for canon, (_bucket, _num, ln, disp) in captions.items():
        if canon not in first_seen:
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="UNCITED_FLOAT",
                    line_number=ln,
                    message=f"{disp} has a caption at line {ln} but is never cited in body prose.",
                )
            )

    if captions:
        for canon, (_bucket, _num, ln, disp) in first_seen.items():
            if canon not in captions:
                res.findings.append(
                    IntegrityFinding(
                        check_name=res.name,
                        code="UNDEFINED_FLOAT_CITATION",
                        line_number=ln,
                        message=f"{disp} is cited at line {ln} without a matching caption.",
                    )
                )

    for bucket, seq in mention_order_by_bucket.items():
        max_num = 0
        for num, ln, disp in seq:
            if num < max_num:
                res.findings.append(
                    IntegrityFinding(
                        check_name=res.name,
                        code="FLOAT_OUT_OF_ORDER",
                        line_number=ln,
                        message=(
                            f"{disp} first cited at line {ln} out of sequential order "
                            f"(sequence for {bucket}: {[n for n, _, _ in seq]})."
                        ),
                    )
                )
            else:
                max_num = num

    res.verdict = "FAIL" if res.findings else "PASS"
    return res


def _line_has_citation(line: str) -> list[str]:
    found: list[str] = []
    for m in _PARENS_WITH_YEAR_RE.finditer(line):
        inner = m.group(1)
        if re.search(r"[^\W\d_]{2,}", inner):
            found.append(m.group(0))
    for m in _NARRATIVE_CITE_RE.finditer(line):
        if m.group(1).lower() not in {"fig", "figure", "table", "section", "chapter", "in", "on", "at", "by", "for"}:
            found.append(m.group(0))
    for m in _BRACKET_NUM_CITE_RE.finditer(line):
        found.append(m.group(0))
    for m in _PANDOC_KEY_RE.finditer(line):
        found.append(f"@{m.group(1)}")
    return found


def check_citation_placement(text: str, *, allow_abstract_citations: bool = False) -> SubCheckResult:
    """Enforce zero-Abstract-citation guard, no word-split citations, and no nested parens."""
    res = SubCheckResult(name="citation_placement")
    abstract_text, body_lines, extra = _split_sections(text or "")
    has_abstract = bool(abstract_text.strip()) or extra["has_abstract"] == "True"

    citations_seen = 0
    for ln, sec, raw in body_lines:
        is_abs = bool(_ABSTRACT_HEADING_RE.match(sec))
        cites = _line_has_citation(raw)
        citations_seen += len(cites)

        if is_abs and not allow_abstract_citations and cites:
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="ABSTRACT_CITATION",
                    line_number=ln,
                    message=f"Citation(s) {cites} found inside Abstract (disallowed).",
                )
            )

        for sm in _WORD_SPLIT_CITE_RE.finditer(raw):
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="WORD_SPLIT_CITATION",
                    line_number=ln,
                    message=f"Citation splits a word: '{sm.group(0)}'.",
                )
            )

        for nm in _NESTED_PAREN_CITE_RE.finditer(raw):
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="NESTED_PARENTHESES_CITATION",
                    line_number=ln,
                    message=f"Nested parentheses around citation: '{nm.group(0)}'.",
                )
            )

        for dm in _DECIMAL_ADJ_CITE_RE.finditer(raw):
            cite_tok = dm.group(1) or dm.group(2) or dm.group(3) or ""
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="DECIMAL_ADJACENT_CITATION",
                    line_number=ln,
                    message=f"Citation appears fused directly after decimal number: '{dm.group(0)}' (rewrite with period/space before '[{cite_tok}]').",
                )
            )

    res.checked_count = citations_seen + (1 if has_abstract else 0)
    res.metrics = {"citations_seen": citations_seen, "has_abstract": has_abstract}

    if not has_abstract and citations_seen == 0 and not res.findings:
        res.verdict = "VACUOUS"
        return res

    res.verdict = "FAIL" if res.findings else "PASS"
    return res


@dataclass
class _RefEntry:
    index: Optional[int]
    line_no: int
    raw: str
    lead_token: str
    year: Optional[str]
    doi: Optional[str]


def _parse_reference_entries(ref_lines: Sequence[tuple[int, str]]) -> list[_RefEntry]:
    entries: list[_RefEntry] = []
    auto_idx = 0
    for ln, raw in ref_lines:
        s = raw.strip()
        if not s:
            continue
        auto_idx += 1
        idx: Optional[int] = auto_idx
        body = s
        num_m = re.match(r"^(?:\[(\d+)\]|(\d+)\.)\s+(.+)$", s)
        if num_m:
            idx = int(num_m.group(1) or num_m.group(2))
            body = num_m.group(3).strip()

        ym = re.search(r"\b((?:19|20)\d{2})[a-z]?\b", body)
        year = ym.group(1) if ym else None
        dm = _DOI_RE.search(body)
        doi = dm.group(0).rstrip(".,;:]") if dm else None

        # Extract lead surname or institutional/software token before colon, comma, or year
        head = body[: ym.start()] if ym else body
        # Author-less / software entries like "RDKit: Open-source cheminformatics."
        colon_m = re.match(r"^([^\W\d_][A-Za-z0-9_\-\s]{1,30}?)\s*:\s+", head)
        if colon_m and "," not in colon_m.group(1):
            lead = colon_m.group(1).strip()
        else:
            comma_m = re.match(r"^\s*((?:van\s+der\s+|von\s+|de\s+|la\s+)?[^\W\d_]{2,}(?:[-'][^\W\d_]+)?)\s*(?:,|\b)", head, re.UNICODE)
            lead = comma_m.group(1).strip() if comma_m else ""
            # Handle Given Surname patterns when comma absent ("J. Müller 2020")
            if lead and len(lead) <= 2 and re.match(r"^[A-Z]\.?$", lead):
                m2 = re.match(r"^\s*(?:[^\W\d_]{1,2}\.?\s+)+([^\W\d_]{2,})", head, re.UNICODE)
                if m2:
                    lead = m2.group(1).strip()

        entries.append(
            _RefEntry(
                index=idx,
                line_no=ln,
                raw=s,
                lead_token=lead,
                year=year,
                doi=doi,
            )
        )
    return entries


def check_bidirectional_citations(text: str) -> SubCheckResult:
    """Verify body citations against ``## References`` handling accented & author-less entries."""
    res = SubCheckResult(name="bidirectional_citations")

    body_lines: list[tuple[int, str]] = []
    ref_lines: list[tuple[int, str]] = []
    in_refs = False
    for ln, raw in enumerate((text or "").splitlines(), start=1):
        hm = _HEADING_RE.match(raw)
        if hm:
            in_refs = bool(_REFERENCES_HEADING_RE.match(hm.group(2).strip()))
            continue
        if in_refs:
            ref_lines.append((ln, raw))
        else:
            body_lines.append((ln, raw))

    ref_entries = _parse_reference_entries(ref_lines)

    # Extract in-text author-year pairs, numeric brackets, and Pandoc citekeys
    cited_author_years: list[tuple[str, str, int, str]] = []
    cited_numbers: list[tuple[int, int]] = []
    cited_keys: list[tuple[str, int]] = []

    for ln, raw in body_lines:
        for pm in _PARENS_WITH_YEAR_RE.finditer(raw):
            for seg in pm.group(1).split(";"):
                seg_s = seg.strip()
                ym = re.search(r"\b((?:19|20)\d{2})[a-z]?\b", seg_s)
                if not ym:
                    continue
                prefix = seg_s[: ym.start()].strip()
                am = re.search(
                    r"\b((?:van\s+der\s+|von\s+|de\s+|la\s+)?[^\W\d_]{2,}(?:[-'][^\W\d_]+)?)(?=\s*(?:et\s+al|&|and\b|,|$))",
                    prefix,
                    re.UNICODE,
                )
                if am:
                    cited_author_years.append((am.group(1), ym.group(1), ln, seg_s))

        for nm in _NARRATIVE_CITE_RE.finditer(raw):
            cand = nm.group(1).strip()
            if cand.lower() not in {"fig", "figure", "table", "section", "chapter", "in", "on", "at", "by", "for"}:
                cited_author_years.append((cand, nm.group(2), ln, nm.group(0)))

        for bm in _BRACKET_NUM_CITE_RE.finditer(raw):
            for part in bm.group(1).split(","):
                part_s = part.strip()
                rm = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part_s)
                if rm:
                    lo, hi = int(rm.group(1)), int(rm.group(2))
                    for n in range(lo, min(hi + 1, lo + 50)):
                        cited_numbers.append((n, ln))
                elif part_s.isdigit():
                    cited_numbers.append((int(part_s), ln))

        for km in _PANDOC_KEY_RE.finditer(raw):
            cited_keys.append((km.group(1), ln))

    total_cites = len(cited_author_years) + len(cited_numbers) + len(cited_keys)
    res.checked_count = len(ref_entries) + total_cites
    res.metrics = {
        "reference_entries_count": len(ref_entries),
        "cited_author_years_count": len(cited_author_years),
        "cited_numbers_count": len(cited_numbers),
        "cited_pandoc_keys_count": len(cited_keys),
    }

    if not ref_entries and total_cites == 0:
        res.verdict = "VACUOUS"
        return res

    matched_ref_indices: set[int] = set()

    # Match author-year citations cleanly (exact Unicode lower AND ASCII-folded comparison)
    for author, year, ln, raw_cite in cited_author_years:
        a_low = author.lower().strip()
        a_fold = _fold_unicode(author)
        matched_any = False
        for i, ref in enumerate(ref_entries):
            r_lead_low = ref.lead_token.lower().strip()
            r_lead_fold = _fold_unicode(ref.lead_token)
            r_raw_fold = _fold_unicode(ref.raw)
            year_ok = (ref.year == year) if ref.year else True
            name_ok = (
                (r_lead_low == a_low or r_lead_fold == a_fold)
                or bool(re.search(rf"(?<![^\W\d_]){re.escape(a_fold)}(?![^\W\d_])", r_raw_fold))
            )
            if year_ok and name_ok:
                matched_ref_indices.add(i)
                matched_any = True
        if not matched_any:
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="CITED_NOT_IN_REFERENCES",
                    line_number=ln,
                    message=f"In-text citation '{raw_cite}' ({author}, {year}) missing from References.",
                )
            )

    # Match numeric bracket citations [1]
    by_num_idx = {ref.index: i for i, ref in enumerate(ref_entries) if ref.index is not None}
    for num, ln in cited_numbers:
        if num in by_num_idx:
            matched_ref_indices.add(by_num_idx[num])
        else:
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="CITED_NOT_IN_REFERENCES",
                    line_number=ln,
                    message=f"Numeric citation [{num}] has no matching entry in References.",
                )
            )

    # Match Pandoc citekeys @AuthorYear
    for key, ln in cited_keys:
        k_fold = _fold_unicode(key)
        ym = re.search(r"((?:19|20)\d{2})", key)
        k_year = ym.group(1) if ym else None
        k_author = _fold_unicode(key[: ym.start()]) if ym else k_fold
        matched_any = False
        for i, ref in enumerate(ref_entries):
            r_fold = _fold_unicode(ref.raw)
            if k_fold in r_fold or (k_author and k_author in r_fold and (not k_year or ref.year == k_year)):
                matched_ref_indices.add(i)
                matched_any = True
        if not matched_any:
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="CITED_NOT_IN_REFERENCES",
                    line_number=ln,
                    message=f"Pandoc citation key '@{key}' has no matching entry in References.",
                )
            )

    # Duplicate DOIs across References
    seen_dois: dict[str, list[_RefEntry]] = {}
    for ref in ref_entries:
        if ref.doi:
            seen_dois.setdefault(ref.doi.lower(), []).append(ref)
    for dup_doi, owners in seen_dois.items():
        if len(owners) > 1:
            for dup_ref in owners[1:]:
                res.findings.append(
                    IntegrityFinding(
                        check_name=res.name,
                        code="DUPLICATE_REFERENCE_DOI",
                        line_number=dup_ref.line_no,
                        message=f"Duplicate DOI '{dup_doi}' also appears in reference line {owners[0].line_no}.",
                    )
                )

    # Uncited reference entries
    if ref_entries:
        for i, ref in enumerate(ref_entries):
            if i not in matched_ref_indices:
                res.findings.append(
                    IntegrityFinding(
                        check_name=res.name,
                        code="UNCITED_REFERENCE",
                        line_number=ref.line_no,
                        message=f"Reference entry '{ref.lead_token or ref.raw[:40]}' ({ref.year or 'n.d.'}) is never cited in text.",
                    )
                )

    res.verdict = "FAIL" if res.findings else "PASS"
    return res


def _count_individual_citations(text_line: str) -> list[str]:
    tokens: list[str] = []
    for pm in _PARENS_WITH_YEAR_RE.finditer(text_line):
        for seg in pm.group(1).split(";"):
            if re.search(r"\b(?:19|20)\d{2}[a-z]?\b", seg):
                tokens.append(seg.strip())
    for nm in _NARRATIVE_CITE_RE.finditer(text_line):
        if nm.group(1).lower() not in {"fig", "figure", "table", "section", "chapter", "in", "on", "at", "by", "for"}:
            tokens.append(nm.group(0))
    for bm in _BRACKET_NUM_CITE_RE.finditer(text_line):
        for part in bm.group(1).split(","):
            part_s = part.strip()
            rm = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part_s)
            if rm:
                lo, hi = int(rm.group(1)), int(rm.group(2))
                for n in range(lo, min(hi + 1, lo + 50)):
                    tokens.append(f"[{n}]")
            elif part_s.isdigit():
                tokens.append(f"[{part_s}]")
    for km in _PANDOC_KEY_RE.finditer(text_line):
        tokens.append(f"@{km.group(1)}")
    return tokens


def check_citation_clusters(text: str, *, max_refs_per_sentence: int = 2) -> SubCheckResult:
    """Flag multi-reference citation clusters (> max_refs_per_sentence) needing clause-level splitting."""
    res = SubCheckResult(name="citation_clusters")
    _, body_lines, _ = _split_sections(text or "")
    sentences_checked = 0
    for ln, sec, raw in body_lines:
        stripped = raw.strip()
        if not stripped or _CAPTION_LINE_RE.match(stripped) or _ABSTRACT_HEADING_RE.match(sec):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])", stripped):
            s = sent.strip()
            if not s:
                continue
            sentences_checked += 1
            toks = _count_individual_citations(s)
            if len(toks) > max_refs_per_sentence:
                res.findings.append(
                    IntegrityFinding(
                        check_name=res.name,
                        code="CITATION_CLUSTER_OVERLOAD",
                        line_number=ln,
                        severity="warning",
                        message=(
                            f"Sentence contains {len(toks)} citations (limit={max_refs_per_sentence}: {toks}); "
                            "split by clause and assign exact study-claim attribution."
                        ),
                    )
                )
    res.checked_count = sentences_checked
    res.metrics = {"sentences_checked": sentences_checked, "max_refs_per_sentence": max_refs_per_sentence}
    if sentences_checked == 0:
        res.verdict = "VACUOUS"
    else:
        res.verdict = "FAIL" if res.findings else "PASS"
    return res


def check_first_appearance_order(text: str) -> SubCheckResult:
    """Verify numeric bracket citations follow strictly monotonic first-appearance order (1, 2, 3...)."""
    res = SubCheckResult(name="first_appearance_order")
    _, body_lines, _ = _split_sections(text or "")
    max_seen = 0
    seen_nums: set[int] = set()
    first_order: list[int] = []

    for ln, _sec, raw in body_lines:
        if _CAPTION_LINE_RE.match(raw):
            continue
        for bm in _BRACKET_NUM_CITE_RE.finditer(raw):
            for part in bm.group(1).split(","):
                part_s = part.strip()
                nums: list[int] = []
                rm = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part_s)
                if rm:
                    lo, hi = int(rm.group(1)), int(rm.group(2))
                    if hi >= lo and hi - lo <= 50:
                        nums = list(range(lo, hi + 1))
                elif part_s.isdigit():
                    nums = [int(part_s)]
                for n in nums:
                    if n not in seen_nums:
                        seen_nums.add(n)
                        first_order.append(n)
                        if n != max_seen + 1:
                            res.findings.append(
                                IntegrityFinding(
                                    check_name=res.name,
                                    code="CITATION_OUT_OF_FIRST_APPEARANCE_ORDER",
                                    line_number=ln,
                                    message=(
                                        f"Citation [{n}] first appears after max [{max_seen}] "
                                        f"(expected [{max_seen + 1}] under strict order-of-appearance numbering)."
                                    ),
                                )
                            )
                        if n > max_seen:
                            max_seen = n

    res.checked_count = len(first_order)
    res.metrics = {"first_appearance_sequence": first_order}
    if not first_order:
        res.verdict = "VACUOUS"
    else:
        res.verdict = "FAIL" if res.findings else "PASS"
    return res


_PLACEHOLDER_RE = re.compile(
    r"\[(?:TBD|TBA|TODO|XXX|ORCID|Author\s*\d*|Second\s+Author|First\s+Author|Co-?author\s*\d*|Author\s+Name|Affiliation|INSERT\b[^\]\n]*|PLACEHOLDER[^\]\n]*)\]"
    r"|\{\{[A-Za-z0-9_.\s-]{2,40}\}\}",
    re.IGNORECASE,
)


def check_unresolved_placeholders(text: str) -> SubCheckResult:
    """Detect unresolved author, ORCID, TBD/TODO, or template placeholders blocking final export."""
    res = SubCheckResult(name="unresolved_placeholders")
    lines = (text or "").splitlines()
    for ln, raw in enumerate(lines, start=1):
        for m in _PLACEHOLDER_RE.finditer(raw):
            res.findings.append(
                IntegrityFinding(
                    check_name=res.name,
                    code="UNRESOLVED_PLACEHOLDER",
                    line_number=ln,
                    message=f"Unresolved placeholder token '{m.group(0)}' blocks final export.",
                )
            )
    res.checked_count = len(lines)
    if not lines or not (text or "").strip():
        res.verdict = "VACUOUS"
    else:
        res.verdict = "FAIL" if res.findings else "PASS"
    return res


def adjudicate_integrity_findings(
    report: ManuscriptIntegrityReport,
    adjudications: Sequence[Any],
) -> dict[str, Any]:
    """Preserve raw tool findings verbatim alongside adjudicated dispositions (H37 / Rule 14)."""
    by_code_or_msg: dict[str, Any] = {}
    for adj in adjudications or []:
        if not isinstance(adj, dict):
            continue
        code_k = str(adj.get("code") or "").strip()
        line_k = str(adj.get("line_number") or "").strip()
        if code_k:
            by_code_or_msg[f"{code_k}:{line_k}"] = adj
            if not line_k:
                by_code_or_msg[code_k] = adj

    adjudicated_list: list[dict[str, Any]] = []
    remaining_errors = 0
    for f in report.findings:
        key_exact = f"{f.code}:{f.line_number or ''}"
        match = by_code_or_msg.get(key_exact) or by_code_or_msg.get(f.code)
        disp = str((match or {}).get("disposition") or "unresolved").lower()
        item = {
            **f.to_dict(),
            "disposition": disp,
            "adjudication_rationale": str((match or {}).get("rationale") or ""),
        }
        adjudicated_list.append(item)
        if disp not in {"false_positive", "waived", "resolved"}:
            remaining_errors += 1

    adj_verdict: TriStateVerdict = (
        "FAIL"
        if remaining_errors > 0
        else ("VACUOUS" if report.verdict == "VACUOUS" else "PASS")
    )
    return {
        "raw_verdict": report.verdict,
        "raw_finding_count": len(report.findings),
        "raw_findings": [f.to_dict() for f in report.findings],
        "adjudicated_verdict": adj_verdict,
        "unresolved_count": remaining_errors,
        "adjudicated_findings": adjudicated_list,
    }


def audit_manuscript_integrity(
    text: str,
    *,
    allow_abstract_citations: bool = False,
    check_order_of_appearance: bool = False,
    check_clusters: bool = False,
    max_refs_per_sentence: int = 2,
    check_placeholders: bool = False,
) -> ManuscriptIntegrityReport:
    """Run float-order, citation-placement, bidirectional citation, and optional Phase 5D checks."""
    float_res = check_float_order_and_citations(text)
    place_res = check_citation_placement(text, allow_abstract_citations=allow_abstract_citations)
    bidir_res = check_bidirectional_citations(text)

    checks = {
        float_res.name: float_res,
        place_res.name: place_res,
        bidir_res.name: bidir_res,
    }
    if check_order_of_appearance:
        ord_res = check_first_appearance_order(text)
        checks[ord_res.name] = ord_res
    if check_clusters:
        cl_res = check_citation_clusters(text, max_refs_per_sentence=max_refs_per_sentence)
        checks[cl_res.name] = cl_res
    if check_placeholders:
        ph_res = check_unresolved_placeholders(text)
        checks[ph_res.name] = ph_res

    vacuous = [name for name, sub in checks.items() if sub.verdict == "VACUOUS"]
    all_findings: list[IntegrityFinding] = []
    for sub in checks.values():
        all_findings.extend(sub.findings)

    if any(sub.verdict == "FAIL" for sub in checks.values()):
        verdict: TriStateVerdict = "FAIL"
    elif len(vacuous) == len(checks):
        verdict = "VACUOUS"
    else:
        verdict = "PASS"

    return ManuscriptIntegrityReport(
        verdict=verdict,
        checks=checks,
        vacuous_checks=vacuous,
        findings=all_findings,
    )
