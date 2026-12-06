"""No-silent-miss, encoding-safe, and text-normalization primitives.

Hardens all ClinSynth-Suite pipelines against silent substitution misses,
UTF-8 BOM column drops, typographic minus/superscript mismatches, and
substring reference deletion bugs.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

TriStateVerdict = Literal["PASS", "FAIL", "VACUOUS"]

DEFAULT_BIOMEDICAL_ENTITY_PATTERN = (
    r"(?<![A-Za-z0-9])("
    r"CYP\d+[A-Z]\d+(?:\*\d+)?"
    r"|s?CD\d+"
    r"|5-HT\d+[A-Z0-9]*"
    r"|HTR\d+[A-Z0-9]*"
    r"|NAT\d+"
    r"|ABC[BG]\d+"
    r"|UGT\d+[A-Z]\d+(?:\*\d+)?"
    r"|IDO\d+"
    r"|PDHA\d+"
    r"|NDUFV\d+"
    r"|(?:TPH|Tph)\d+"
    r"|SLC\d+[A-Z]\d+"
    r"|HLA-[A-Z]+\*\d+:\d+"
    r"|[A-Z]{2,}\d+[A-Z0-9]*(?:\*\d+)?"
    r")(?![A-Za-z0-9])"
)
DEFAULT_PVALUE_PATTERN = (
    r"(?<![A-Za-z0-9])(\*?[Pp]\*?\s*[=<>≤≥]\s*(?:0?\.\d+(?:[eE][+-]?\d+)?|\d+(?:\.\d+)?[eE][+-]?\d+))"
)

_SUPERSCRIPT_MAP = str.maketrans(
    {
        "\u00b9": "1",
        "\u00b2": "2",
        "\u00b3": "3",
        "\u2070": "0",
        "\u2074": "4",
        "\u2075": "5",
        "\u2076": "6",
        "\u2077": "7",
        "\u2078": "8",
        "\u2079": "9",
        "\u207a": "+",
        "\u207b": "-",
    }
)

_SCI_MANTISSA_RE = re.compile(
    r"([-−]?\d+(?:\.\d+)?)\s*[×xX*]\s*10\^?([⁺⁻+\-]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|(?:\^[+-]?\d+))"
)
_SCI_POW10_RE = re.compile(
    r"(?<![\w.])10\^?([⁺⁻+\-]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|(?:\^[+-]?\d+))"
)
_REMAINING_SUPER_RE = re.compile(r"[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_BIB_ENTRY_SPLIT_RE = re.compile(r"(?=@\w+\s*\{)")
_DOI_EXTRACT_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", re.IGNORECASE)


def sub_once(
    text: str,
    anchor: str,
    replacement: str,
    *,
    label: str = "",
    nbsp_tolerant: bool = False,
) -> str:
    """Replace ``anchor`` with ``replacement`` iff ``anchor`` occurs exactly once.

    Raises ``ValueError`` if ``anchor`` is empty, missing (0 matches), or
    ambiguous (>1 matches), eliminating silent no-op patch bugs. When
    ``nbsp_tolerant=True``, NBSP/thin/narrow spaces match ASCII spaces.
    """
    if not anchor:
        ctx = f" ({label})" if label else ""
        raise ValueError(f"sub_once anchor must be non-empty{ctx}.")
    if nbsp_tolerant:
        norm_anchor = anchor.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
        parts = norm_anchor.split(" ")
        pat = re.compile("[ \\u00a0\\u2009\\u202f]".join(re.escape(p) for p in parts))
        matches = list(pat.finditer(text or ""))
        count = len(matches)
        if count != 1:
            ctx = f" [{label}]" if label else ""
            raise ValueError(
                f"sub_once expected exactly 1 match for anchor{ctx}, found {count}: {anchor!r}"
            )
        m = matches[0]
        return text[: m.start()] + replacement + text[m.end() :]
    count = (text or "").count(anchor)
    if count != 1:
        ctx = f" [{label}]" if label else ""
        raise ValueError(
            f"sub_once expected exactly 1 match for anchor{ctx}, found {count}: {anchor!r}"
        )
    return text.replace(anchor, replacement, 1)


def _extract_column_names(df_or_headers: Any) -> list[str]:
    if hasattr(df_or_headers, "columns"):
        cols = getattr(df_or_headers, "columns")
        return [str(c) for c in list(cols)]
    if hasattr(df_or_headers, "fieldnames"):
        cols = getattr(df_or_headers, "fieldnames") or []
        return [str(c) for c in list(cols)]
    if isinstance(df_or_headers, str):
        return [df_or_headers]
    if isinstance(df_or_headers, Iterable):
        return [str(c) for c in df_or_headers]
    raise TypeError(f"Unsupported columns/headers object: {type(df_or_headers).__name__}")


def require_columns(
    df_or_headers: Any,
    required: Iterable[str],
    *,
    context: str = "",
) -> list[str]:
    """Assert that every required column name exists, banning silent drops."""
    req_list = [str(c) for c in required]
    available = _extract_column_names(df_or_headers)
    avail_set = set(available)
    missing = [col for col in req_list if col not in avail_set]
    if missing:
        bom_hits = [col for col in missing if f"\ufeff{col}" in avail_set]
        ctx = f" in {context}" if context else ""
        bom_note = (
            f" (UTF-8 BOM '\\ufeff' detected on {bom_hits}; read CSV with utf-8-sig)"
            if bom_hits
            else ""
        )
        raise ValueError(
            f"Missing required column(s){ctx}: {missing}. Available columns: {available}{bom_note}"
        )
    return req_list


def read_csv_safe(
    path: Path | str,
    *,
    required_columns: Optional[Iterable[str]] = None,
    delimiter: str = ",",
) -> list[dict[str, str]]:
    """Read a CSV file strictly with ``utf-8-sig`` (stripping BOM) and validate headers."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"CSV file not found: {fpath}")
    with fpath.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError(f"CSV file has no header row: {fpath}")
        if required_columns is not None:
            require_columns(fieldnames, required_columns, context=str(fpath))
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {
                str(k): (v if v is not None else "")
                for k, v in row.items()
                if k is not None
            }
            rows.append(cleaned)
    return rows


def _translate_exp(raw_exp: str) -> str:
    cleaned = raw_exp.lstrip("^").replace("\u2212", "-").translate(_SUPERSCRIPT_MAP)
    return cleaned


def normalize_scientific_text(text: str) -> str:
    """Normalize typographic minus (U+2212) and Unicode superscripts (U+00B9-B3, U+2070-79).

    Examples:
        - ``−7.749`` -> ``-7.749``
        - ``1.6 × 10⁻²`` -> ``1.6e-2``
        - ``3.5×10^-8`` -> ``3.5e-8``
        - ``10⁻⁴`` -> ``1e-4``
        - ``R² = 0.854`` -> ``R2 = 0.854``
    """
    if not text:
        return ""
    out = text.replace("\u2212", "-")
    out = out.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    out = _SCI_MANTISSA_RE.sub(lambda m: f"{m.group(1)}e{_translate_exp(m.group(2))}", out)
    out = _SCI_POW10_RE.sub(lambda m: f"1e{_translate_exp(m.group(1))}", out)
    out = _REMAINING_SUPER_RE.sub(lambda m: m.group(0).translate(_SUPERSCRIPT_MAP), out)
    return out


def _clean_doi_token(doi: str) -> str:
    d = (doi or "").strip()
    d = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", d, flags=re.IGNORECASE)
    d = re.sub(r"^doi:\s*", "", d, flags=re.IGNORECASE)
    return d.rstrip(".,;:]")


def safe_remove_reference(
    text: str,
    *,
    doi: Optional[str] = None,
    author_surname: Optional[str] = None,
    year: Optional[int | str] = None,
) -> tuple[str, int]:
    r"""Remove reference entries safely by DOI first, then strict Unicode surname boundaries.

    Never deletes substring surnames (removing ``Sun`` preserves ``Sung``) and
    supports accented Unicode letters (``[^\W\d_]``, e.g. ``Müller``, ``García``).
    Returns ``(updated_text, removed_count)``.
    """
    target_doi = _clean_doi_token(doi or "").lower()
    target_surname = (author_surname or "").strip()
    target_year = str(year).strip() if year is not None and str(year).strip() else ""

    if not target_doi and not target_surname:
        raise ValueError("safe_remove_reference requires at least one of 'doi' or 'author_surname'.")

    doi_pat = (
        re.compile(
            rf"(?<![A-Za-z0-9._-]){re.escape(target_doi)}(?![A-Za-z0-9_/;()-]|\.[A-Za-z0-9])",
            re.IGNORECASE,
        )
        if target_doi
        else None
    )
    surname_pat = (
        re.compile(rf"(?<![^\W\d_]){re.escape(target_surname)}(?![^\W\d_])", re.UNICODE)
        if target_surname
        else None
    )
    year_pat = re.compile(rf"(?<!\d){re.escape(target_year)}(?!\d)") if target_year else None

    def _entry_matches(entry: str) -> bool:
        if doi_pat is not None:
            if doi_pat.search(entry):
                return True
            # If the entry carries a different DOI explicitly, never delete by surname alone.
            if _DOI_EXTRACT_RE.search(entry):
                return False
        if surname_pat is not None and surname_pat.search(entry):
            if year_pat is None or year_pat.search(entry):
                return True
        return False

    # Case 1: BibTeX buffer containing @type{...} records
    if re.search(r"^\s*@\w+\s*\{", text or "", re.MULTILINE):
        chunks = [c for c in _BIB_ENTRY_SPLIT_RE.split(text) if c]
        kept: list[str] = []
        removed = 0
        for chunk in chunks:
            if chunk.lstrip().startswith("@") and _entry_matches(chunk):
                removed += 1
            else:
                kept.append(chunk)
        return "".join(kept).strip() + ("\n" if text.endswith("\n") and kept else ""), removed

    # Case 2: Line-based Markdown / plain bibliography
    lines = (text or "").splitlines(keepends=True)
    kept_lines: list[str] = []
    removed = 0
    for ln in lines:
        if ln.strip() and not ln.lstrip().startswith("#") and _entry_matches(ln):
            removed += 1
        else:
            kept_lines.append(ln)
    return "".join(kept_lines), removed


def _normalize_pvalue_token(raw: str) -> str:
    cleaned = re.sub(r"\*|\s+", "", raw or "").lower()
    return re.sub(r"([=<>≤≥])\.", r"\g<1>0.", cleaned)


@dataclass
class EntityDriftReport:
    """Result of comparing biomedical entities and P-values across a text edit."""

    verdict: TriStateVerdict = "VACUOUS"
    lost_entities: list[str] = field(default_factory=list)
    spurious_entities: list[str] = field(default_factory=list)
    lost_pvalues: list[str] = field(default_factory=list)
    spurious_pvalues: list[str] = field(default_factory=list)
    checked_entities: int = 0
    checked_pvalues: int = 0

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "passed": self.passed,
        }


def diff_entities_and_pvalues(
    baseline_text: str,
    edited_text: str,
    *,
    extra_entity_patterns: Sequence[str] = (),
    ignore_entities: Iterable[str] = (),
) -> EntityDriftReport:
    """Detect lost or spurious gene/biomarker symbols and P-values after an edit."""
    norm_base = normalize_scientific_text(baseline_text or "")
    norm_edit = normalize_scientific_text(edited_text or "")
    ignored = {str(x).strip().lower() for x in ignore_entities if str(x).strip()}

    ent_regexes = [re.compile(DEFAULT_BIOMEDICAL_ENTITY_PATTERN)]
    for pat in extra_entity_patterns:
        if pat and str(pat).strip():
            ent_regexes.append(re.compile(str(pat)))
    pval_regex = re.compile(DEFAULT_PVALUE_PATTERN)

    def _extract_entities(text_buf: str) -> Counter[str]:
        ctr: Counter[str] = Counter()
        for rx in ent_regexes:
            for m in rx.finditer(text_buf):
                tok = (m.group(1) if m.lastindex else m.group(0)).strip()
                if tok and tok.lower() not in ignored:
                    ctr[tok] += 1
        return ctr

    def _extract_pvals(text_buf: str) -> Counter[str]:
        ctr: Counter[str] = Counter()
        for m in pval_regex.finditer(text_buf):
            norm = _normalize_pvalue_token(m.group(1))
            if norm:
                ctr[norm] += 1
        return ctr

    base_ent = _extract_entities(norm_base)
    edit_ent = _extract_entities(norm_edit)
    base_p = _extract_pvals(norm_base)
    edit_p = _extract_pvals(norm_edit)

    lost_ent = sorted((base_ent - edit_ent).elements())
    spur_ent = sorted((edit_ent - base_ent).elements())
    lost_p = sorted((base_p - edit_p).elements())
    spur_p = sorted((edit_p - base_p).elements())

    checked_ent = sum(base_ent.values()) + sum(edit_ent.values())
    checked_p = sum(base_p.values()) + sum(edit_p.values())

    if lost_ent or spur_ent or lost_p or spur_p:
        verdict: TriStateVerdict = "FAIL"
    elif checked_ent == 0 and checked_p == 0:
        verdict = "VACUOUS"
    else:
        verdict = "PASS"

    return EntityDriftReport(
        verdict=verdict,
        lost_entities=lost_ent,
        spurious_entities=spur_ent,
        lost_pvalues=lost_p,
        spurious_pvalues=spur_p,
        checked_entities=checked_ent,
        checked_pvalues=checked_p,
    )


def _remap_numeric_citation_body(body: str, int_map: Mapping[int, int]) -> str:
    parts = [p.strip() for p in body.split(",")]
    remapped: list[str] = []
    for p in parts:
        rm = re.match(r"^(\d+)\s*([-–])\s*(\d+)$", p)
        if rm:
            a, dash, b = int(rm.group(1)), rm.group(2), int(rm.group(3))
            if any(k in int_map for k in range(a, b + 1)):
                vals = [int_map.get(k, k) for k in range(a, b + 1)]
                if vals and vals == list(range(vals[0], vals[0] + len(vals))):
                    remapped.append(f"{vals[0]}{dash}{vals[-1]}")
                else:
                    remapped.extend(str(v) for v in vals)
            else:
                remapped.append(p)
        elif p.isdigit():
            n = int(p)
            remapped.append(str(int_map.get(n, n)))
        else:
            remapped.append(p)
    return ", ".join(remapped)


def safe_renumber_citations(
    text: str,
    mapping: Mapping[int, int],
    *,
    citation_style: Literal["bracket", "superscript"] = "bracket",
    verify_entity_drift: bool = True,
) -> str:
    """Safely renumber explicit numeric citations without ever touching gene digits or P-values.

    Uses single-pass span rewriting on explicit ``[...]`` or ``<sup>...</sup>`` tokens only
    (so swap mappings such as ``{12: 4, 4: 12}`` never collide), then optionally runs
    :func:`diff_entities_and_pvalues` to confirm zero entity/P-value corruption.
    """
    int_map = {int(k): int(v) for k, v in (mapping or {}).items()}
    if not int_map:
        return text or ""

    src = text or ""
    if citation_style == "bracket":
        pat = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
        updated = pat.sub(lambda m: f"[{_remap_numeric_citation_body(m.group(1), int_map)}]", src)
    elif citation_style == "superscript":
        pat = re.compile(r"<sup>(\d+(?:\s*[-–,]\s*\d+)*)</sup>", re.IGNORECASE)
        updated = pat.sub(lambda m: f"<sup>{_remap_numeric_citation_body(m.group(1), int_map)}</sup>", src)
    else:
        raise ValueError(f"Unsupported citation_style: {citation_style!r}")

    if verify_entity_drift:
        drift = diff_entities_and_pvalues(src, updated)
        if not drift.passed:
            raise ValueError(
                "Entity/P-value drift detected during citation renumbering: "
                f"lost_entities={drift.lost_entities}, spurious_entities={drift.spurious_entities}, "
                f"lost_pvalues={drift.lost_pvalues}, spurious_pvalues={drift.spurious_pvalues}"
            )
    return updated
