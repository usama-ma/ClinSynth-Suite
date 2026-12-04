"""File-based interoperability bridges for Covidence, Rayyan, DistillerSR, and Zotero.

Converts exports from external screening/reference platforms into the canonical
Stage 0 normalized record format (and inserts cleanly into ``screening.db``).
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Optional

from meddraft_ai.screening.db import ScreeningDB, normalize_ta_decision
from meddraft_ai.screening.importers import (
    _row_lookup,
    build_normalized_record,
    extract_nct_id,
    parse_ris_records,
    split_authors,
)

_RAYYAN_INCL_RE = re.compile(r"RAYYAN-INCLUSION:\s*(\{[^}]+\}|[^\n|;]+)", re.IGNORECASE)
_RAYYAN_EXCL_RE = re.compile(r"RAYYAN-EXCLUSION-REASONS:\s*([^\n|]+)", re.IGNORECASE)
_BIB_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,]+)\s*,(.*?)\n\s*\}", re.DOTALL)
_BIB_FIELD_RE = re.compile(
    r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\"|(\d+))",
    re.DOTALL,
)


def _map_external_decision(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    val = str(raw).strip().lower()
    if any(tok in val for tok in ("include", "included", "yes", "accept")):
        return "INCLUDE"
    if any(tok in val for tok in ("exclude", "excluded", "no", "reject")):
        return "EXCLUDE"
    if any(tok in val for tok in ("maybe", "unsure", "undecided", "conflict")):
        return "MAYBE"
    try:
        return normalize_ta_decision(raw)
    except ValueError:
        return None


def import_covidence(
    path: Path | str,
    preserve_decisions: bool = False,
) -> list[dict[str, Any]]:
    """Import Covidence CSV or RIS exports."""
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix.lower() == ".ris":
        return parse_ris_records(content, source_name="Covidence", source_type="database")

    reader = csv.DictReader(io.StringIO(content))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title",))
        if not title:
            continue
        decision = None
        reason = None
        if preserve_decisions:
            decision = _map_external_decision(
                _row_lookup(row, ("decision", "status", "covidence decision", "screening decision"))
            )
            reason = _row_lookup(row, ("exclusion reason", "reason", "notes"))
        results.append(
            build_normalized_record(
                title=title,
                source_name="Covidence",
                source_type="database",
                abstract=_row_lookup(row, ("abstract",)),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("published year", "year")),
                journal=_row_lookup(row, ("journal",)),
                volume=_row_lookup(row, ("volume",)),
                issue=_row_lookup(row, ("issue",)),
                pages=_row_lookup(row, ("pages",)),
                doi=_row_lookup(row, ("doi",)),
                pmid=_row_lookup(row, ("pubmed id", "pmid", "accession number")),
                url=_row_lookup(row, ("url",)),
                external_key=_row_lookup(row, ("covidence #", "covidence id", "study")),
                r1_decision=decision,
                r1_reason=reason,
            )
        )
    return results


def import_rayyan(
    path: Path | str,
    preserve_decisions: bool = False,
) -> list[dict[str, Any]]:
    """Import Rayyan CSV or RIS exports (parses ``RAYYAN-INCLUSION`` notes)."""
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix.lower() == ".ris":
        records = parse_ris_records(content, source_name="Rayyan", source_type="database")
        if preserve_decisions:
            for rec in records:
                notes = " ".join((rec.get("raw_metadata") or {}).get("notes") or [])
                inc_m = _RAYYAN_INCL_RE.search(notes)
                exc_m = _RAYYAN_EXCL_RE.search(notes)
                if inc_m:
                    rec["r1_decision"] = _map_external_decision(inc_m.group(1))
                if exc_m:
                    rec["r1_reason"] = exc_m.group(1).strip()
        return records

    reader = csv.DictReader(io.StringIO(content))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title",))
        if not title:
            continue
        notes = _row_lookup(row, ("notes",)) or ""
        decision = None
        reason = None
        if preserve_decisions:
            inc_m = _RAYYAN_INCL_RE.search(notes)
            exc_m = _RAYYAN_EXCL_RE.search(notes)
            decision = _map_external_decision(
                (inc_m.group(1) if inc_m else None)
                or _row_lookup(row, ("decision", "included", "status"))
            )
            reason = exc_m.group(1).strip() if exc_m else _row_lookup(row, ("exclusion reasons", "reason"))
        results.append(
            build_normalized_record(
                title=title,
                source_name="Rayyan",
                source_type="database",
                abstract=_row_lookup(row, ("abstract",)),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("year",)),
                journal=_row_lookup(row, ("journal",)),
                volume=_row_lookup(row, ("volume",)),
                issue=_row_lookup(row, ("issue",)),
                pages=_row_lookup(row, ("pages",)),
                doi=_row_lookup(row, ("doi",)),
                pmid=_row_lookup(row, ("pmid", "pubmed_id")),
                url=_row_lookup(row, ("url",)),
                external_key=_row_lookup(row, ("key",)),
                raw_metadata={"notes": notes},
                r1_decision=decision,
                r1_reason=reason,
            )
        )
    return results


def import_distillersr(
    path: Path | str,
    preserve_decisions: bool = False,
) -> list[dict[str, Any]]:
    """Import DistillerSR / Datarama CSV or RIS exports."""
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix.lower() == ".ris":
        return parse_ris_records(content, source_name="DistillerSR", source_type="database")

    reader = csv.DictReader(io.StringIO(content))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title", "ref title", "article title"))
        if not title:
            continue
        decision = None
        reason = None
        if preserve_decisions:
            decision = _map_external_decision(
                _row_lookup(row, ("level 1", "screening decision", "decision", "status"))
            )
            reason = _row_lookup(row, ("exclusion reason", "reason"))
        results.append(
            build_normalized_record(
                title=title,
                source_name="DistillerSR",
                source_type="database",
                abstract=_row_lookup(row, ("abstract",)),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("year", "pubyear")),
                journal=_row_lookup(row, ("journal", "publication")),
                volume=_row_lookup(row, ("volume",)),
                issue=_row_lookup(row, ("issue",)),
                pages=_row_lookup(row, ("pages",)),
                doi=_row_lookup(row, ("doi",)),
                pmid=_row_lookup(row, ("pmid", "pubmed id", "refid")),
                url=_row_lookup(row, ("url",)),
                external_key=_row_lookup(row, ("refid", "distillerid")),
                r1_decision=decision,
                r1_reason=reason,
            )
        )
    return results


def _resolve_zotero_pdf_path(
    raw_file_field: Optional[str],
    bib_dir: Path,
    pdf_root: Optional[Path],
) -> Optional[str]:
    """Parse Zotero BibTeX ``file`` fields like ``Full Text:files/12/paper.pdf:application/pdf``."""
    if not raw_file_field:
        return None
    candidates = [seg.strip() for seg in str(raw_file_field).split(";") if seg.strip()]
    search_bases = [b for b in (pdf_root, bib_dir) if b is not None]

    for seg in candidates:
        parts = seg.split(":")
        # Zotero format: label:path:mime  (on Windows path could start with C:\)
        if len(parts) >= 3 and parts[-1].lower().endswith("pdf"):
            path_part = ":".join(parts[1:-1]).strip()
        elif len(parts) == 2 and parts[1].lower().endswith(".pdf"):
            path_part = parts[1].strip()
        else:
            path_part = seg

        if not path_part:
            continue
        # Unescape Zotero BibTeX backslashes like \: or \_
        path_part = path_part.replace(r"\:", ":").replace(r"\_", "_")
        p = Path(path_part)
        if p.is_absolute() and p.exists():
            return str(p)
        for base in search_bases:
            joined = (base / path_part).resolve()
            if joined.exists():
                return str(joined)
        # If relative file isn't on disk yet, preserve normalized relative path
        if path_part.lower().endswith(".pdf"):
            return str((pdf_root or bib_dir) / path_part)
    return None


def _parse_bibtex_fallback(content: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for match in _BIB_ENTRY_RE.finditer(content):
        citekey = match.group(2).strip()
        body = match.group(3)
        entry: dict[str, str] = {"ID": citekey}
        for fm in _BIB_FIELD_RE.finditer(body):
            key = fm.group(1).strip().lower()
            val = fm.group(2) if fm.group(2) is not None else (fm.group(3) if fm.group(3) is not None else fm.group(4))
            entry[key] = re.sub(r"\s+", " ", (val or "").replace("{", "").replace("}", "")).strip()
        entries.append(entry)
    return entries


def import_zotero(
    bib_path: Path | str,
    pdf_root: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Import Zotero ``.bib`` (or Better BibTeX) exports along with attached PDF paths."""
    p = Path(bib_path)
    content = p.read_text(encoding="utf-8-sig", errors="replace")
    pdf_base = Path(pdf_root) if pdf_root else p.parent

    entries: list[dict[str, Any]]
    try:
        import bibtexparser  # type: ignore

        db = bibtexparser.loads(content)
        entries = list(db.entries)
    except Exception:
        entries = _parse_bibtex_fallback(content)

    results: list[dict[str, Any]] = []
    for entry in entries:
        low = {str(k).lower(): v for k, v in entry.items()}
        title = str(low.get("title") or "").replace("{", "").replace("}", "").strip()
        if not title:
            continue
        raw_authors = str(low.get("author") or "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", raw_authors) if a.strip()]
        kw_raw = str(low.get("keywords") or "")
        keywords = [k.strip() for k in re.split(r",|;", kw_raw) if k.strip()]
        pdf_path = _resolve_zotero_pdf_path(low.get("file"), p.parent, pdf_base)
        abstract = low.get("abstract")
        note = low.get("note") or ""
        results.append(
            build_normalized_record(
                title=title,
                source_name="Zotero",
                source_type="database",
                abstract=abstract,
                authors=authors,
                year=low.get("year"),
                journal=low.get("journal") or low.get("booktitle"),
                volume=low.get("volume"),
                issue=low.get("number"),
                pages=low.get("pages"),
                doi=low.get("doi"),
                pmid=low.get("pmid"),
                pmcid=low.get("pmcid"),
                nct_id=extract_nct_id(title, abstract, note, low.get("url")),
                url=low.get("url"),
                pdf_path=pdf_path,
                keywords=keywords,
                external_key=low.get("id") or low.get("citekey"),
            )
        )
    return results


def import_from_external_tool(
    tool: str,
    path: Path | str,
    *,
    preserve_decisions: bool = False,
    pdf_root: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Dispatch external review/reference export by tool name."""
    norm = (tool or "").strip().lower()
    if norm == "covidence":
        return import_covidence(path, preserve_decisions=preserve_decisions)
    if norm == "rayyan":
        return import_rayyan(path, preserve_decisions=preserve_decisions)
    if norm in ("distillersr", "distiller", "datarama"):
        return import_distillersr(path, preserve_decisions=preserve_decisions)
    if norm == "zotero":
        return import_zotero(path, pdf_root=pdf_root)
    raise ValueError(
        f"Unsupported external tool {tool!r}. Supported: covidence, rayyan, distillersr, zotero."
    )


def import_external_into_db(
    db: ScreeningDB,
    tool: str,
    path: Path | str,
    *,
    preserve_decisions: bool = False,
    pdf_root: Optional[Path | str] = None,
) -> list[int]:
    records = import_from_external_tool(
        tool,
        path,
        preserve_decisions=preserve_decisions,
        pdf_root=pdf_root,
    )
    return db.insert_records(records)
