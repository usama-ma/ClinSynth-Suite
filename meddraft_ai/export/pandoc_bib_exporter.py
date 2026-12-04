"""Pandoc + BibTeX (``.bib``) citation-key preserving exporter.

Preserves Pandoc citation keys (``[@AuthorYear]``) verbatim inside exported
Markdown while assembling a deduplicated verified ``.bib`` bibliography from
locked ``screening.db`` records, Zotero ``.bib`` exports, and/or live-verified
DOI/PMID metadata (``reference_verification_report.json``). Compiles ``.md`` +
``.bib`` via ``pandoc --citeproc`` with an optional ``--csl`` style to
``.docx``, falling back cleanly to ``python-docx`` when Pandoc is absent.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from meddraft_ai.export.create_docx import create_docx_from_markdown
from meddraft_ai.export.pandoc_converter import _apply_manuscript_style
from meddraft_ai.integrations.import_bridge import import_zotero
from meddraft_ai.screening.db import ScreeningDB

_CITEKEY_RE = re.compile(r"(?<![A-Za-z0-9._%+-])-?@([A-Za-z_][A-Za-z0-9_.:-]*)\b")
_YEAR_RE = re.compile(r"(19|20)\d{2}")


def _ascii_slug(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]", "", norm)


def _first_author_surname(authors: Sequence[str]) -> str:
    if not authors:
        return "Ref"
    first = str(authors[0] or "").strip()
    if not first:
        return "Ref"
    if "," in first:
        surname = first.split(",", 1)[0].strip()
    else:
        parts = first.split()
        surname = parts[-1] if parts else first
    cleaned = _ascii_slug(surname)
    return cleaned or "Ref"


def make_citation_key(
    authors: Sequence[str],
    year: Any,
    existing_keys: set[str],
    preferred_key: Optional[str] = None,
) -> str:
    """Create a unique ASCII Pandoc/BibTeX citation key (e.g. ``Smith2024``)."""
    base = ""
    if preferred_key:
        cleaned = re.sub(r"[^A-Za-z0-9_:-]", "", str(preferred_key).strip())
        if cleaned and cleaned[0].isalpha():
            base = cleaned

    if not base:
        surname = _first_author_surname(authors)
        ymatch = _YEAR_RE.search(str(year or ""))
        yr = ymatch.group(0) if ymatch else "nd"
        base = f"{surname}{yr}"

    candidate = base
    if candidate not in existing_keys:
        existing_keys.add(candidate)
        return candidate

    for suffix_ord in range(ord("a"), ord("z") + 1):
        cand = f"{base}{chr(suffix_ord)}"
        if cand not in existing_keys:
            existing_keys.add(cand)
            return cand

    idx = 1
    while f"{base}_{idx}" in existing_keys:
        idx += 1
    final_key = f"{base}_{idx}"
    existing_keys.add(final_key)
    return final_key


def extract_pandoc_citation_keys(markdown_text: str) -> list[str]:
    """Extract unique Pandoc citation keys (e.g. from ``[@AuthorYear]``) preserving order."""
    keys: list[str] = []
    seen: set[str] = set()
    for match in _CITEKEY_RE.finditer(markdown_text or ""):
        key = match.group(1).rstrip(".,;:")
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _escape_bib_value(val: str) -> str:
    cleaned = re.sub(r"\s+", " ", (val or "").strip())
    return cleaned.replace("{", "").replace("}", "")


@dataclass
class BibEntry:
    """Normalized BibTeX bibliography entry."""

    citekey: str
    entry_type: str = "article"
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: str = ""
    journal: str = ""
    volume: str = ""
    number: str = ""
    pages: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    url: str = ""
    verified: bool = False
    source: str = ""

    def to_bibtex(self) -> str:
        fields: list[tuple[str, str]] = []
        if self.authors:
            fields.append(("author", " and ".join(_escape_bib_value(a) for a in self.authors if a)))
        if self.title:
            fields.append(("title", "{" + _escape_bib_value(self.title) + "}"))
        if self.journal:
            fields.append(("journal", _escape_bib_value(self.journal)))
        if self.year:
            fields.append(("year", _escape_bib_value(str(self.year))))
        if self.volume:
            fields.append(("volume", _escape_bib_value(str(self.volume))))
        if self.number:
            fields.append(("number", _escape_bib_value(str(self.number))))
        if self.pages:
            fields.append(("pages", _escape_bib_value(str(self.pages))))
        if self.doi:
            fields.append(("doi", _escape_bib_value(self.doi)))
        if self.pmid:
            fields.append(("pmid", _escape_bib_value(str(self.pmid))))
        if self.pmcid:
            fields.append(("pmcid", _escape_bib_value(self.pmcid)))
        if self.url:
            fields.append(("url", _escape_bib_value(self.url)))

        lines = [f"@{self.entry_type}{{{self.citekey},"]
        for idx, (k, v) in enumerate(fields):
            comma = "," if idx < len(fields) - 1 else ""
            lines.append(f"  {k} = {{{v}}}{comma}")
        lines.append("}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_authors(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple)):
        return [str(a).strip() for a in raw if str(a).strip()]
    if isinstance(raw, str):
        txt = raw.strip()
        if txt.startswith("["):
            try:
                loaded = json.loads(txt)
                if isinstance(loaded, list):
                    return [str(a).strip() for a in loaded if str(a).strip()]
            except json.JSONDecodeError:
                pass
        if ";" in txt:
            return [a.strip() for a in txt.split(";") if a.strip()]
        return [txt] if txt else []
    return []


def entries_from_screening_db(
    db_path: Path | str,
    *,
    statuses: Sequence[str] = ("INCLUDED",),
    include_all_unique: bool = False,
) -> list[BibEntry]:
    """Load bibliography entries from locked ``screening.db`` records."""
    db = ScreeningDB(db_path)
    records = db.get_all_records(active_only=True)
    allowed = {s.strip().upper() for s in statuses}
    used_keys: set[str] = set()
    entries: list[BibEntry] = []

    for rec in records:
        status = str(rec.get("final_status") or "").strip().upper()
        if not include_all_unique and status not in allowed:
            continue
        authors = _normalize_authors(rec.get("authors"))
        year = str(rec.get("year") or "").strip()
        key = make_citation_key(
            authors,
            year,
            used_keys,
            preferred_key=rec.get("external_key"),
        )
        entries.append(
            BibEntry(
                citekey=key,
                title=str(rec.get("title") or "").strip(),
                authors=authors,
                year=year,
                journal=str(rec.get("journal") or "").strip(),
                volume=str(rec.get("volume") or "").strip(),
                number=str(rec.get("issue") or "").strip(),
                pages=str(rec.get("pages") or rec.get("start_page") or "").strip(),
                doi=str(rec.get("doi") or "").strip(),
                pmid=str(rec.get("pmid") or "").strip(),
                pmcid=str(rec.get("pmcid") or "").strip(),
                url=str(rec.get("url") or "").strip(),
                verified=bool(rec.get("ft_human_verified") or rec.get("ta_human_verified") or status == "INCLUDED"),
                source="screening.db",
            )
        )
    return entries


def entries_from_zotero_bib(bib_path: Path | str) -> list[BibEntry]:
    """Load verified bibliography entries from a Zotero/BetterBibTeX ``.bib`` export."""
    records = import_zotero(bib_path)
    used_keys: set[str] = set()
    entries: list[BibEntry] = []
    for rec in records:
        authors = _normalize_authors(rec.get("authors"))
        year = str(rec.get("year") or "").strip()
        key = make_citation_key(
            authors,
            year,
            used_keys,
            preferred_key=rec.get("external_key"),
        )
        entries.append(
            BibEntry(
                citekey=key,
                title=str(rec.get("title") or "").strip(),
                authors=authors,
                year=year,
                journal=str(rec.get("journal") or "").strip(),
                volume=str(rec.get("volume") or "").strip(),
                number=str(rec.get("issue") or "").strip(),
                pages=str(rec.get("pages") or "").strip(),
                doi=str(rec.get("doi") or "").strip(),
                pmid=str(rec.get("pmid") or "").strip(),
                pmcid=str(rec.get("pmcid") or "").strip(),
                url=str(rec.get("url") or "").strip(),
                verified=True,
                source="zotero",
            )
        )
    return entries


def entries_from_verified_metadata(
    items: Path | str | Mapping[str, Any] | Iterable[Mapping[str, Any]],
) -> list[BibEntry]:
    """Build ``BibEntry`` items from live-verified citation dicts or ``reference_verification_report.json``."""
    raw: Any = items
    if isinstance(items, (Path, str)):
        raw = json.loads(Path(items).read_text(encoding="utf-8-sig"))
    if isinstance(raw, Mapping):
        raw_list = raw.get("verified") or raw.get("citations") or []
    else:
        raw_list = list(raw or [])

    used_keys: set[str] = set()
    entries: list[BibEntry] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        if item.get("verified") is False:
            continue
        authors = _normalize_authors(item.get("authors"))
        year = str(item.get("year") or "").strip()
        pref = item.get("citekey") or item.get("key")
        key = make_citation_key(authors, year, used_keys, preferred_key=pref)
        entries.append(
            BibEntry(
                citekey=key,
                title=str(item.get("title") or "").strip(),
                authors=authors,
                year=year,
                journal=str(item.get("journal") or "").strip(),
                volume=str(item.get("volume") or "").strip(),
                number=str(item.get("issue") or item.get("number") or "").strip(),
                pages=str(item.get("pages") or "").strip(),
                doi=str(item.get("doi") or "").strip(),
                pmid=str(item.get("pmid") or "").strip(),
                pmcid=str(item.get("pmcid") or "").strip(),
                url=str(item.get("url") or "").strip(),
                verified=True,
                source=str(item.get("source") or "verified_metadata"),
            )
        )
    return entries


def merge_and_deduplicate_entries(entry_lists: Iterable[Sequence[BibEntry]]) -> list[BibEntry]:
    """Merge entries across sources, deduplicating by DOI/PMID/title+year with unique citekeys."""
    merged: list[BibEntry] = []
    seen_dois: set[str] = set()
    seen_pmids: set[str] = set()
    seen_titles: set[tuple[str, str]] = set()
    used_keys: set[str] = set()

    for group in entry_lists:
        for entry in group:
            doi_key = (entry.doi or "").strip().lower()
            pmid_key = (entry.pmid or "").strip()
            title_norm = re.sub(r"[^a-z0-9]+", "", (entry.title or "").lower())
            title_key = (title_norm, (entry.year or "").strip())

            if doi_key and doi_key in seen_dois:
                continue
            if pmid_key and pmid_key in seen_pmids:
                continue
            if title_norm and title_key in seen_titles:
                continue

            if doi_key:
                seen_dois.add(doi_key)
            if pmid_key:
                seen_pmids.add(pmid_key)
            if title_norm:
                seen_titles.add(title_key)

            unique_key = make_citation_key(
                entry.authors,
                entry.year,
                used_keys,
                preferred_key=entry.citekey,
            )
            cloned = BibEntry(**{**entry.to_dict(), "citekey": unique_key})
            merged.append(cloned)
    return merged


def write_bibtex_file(entries: Sequence[BibEntry], bib_path: Path | str) -> Path:
    """Serialize verified entries into a UTF-8 ``.bib`` bibliography file."""
    target = Path(bib_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(e.to_bibtex() for e in entries) + ("\n" if entries else "")
    target.write_text(body, encoding="utf-8")
    return target


def compile_markdown_with_bib(
    md_path: Path | str,
    bib_path: Path | str,
    output_docx_path: Path | str,
    *,
    csl_path: Optional[Path | str] = None,
    reference_doc: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Compile Markdown + ``.bib`` to DOCX using Pandoc ``--citeproc``, with fallback."""
    md_file = Path(md_path)
    bib_file = Path(bib_path)
    out_file = Path(output_docx_path)
    if not md_file.is_file():
        raise FileNotFoundError(f"Markdown file not found: {md_file}")
    if not bib_file.is_file():
        raise FileNotFoundError(f"BibTeX file not found: {bib_file}")
    if csl_path is not None and not Path(csl_path).is_file():
        raise FileNotFoundError(f"CSL style file not found: {csl_path}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    pandoc_bin = shutil.which("pandoc")
    warnings: list[str] = []

    if pandoc_bin:
        cmd = [
            pandoc_bin,
            str(md_file),
            "--citeproc",
            f"--bibliography={bib_file}",
        ]
        if csl_path is not None:
            cmd.append(f"--csl={Path(csl_path)}")
        if reference_doc is not None and Path(reference_doc).is_file():
            cmd.append(f"--reference-doc={Path(reference_doc)}")
        cmd.extend(["-o", str(out_file)])

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            if out_file.is_file():
                if reference_doc is None:
                    _apply_manuscript_style(out_file)
                return {
                    "success": True,
                    "engine": "pandoc",
                    "fallback_used": False,
                    "command": cmd,
                    "docx_path": str(out_file),
                    "warnings": warnings,
                }
        except subprocess.CalledProcessError as exc:
            warnings.append(f"Pandoc --citeproc failed ({exc.returncode}): {(exc.stderr or '').strip()}")
        except Exception as exc:
            warnings.append(f"Pandoc invocation failed: {exc}")
    else:
        warnings.append("Pandoc binary not found on PATH; used python-docx fallback without CSL citation rendering.")

    create_docx_from_markdown(str(md_file), str(out_file))
    return {
        "success": True,
        "engine": "python-docx-fallback",
        "fallback_used": True,
        "docx_path": str(out_file),
        "warnings": warnings,
    }


def export_manuscript_with_bib(
    md_path: Path | str,
    output_dir: Path | str,
    *,
    db_path: Optional[Path | str] = None,
    zotero_bib: Optional[Path | str] = None,
    reference_report: Optional[Path | str] = None,
    extra_entries: Optional[Sequence[BibEntry]] = None,
    csl_path: Optional[Path | str] = None,
    include_all_unique: bool = False,
    compile_docx: bool = True,
) -> dict[str, Any]:
    """Export citation-key-preserved Markdown, verified ``.bib``, and optional Pandoc DOCX."""
    src_md = Path(md_path)
    if not src_md.is_file():
        raise FileNotFoundError(f"Draft Markdown not found: {src_md}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_text = src_md.read_text(encoding="utf-8")

    sources: list[Sequence[BibEntry]] = []
    if db_path is not None and Path(db_path).is_file():
        sources.append(entries_from_screening_db(db_path, include_all_unique=include_all_unique))
    if zotero_bib is not None and Path(zotero_bib).is_file():
        sources.append(entries_from_zotero_bib(zotero_bib))
    if reference_report is not None and Path(reference_report).is_file():
        sources.append(entries_from_verified_metadata(reference_report))
    if extra_entries:
        sources.append(extra_entries)

    merged = merge_and_deduplicate_entries(sources)
    canonical_md = out_dir / f"{src_md.stem}.md"
    if canonical_md.resolve() != src_md.resolve():
        canonical_md.write_text(md_text, encoding="utf-8")

    bib_path = out_dir / f"{src_md.stem}.bib"
    write_bibtex_file(merged, bib_path)

    cited_keys = extract_pandoc_citation_keys(md_text)
    available_keys = {e.citekey for e in merged}
    resolved_keys = [k for k in cited_keys if k in available_keys]
    missing_keys = [k for k in cited_keys if k not in available_keys]

    compile_info: dict[str, Any] = {}
    if compile_docx:
        compile_info = compile_markdown_with_bib(
            canonical_md,
            bib_path,
            out_dir / f"{src_md.stem}.docx",
            csl_path=csl_path,
        )

    return {
        "success": True,
        "md_path": str(canonical_md),
        "bib_path": str(bib_path),
        "entry_count": len(merged),
        "cited_keys": cited_keys,
        "resolved_keys": resolved_keys,
        "missing_keys": missing_keys,
        "compile": compile_info,
    }
