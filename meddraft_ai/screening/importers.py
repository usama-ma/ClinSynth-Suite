"""Normalized bibliographic & trial-register importers for Stage 0 screening.

Supports exports from:
- PubMed (``.nbib`` MEDLINE / ``.csv``)
- Scopus (``.ris`` / ``.csv``)
- ScienceDirect (``.ris``)
- Google Scholar (``.ris`` / ``.csv``)
- ClinicalTrials.gov (``.csv`` / NCT ``.json`` — ALWAYS tagged ``source_type='register'``)

Every record is normalized to a canonical schema and tagged with ``source_name``
and ``source_type`` (``'database'`` vs ``'register'``) for PRISMA 2020 compliance.
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

from meddraft_ai.screening.db import ScreeningDB

_NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s\]\[;,\">]+)", re.IGNORECASE)
_PMID_RE = re.compile(r"(?:PMID[:\s]*)?(\d{5,10})", re.IGNORECASE)
_PMCID_RE = re.compile(r"\b(PMC\d{5,10})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2})\b")
_HTML_RE = re.compile(r"<[^>]+>")


def _clean_space(text: Optional[str]) -> str:
    if not text:
        return ""
    stripped = _HTML_RE.sub(" ", str(text))
    return re.sub(r"\s+", " ", stripped).strip()


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    val = str(raw).strip()
    val = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", val, flags=re.IGNORECASE)
    val = re.sub(r"^doi:\s*", "", val, flags=re.IGNORECASE)
    m = _DOI_RE.search(val)
    if m:
        val = m.group(1)
    val = val.strip().rstrip(".,;)]").lower()
    return val or None


def normalize_pmid(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    m = _PMID_RE.search(str(raw).strip())
    return m.group(1) if m else None


def normalize_pmcid(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    m = _PMCID_RE.search(str(raw).strip())
    return m.group(1).upper() if m else None


def extract_nct_id(*texts: Optional[str]) -> Optional[str]:
    for text in texts:
        if not text:
            continue
        m = _NCT_RE.search(str(text))
        if m:
            return m.group(1).upper()
    return None


def extract_start_page(pages_raw: Optional[str]) -> Optional[str]:
    if not pages_raw:
        return None
    cleaned = str(pages_raw).strip()
    m = re.match(r"^([A-Za-z]?\d+)", cleaned)
    return m.group(1).lower() if m else None


def normalize_first_author(authors: list[str] | tuple[str, ...] | None) -> Optional[str]:
    if not authors:
        return None
    first = _clean_space(authors[0])
    if not first:
        return None
    if "," in first:
        surname = first.split(",", 1)[0].strip()
    else:
        parts = first.split()
        # Handle "Smith J" / "Smith JA" vs "John Smith"
        if len(parts) >= 2 and len(parts[-1].replace(".", "")) <= 3 and parts[-1].isupper():
            surname = parts[0]
        elif len(parts) >= 2:
            surname = parts[-1]
        else:
            surname = parts[0]
    nfkd = unicodedata.normalize("NFKD", surname)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    norm = re.sub(r"[^a-z0-9]", "", ascii_only.lower())
    return norm or None


def extract_year(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    m = _YEAR_RE.search(str(raw))
    return m.group(1) if m else None


def split_authors(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    text = _clean_space(raw)
    if ";" in text:
        return [_clean_space(a) for a in text.split(";") if _clean_space(a)]
    # Handle "Smith J, Doe A" vs "Smith, J., Doe, A."
    if " and " in text:
        return [_clean_space(a) for a in re.split(r"\s+and\s+", text) if _clean_space(a)]
    if "," in text:
        parts = [_clean_space(p) for p in text.split(",") if _clean_space(p)]
        # If parts look like alternating Surname, Given initials -> pair them
        if len(parts) >= 2 and all(len(p) <= 6 for p in parts[1::2]):
            paired = []
            for idx in range(0, len(parts), 2):
                if idx + 1 < len(parts):
                    paired.append(f"{parts[idx]}, {parts[idx + 1]}")
                else:
                    paired.append(parts[idx])
            return paired
        return parts
    return [text]


def build_normalized_record(
    *,
    title: str,
    source_name: str,
    source_type: str = "database",
    abstract: Optional[str] = None,
    authors: Optional[list[str]] = None,
    year: Optional[str] = None,
    journal: Optional[str] = None,
    volume: Optional[str] = None,
    issue: Optional[str] = None,
    pages: Optional[str] = None,
    start_page: Optional[str] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    pmcid: Optional[str] = None,
    nct_id: Optional[str] = None,
    url: Optional[str] = None,
    pdf_path: Optional[str] = None,
    keywords: Optional[list[str]] = None,
    external_key: Optional[str] = None,
    raw_metadata: Optional[dict[str, Any]] = None,
    r1_decision: Optional[str] = None,
    r1_reason: Optional[str] = None,
    r2_decision: Optional[str] = None,
    r2_reason: Optional[str] = None,
    r2_source: Optional[str] = None,
) -> dict[str, Any]:
    auth_list = [_clean_space(a) for a in (authors or []) if _clean_space(a)]
    clean_title = _clean_space(title)
    clean_abstract = _clean_space(abstract) or None
    norm_doi = normalize_doi(doi)
    norm_pmid = normalize_pmid(pmid)
    norm_pmcid = normalize_pmcid(pmcid)
    resolved_nct = (
        (nct_id.upper() if nct_id and _NCT_RE.fullmatch(nct_id.strip()) else None)
        or extract_nct_id(nct_id, clean_title, clean_abstract, url, external_key)
    )
    resolved_pages = _clean_space(pages) or None
    resolved_start = start_page or extract_start_page(resolved_pages)
    resolved_source_type = "register" if source_name.lower() == "clinicaltrials.gov" else source_type
    if resolved_source_type not in {"database", "register", "other"}:
        resolved_source_type = "database"

    return {
        "external_key": external_key or norm_pmid or resolved_nct or norm_doi,
        "source_name": source_name,
        "source_type": resolved_source_type,
        "title": clean_title,
        "abstract": clean_abstract,
        "authors": auth_list,
        "first_author_norm": normalize_first_author(auth_list),
        "year": extract_year(year),
        "journal": _clean_space(journal) or None,
        "volume": _clean_space(volume) or None,
        "issue": _clean_space(issue) or None,
        "start_page": resolved_start,
        "pages": resolved_pages,
        "doi": norm_doi,
        "pmid": norm_pmid,
        "pmcid": norm_pmcid,
        "nct_id": resolved_nct,
        "url": _clean_space(url) or None,
        "pdf_path": str(pdf_path) if pdf_path else None,
        "keywords": [_clean_space(k) for k in (keywords or []) if _clean_space(k)],
        "raw_metadata": raw_metadata or {},
        "r1_decision": r1_decision,
        "r1_reason": r1_reason,
        "r2_decision": r2_decision,
        "r2_reason": r2_reason,
        "r2_source": r2_source,
    }


def parse_ris_records(
    content: str,
    *,
    source_name: str = "RIS",
    source_type: str = "database",
) -> list[dict[str, Any]]:
    """Parse RIS text (Scopus, ScienceDirect, Google Scholar, Covidence, Rayyan, DistillerSR)."""
    chunks = re.split(r"(?m)^\s*ER\s*-\s*$", content)
    results: list[dict[str, Any]] = []

    for chunk in chunks:
        if not chunk.strip():
            continue
        tags: list[tuple[str, str]] = []
        for line in chunk.splitlines():
            m = re.match(r"^\s*([A-Z0-9]{2})\s*-\s*(.*)$", line)
            if m:
                tags.append((m.group(1).upper(), m.group(2).strip()))
            elif tags and line.strip():
                prev_tag, prev_val = tags[-1]
                tags[-1] = (prev_tag, f"{prev_val} {line.strip()}".strip())

        if not tags:
            continue

        title = ""
        abstract_parts: list[str] = []
        authors: list[str] = []
        keywords: list[str] = []
        notes: list[str] = []
        year = None
        journal = None
        volume = None
        issue = None
        sp = None
        ep = None
        doi = None
        pmid = None
        pmcid = None
        url = None
        ext_id = None

        for tag, val in tags:
            if not val:
                continue
            if tag in ("TI", "T1") and not title:
                title = val
            elif tag in ("AB", "N2"):
                abstract_parts.append(val)
            elif tag in ("AU", "A1"):
                authors.append(val)
            elif tag in ("PY", "Y1", "DA") and not year:
                year = extract_year(val)
            elif tag in ("JO", "JF", "T2", "JA") and not journal:
                journal = val
            elif tag == "VL" and not volume:
                volume = val
            elif tag == "IS" and not issue:
                issue = val
            elif tag == "SP" and not sp:
                sp = val
            elif tag == "EP" and not ep:
                ep = val
            elif tag in ("DO", "DI", "L3"):
                doi = doi or normalize_doi(val)
            elif tag in ("AN", "ID"):
                ext_id = ext_id or val
                if val.isdigit():
                    pmid = pmid or val
            elif tag == "PM":
                pmid = pmid or normalize_pmid(val)
            elif tag in ("UR", "L1", "L2") and not url:
                url = val
            elif tag == "KW":
                keywords.append(val)
            elif tag in ("N1", "M3"):
                notes.append(val)
                if not doi and "doi" in val.lower():
                    doi = normalize_doi(val)
                if not pmid and "pmid" in val.lower():
                    pmid = normalize_pmid(val)
                if not pmcid and "pmc" in val.upper():
                    pmcid = normalize_pmcid(val)

        if not title:
            continue

        pages = f"{sp}-{ep}" if (sp and ep) else (sp or None)
        note_text = " | ".join(notes)
        results.append(
            build_normalized_record(
                title=title,
                source_name=source_name,
                source_type=source_type,
                abstract=" ".join(abstract_parts) if abstract_parts else None,
                authors=authors,
                year=year,
                journal=journal,
                volume=volume,
                issue=issue,
                pages=pages,
                start_page=extract_start_page(sp),
                doi=doi,
                pmid=pmid,
                pmcid=pmcid,
                nct_id=extract_nct_id(title, " ".join(abstract_parts), note_text, url),
                url=url,
                keywords=keywords,
                external_key=ext_id,
                raw_metadata={"notes": notes},
            )
        )
    return results


def parse_pubmed_nbib(content: str) -> list[dict[str, Any]]:
    """Parse PubMed MEDLINE ``.nbib`` exports (multi-line folded fields supported)."""
    entries = re.split(r"\n\s*\n", content.strip())
    results: list[dict[str, Any]] = []

    for entry in entries:
        if not entry.strip():
            continue
        fields: list[tuple[str, str]] = []
        for line in entry.splitlines():
            m = re.match(r"^([A-Z]{2,4})\s*-\s?(.*)$", line)
            if m:
                fields.append((m.group(1).strip(), m.group(2).strip()))
            elif fields and line.startswith((" ", "\t")):
                k, v = fields[-1]
                fields[-1] = (k, f"{v} {line.strip()}".strip())

        title = ""
        abstract_parts: list[str] = []
        authors: list[str] = []
        fau_authors: list[str] = []
        keywords: list[str] = []
        pmid = None
        pmcid = None
        doi = None
        year = None
        journal = None
        volume = None
        issue = None
        pages = None
        nct_id = None

        for tag, val in fields:
            if tag == "PMID":
                pmid = normalize_pmid(val)
            elif tag == "PMC":
                pmcid = normalize_pmcid(val)
            elif tag == "TI":
                title = f"{title} {val}".strip()
            elif tag == "AB":
                abstract_parts.append(val)
            elif tag == "FAU":
                fau_authors.append(val)
            elif tag == "AU":
                authors.append(val)
            elif tag == "DP" and not year:
                year = extract_year(val)
            elif tag == "JT" and not journal:
                journal = val
            elif tag == "TA" and not journal:
                journal = val
            elif tag == "VI" and not volume:
                volume = val
            elif tag == "IP" and not issue:
                issue = val
            elif tag == "PG" and not pages:
                pages = val
            elif tag in ("LID", "AID"):
                if "[doi]" in val.lower() or val.lower().startswith("10."):
                    doi = doi or normalize_doi(val.replace("[doi]", ""))
            elif tag in ("MH", "OT"):
                keywords.append(val)
            elif tag == "SI":
                nct_id = nct_id or extract_nct_id(val)

        if not title:
            continue

        chosen_authors = fau_authors or authors
        results.append(
            build_normalized_record(
                title=title,
                source_name="PubMed",
                source_type="database",
                abstract=" ".join(abstract_parts) if abstract_parts else None,
                authors=chosen_authors,
                year=year,
                journal=journal,
                volume=volume,
                issue=issue,
                pages=pages,
                doi=doi,
                pmid=pmid,
                pmcid=pmcid,
                nct_id=nct_id,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
                keywords=keywords,
                external_key=pmid,
            )
        )
    return results


def _row_lookup(row: dict[str, Any], candidates: tuple[str, ...]) -> Optional[str]:
    lowered_map = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand in lowered_map and lowered_map[cand] not in (None, ""):
            return str(lowered_map[cand]).strip()
    for cand in candidates:
        for k, v in lowered_map.items():
            if cand in k and v not in (None, ""):
                return str(v).strip()
    return None


def parse_pubmed_csv(content: str) -> list[dict[str, Any]]:
    """Parse PubMed CSV exports."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title",))
        if not title:
            continue
        pmid = _row_lookup(row, ("pmid",))
        results.append(
            build_normalized_record(
                title=title,
                source_name="PubMed",
                source_type="database",
                abstract=_row_lookup(row, ("abstract",)),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("publication year", "year", "create date")),
                journal=_row_lookup(row, ("journal/book", "journal", "source")),
                doi=_row_lookup(row, ("doi",)),
                pmid=pmid,
                pmcid=_row_lookup(row, ("pmcid", "pmc")),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
            )
        )
    return results


def parse_scopus_ris(content: str) -> list[dict[str, Any]]:
    return parse_ris_records(content, source_name="Scopus", source_type="database")


def parse_scopus_csv(content: str) -> list[dict[str, Any]]:
    """Parse Scopus CSV exports."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title",))
        if not title:
            continue
        sp = _row_lookup(row, ("page start",))
        ep = _row_lookup(row, ("page end",))
        pages = f"{sp}-{ep}" if (sp and ep) else (_row_lookup(row, ("pages",)) or sp)
        kw_raw = _row_lookup(row, ("author keywords", "index keywords", "keywords"))
        kws = [_clean_space(k) for k in re.split(r";|\|", kw_raw) if _clean_space(k)] if kw_raw else []
        results.append(
            build_normalized_record(
                title=title,
                source_name="Scopus",
                source_type="database",
                abstract=_row_lookup(row, ("abstract",)),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("year",)),
                journal=_row_lookup(row, ("source title", "journal")),
                volume=_row_lookup(row, ("volume",)),
                issue=_row_lookup(row, ("issue",)),
                pages=pages,
                start_page=extract_start_page(sp or pages),
                doi=_row_lookup(row, ("doi",)),
                pmid=_row_lookup(row, ("pubmed id", "pmid")),
                url=_row_lookup(row, ("link", "url")),
                keywords=kws,
                external_key=_row_lookup(row, ("eid", "doi")),
            )
        )
    return results


def parse_sciencedirect_ris(content: str) -> list[dict[str, Any]]:
    return parse_ris_records(content, source_name="ScienceDirect", source_type="database")


def parse_google_scholar_ris(content: str) -> list[dict[str, Any]]:
    return parse_ris_records(content, source_name="Google Scholar", source_type="database")


def parse_google_scholar_csv(content: str) -> list[dict[str, Any]]:
    """Parse Publish-or-Perish / Google Scholar CSV exports."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    results: list[dict[str, Any]] = []
    for row in reader:
        title = _row_lookup(row, ("title",))
        if not title:
            continue
        results.append(
            build_normalized_record(
                title=title,
                source_name="Google Scholar",
                source_type="database",
                abstract=_row_lookup(row, ("abstract", "snippet", "description")),
                authors=split_authors(_row_lookup(row, ("authors", "author"))),
                year=_row_lookup(row, ("year",)),
                journal=_row_lookup(row, ("source", "publication", "journal", "publisher")),
                volume=_row_lookup(row, ("volume",)),
                issue=_row_lookup(row, ("issue",)),
                pages=_row_lookup(row, ("pages",)),
                doi=_row_lookup(row, ("doi",)),
                url=_row_lookup(row, ("articleurl", "url", "link")),
            )
        )
    return results


def parse_clinicaltrials_csv(content: str) -> list[dict[str, Any]]:
    """Parse ClinicalTrials.gov CSV exports (always tagged ``source_type='register'``)."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    results: list[dict[str, Any]] = []
    for row in reader:
        nct = _row_lookup(row, ("nct number", "nct id", "nctid", "nct"))
        title = _row_lookup(row, ("study title", "brief title", "official title", "title"))
        if not title and not nct:
            continue
        title = title or str(nct)
        conditions = _row_lookup(row, ("conditions", "condition"))
        interventions = _row_lookup(row, ("interventions", "intervention"))
        summary = _row_lookup(row, ("brief summary", "summary", "abstract"))
        status = _row_lookup(row, ("study status", "status"))
        phase = _row_lookup(row, ("phases", "phase"))
        start_date = _row_lookup(row, ("start date", "first posted", "year"))
        url = _row_lookup(row, ("study url", "url")) or (
            f"https://clinicaltrials.gov/study/{nct.upper()}" if nct else None
        )
        abstract_parts = [p for p in (summary, f"Conditions: {conditions}" if conditions else "", f"Interventions: {interventions}" if interventions else "", f"Phase: {phase}; Status: {status}" if (phase or status) else "") if p]
        results.append(
            build_normalized_record(
                title=title,
                source_name="ClinicalTrials.gov",
                source_type="register",
                abstract=" | ".join(abstract_parts) if abstract_parts else None,
                authors=split_authors(_row_lookup(row, ("sponsors", "sponsor", "collaborators"))),
                year=extract_year(start_date),
                journal="ClinicalTrials.gov",
                nct_id=nct,
                url=url,
                external_key=nct.upper() if nct else None,
                raw_metadata={"status": status, "phase": phase},
            )
        )
    return results


def parse_clinicaltrials_json(content: str) -> list[dict[str, Any]]:
    """Parse ClinicalTrials.gov v2 JSON (search bundle, list of studies, or single NCT object)."""
    payload = json.loads(content.lstrip("\ufeff"))
    if isinstance(payload, dict) and "studies" in payload:
        studies = payload["studies"]
    elif isinstance(payload, list):
        studies = payload
    elif isinstance(payload, dict):
        studies = [payload]
    else:
        studies = []

    results: list[dict[str, Any]] = []
    for item in studies:
        if not isinstance(item, dict):
            continue
        if "protocolSection" in item:
            ps = item["protocolSection"]
            ident = ps.get("identificationModule", {})
            status_mod = ps.get("statusModule", {})
            desc_mod = ps.get("descriptionModule", {})
            cond_mod = ps.get("conditionsModule", {})
            arms_mod = ps.get("armsInterventionsModule", {})
            sponsor_mod = ps.get("sponsorCollaboratorsModule", {})
            design_mod = ps.get("designModule", {})

            nct = ident.get("nctId") or item.get("nct_id")
            title = ident.get("officialTitle") or ident.get("briefTitle") or nct or ""
            summary = desc_mod.get("briefSummary") or desc_mod.get("detailedDescription") or ""
            sponsor = (sponsor_mod.get("leadSponsor") or {}).get("name")
            phases = ", ".join(design_mod.get("phases") or [])
            status = status_mod.get("overallStatus")
            date_struct = status_mod.get("startDateStruct") or status_mod.get("studyFirstPostDateStruct") or {}
            year = extract_year(date_struct.get("date"))
            conditions = ", ".join(cond_mod.get("conditions") or [])
            interventions = ", ".join(
                iv.get("name", "") for iv in (arms_mod.get("interventions") or []) if iv.get("name")
            )
            abstract_parts = [
                p
                for p in (
                    summary,
                    f"Conditions: {conditions}" if conditions else "",
                    f"Interventions: {interventions}" if interventions else "",
                    f"Phase: {phases}; Status: {status}" if (phases or status) else "",
                )
                if p
            ]
            if not title:
                continue
            results.append(
                build_normalized_record(
                    title=title,
                    source_name="ClinicalTrials.gov",
                    source_type="register",
                    abstract=" | ".join(abstract_parts) if abstract_parts else None,
                    authors=[sponsor] if sponsor else [],
                    year=year,
                    journal="ClinicalTrials.gov",
                    nct_id=nct,
                    url=f"https://clinicaltrials.gov/study/{nct}" if nct else None,
                    external_key=nct,
                    raw_metadata={"status": status, "phases": phases},
                )
            )
        else:
            nct = item.get("nct_id") or item.get("nctId") or item.get("NCTId")
            title = item.get("title") or item.get("briefTitle") or item.get("officialTitle") or nct or ""
            if not title:
                continue
            results.append(
                build_normalized_record(
                    title=str(title),
                    source_name="ClinicalTrials.gov",
                    source_type="register",
                    abstract=item.get("abstract") or item.get("briefSummary") or item.get("summary"),
                    authors=item.get("authors") or ([item["sponsor"]] if item.get("sponsor") else []),
                    year=item.get("year") or extract_year(item.get("start_date")),
                    journal="ClinicalTrials.gov",
                    nct_id=nct,
                    url=item.get("url") or (f"https://clinicaltrials.gov/study/{nct}" if nct else None),
                    external_key=nct,
                )
            )
    return results


def _detect_source_from_filename_and_headers(path: Path, content: str) -> tuple[str, str]:
    name_low = path.name.lower()
    if any(tok in name_low for tok in ("clinicaltrials", "ctg", "nct")):
        return "ClinicalTrials.gov", "register"
    if "pubmed" in name_low or path.suffix.lower() == ".nbib":
        return "PubMed", "database"
    if "scopus" in name_low:
        return "Scopus", "database"
    if "sciencedirect" in name_low or "sd_" in name_low:
        return "ScienceDirect", "database"
    if "scholar" in name_low or "pop_" in name_low:
        return "Google Scholar", "database"

    first_lines = "\n".join(content.splitlines()[:8]).lower()
    if "nct number" in first_lines or "protocolsection" in first_lines or "nctid" in first_lines:
        return "ClinicalTrials.gov", "register"
    if "pmid-" in first_lines or re.search(r"(?m)^pmid\s*-", first_lines):
        return "PubMed", "database"
    if "eid" in first_lines and "source title" in first_lines:
        return "Scopus", "database"
    if "sciencedirect" in first_lines:
        return "ScienceDirect", "database"
    if "cites" in first_lines and "articleurl" in first_lines:
        return "Google Scholar", "database"
    return "Generic", "database"


def import_records_from_file(
    path: Path | str,
    source_name: Optional[str] = None,
    source_type: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Auto-detect export format and return normalized records tagged with ``source_name``/``source_type``."""
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig", errors="replace")
    detected_name, detected_type = _detect_source_from_filename_and_headers(p, content)
    eff_name = source_name or detected_name
    eff_type = "register" if eff_name.lower() == "clinicaltrials.gov" else (source_type or detected_type)

    suffix = p.suffix.lower()
    if suffix == ".nbib" or (suffix == ".txt" and re.search(r"(?m)^PMID\s*-", content)):
        return parse_pubmed_nbib(content)
    if suffix == ".json":
        return parse_clinicaltrials_json(content)
    if suffix == ".ris":
        return parse_ris_records(content, source_name=eff_name, source_type=eff_type)
    if suffix == ".csv":
        if eff_name.lower() == "clinicaltrials.gov":
            return parse_clinicaltrials_csv(content)
        if eff_name.lower() == "pubmed":
            return parse_pubmed_csv(content)
        if eff_name.lower() == "scopus":
            return parse_scopus_csv(content)
        if eff_name.lower() == "google scholar":
            return parse_google_scholar_csv(content)
        # Generic CSV fallback using Scopus/PubMed/Scholar-aware column matching
        reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
        records: list[dict[str, Any]] = []
        for row in reader:
            title = _row_lookup(row, ("title", "study title", "headline"))
            if not title:
                continue
            records.append(
                build_normalized_record(
                    title=title,
                    source_name=eff_name,
                    source_type=eff_type,
                    abstract=_row_lookup(row, ("abstract", "summary", "snippet")),
                    authors=split_authors(_row_lookup(row, ("authors", "author"))),
                    year=_row_lookup(row, ("year", "publication year", "date")),
                    journal=_row_lookup(row, ("journal", "source title", "source", "publication")),
                    volume=_row_lookup(row, ("volume",)),
                    issue=_row_lookup(row, ("issue",)),
                    pages=_row_lookup(row, ("pages",)),
                    doi=_row_lookup(row, ("doi",)),
                    pmid=_row_lookup(row, ("pmid", "pubmed id")),
                    nct_id=_row_lookup(row, ("nct", "nct_id", "nct number")),
                    url=_row_lookup(row, ("url", "link")),
                )
            )
        return records

    raise ValueError(f"Unsupported import file format: {p.suffix} ({p})")


def import_file_into_db(
    db: ScreeningDB,
    path: Path | str,
    source_name: Optional[str] = None,
    source_type: Optional[str] = None,
) -> list[int]:
    """Parse an export file and insert its records into ``screening.db``."""
    records = import_records_from_file(path, source_name=source_name, source_type=source_type)
    return db.insert_records(records)
