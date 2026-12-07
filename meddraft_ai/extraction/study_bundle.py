"""Multi-File Study Evidence Bundles & Legal Open-Access PDF Acquisition (Stage 0.5 / Stage 1).

Groups primary article PDFs with their Supplementary Materials, Protocols/SAPs,
ClinicalTrials.gov registry JSONs, and Errata/Corrections into unified
``CachedPDFParse`` payloads so quote verification works seamlessly across all files.

Also provides a strictly legal Open-Access PDF resolver (Europe PMC / PMC &
Unpaywall APIs only — zero paywall bypass).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import openpyxl
from docx import Document

from meddraft_ai.extraction.parse_cache import (
    CachedPDFParse,
    DoclingParseCache,
    compute_pdf_sha256,
)

_SUPP_RE = re.compile(
    r"(?:supp(?:lement(?:ary)?)?|appendix|appendices|protocol|sap|statistical[_\s-]*analysis|table[_\s-]*s\d+|datasheet|extra)",
    re.IGNORECASE,
)
_ERRATUM_RE = re.compile(r"(?:errat(?:um|a)|corrigend(?:um|a)|correction|retraction|addendum)", re.IGNORECASE)
_SUPPORTED_EXTS = {".pdf", ".docx", ".csv", ".tsv", ".xlsx", ".xls", ".txt", ".md", ".json"}


@dataclass
class StudyEvidenceBundle:
    """All discovered source evidence files belonging to a single included study."""

    study_id: str
    primary_pdf: Optional[Path] = None
    supplement_paths: list[Path] = field(default_factory=list)
    erratum_paths: list[Path] = field(default_factory=list)
    registry_json: Optional[dict[str, Any]] = None
    registry_json_path: Optional[Path] = None

    def all_files(self) -> list[Path]:
        files: list[Path] = []
        if self.primary_pdf:
            files.append(self.primary_pdf)
        files.extend(self.supplement_paths)
        files.extend(self.erratum_paths)
        if self.registry_json_path:
            files.append(self.registry_json_path)
        return files

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "primary_pdf": str(self.primary_pdf) if self.primary_pdf else None,
            "supplement_paths": [str(p) for p in self.supplement_paths],
            "erratum_paths": [str(p) for p in self.erratum_paths],
            "registry_json_path": str(self.registry_json_path) if self.registry_json_path else None,
            "has_registry_json": self.registry_json is not None,
        }


def _classify_file_into_bundle(bundle: StudyEvidenceBundle, path: Path) -> None:
    name = path.name
    suf = path.suffix.lower()
    if suf not in _SUPPORTED_EXTS:
        return
    if suf == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                bundle.registry_json = payload
                bundle.registry_json_path = path
        except Exception:
            pass
        return
    if _ERRATUM_RE.search(name):
        bundle.erratum_paths.append(path)
        return
    if _SUPP_RE.search(name):
        bundle.supplement_paths.append(path)
        return
    if suf == ".pdf" and bundle.primary_pdf is None:
        bundle.primary_pdf = path
        return
    # Any additional PDF/DOCX/CSV/XLSX in the same study folder defaults to supplement
    bundle.supplement_paths.append(path)


def _loose_study_id_from_filename(path: Path) -> str:
    stem = path.stem
    if "__" in stem:
        return stem.split("__", 1)[0].strip()
    cleaned = re.sub(
        r"(?:[_-]?(?:main|primary|fulltext|supp(?:lement(?:ary)?)?|appendix|protocol|sap|erratum|correction|corrigendum|registry))$",
        "",
        stem,
        flags=re.IGNORECASE,
    ).strip(" _-")
    return cleaned or stem


def discover_study_bundles(root_dir: Path | str) -> list[StudyEvidenceBundle]:
    """Discover per-study multi-file bundles inside subdirectories and prefix-grouped loose files."""
    root = Path(root_dir)
    if not root.is_dir():
        return []

    bundles: dict[str, StudyEvidenceBundle] = {}

    # 1. Folder-per-study layout (e.g., studies/Smith_2022/main.pdf, supplement.docx)
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            sid = child.name.strip()
            bundle = bundles.setdefault(sid, StudyEvidenceBundle(study_id=sid))
            subfiles = sorted([p for p in child.rglob("*") if p.is_file()])
            # Prefer PDF without supp/erratum keywords (and largest size if multiple) as primary_pdf
            candidate_main_pdfs = [
                p
                for p in subfiles
                if p.suffix.lower() == ".pdf"
                and not _SUPP_RE.search(p.name)
                and not _ERRATUM_RE.search(p.name)
            ]
            if candidate_main_pdfs:
                candidate_main_pdfs.sort(key=lambda p: (-int("main" in p.stem.lower()), -p.stat().st_size, p.name))
                bundle.primary_pdf = candidate_main_pdfs[0]
            for f in subfiles:
                if f == bundle.primary_pdf:
                    continue
                _classify_file_into_bundle(bundle, f)

    # 2. Prefix-grouped flat files directly in root_dir
    flat_files = sorted([p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")])
    if flat_files:
        flat_groups: dict[str, list[Path]] = {}
        for f in flat_files:
            if f.suffix.lower() in _SUPPORTED_EXTS:
                sid = _loose_study_id_from_filename(f)
                flat_groups.setdefault(sid, []).append(f)
        for sid, flist in sorted(flat_groups.items()):
            bundle = bundles.setdefault(sid, StudyEvidenceBundle(study_id=sid))
            flist_sorted = sorted(
                flist,
                key=lambda p: (
                    0 if (p.suffix.lower() == ".pdf" and not _SUPP_RE.search(p.name) and not _ERRATUM_RE.search(p.name)) else 1,
                    p.name,
                ),
            )
            for f in flist_sorted:
                _classify_file_into_bundle(bundle, f)

    return [bundles[k] for k in sorted(bundles)]


def _read_supplement_text_pages(path: Path) -> dict[int, str]:
    """Read non-PDF supplemental files cleanly into synthetic numbered pages."""
    suf = path.suffix.lower()
    if suf == ".docx":
        doc = Document(path)
        parts: list[str] = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for t_idx, tbl in enumerate(doc.tables, start=1):
            parts.append(f"[DOCX Table {t_idx}]")
            for row in tbl.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return {1: "\n".join(parts)} if parts else {}
    if suf in {".csv", ".tsv"}:
        delim = "\t" if suf == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh, delimiter=delim)
            rows = [" | ".join(r) for r in reader if any(cell.strip() for cell in r)]
        return {1: "\n".join(rows)} if rows else {}
    if suf in {".xlsx", ".xls"}:
        wb = openpyxl.load_workbook(path, data_only=True)
        pages: dict[int, str] = {}
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            lines = [f"[Sheet: {sheet_name}]"]
            for row in ws.iter_rows(values_only=True):
                if any(v is not None and str(v).strip() for v in row):
                    lines.append(" | ".join("" if v is None else str(v) for v in row))
            pages[idx] = "\n".join(lines)
        return pages
    if suf == ".json":
        return {1: path.read_text(encoding="utf-8-sig")}
    txt = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    return {1: txt} if txt else {}


def build_bundled_cached_parse(
    bundle: StudyEvidenceBundle,
    *,
    parse_cache: Optional[DoclingParseCache] = None,
    parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    force_reparse: bool = False,
) -> CachedPDFParse:
    """Merge primary PDF + supplements + errata + registry JSON into one ``CachedPDFParse``."""
    merged_pages: dict[int, str] = {}
    merged_tables: list[dict[str, Any]] = []
    merged_imrad: dict[str, Any] = {}
    bundle_hashes: list[str] = []
    source_files: list[str] = []
    next_page = 1

    def _consume_pdf(pdf_path: Path, tag: str) -> None:
        nonlocal next_page
        source_files.append(str(pdf_path))
        bundle_hashes.append(compute_pdf_sha256(pdf_path))
        if parse_cache is not None:
            parsed = parse_cache.get_or_parse(pdf_path, force_reparse=force_reparse, parser_fn=parser_fn)
        elif parser_fn is not None:
            raw = parser_fn(pdf_path)
            parsed = CachedPDFParse(
                pdf_hash=bundle_hashes[-1],
                source_path=str(pdf_path),
                page_texts={int(k): str(v) for k, v in (raw.get("page_texts") or {}).items()},
                tables_data=list(raw.get("tables_data") or []),
                imrad_chunks=dict(raw.get("imrad_chunks") or {}),
                metadata=dict(raw.get("metadata") or {}),
                markdown=str(raw.get("markdown") or ""),
            )
        else:
            from meddraft_ai.extraction.pdf_reader import PDFReader

            reader = PDFReader(pdf_path)
            raw_pages = reader.extract_text_by_page()
            parsed = CachedPDFParse(
                pdf_hash=bundle_hashes[-1],
                source_path=str(pdf_path),
                page_texts={int(k): str(v) for k, v in raw_pages.items()},
                metadata=reader.extract_metadata(),
            )

        if tag == "PRIMARY":
            for k, v in parsed.imrad_chunks.items():
                merged_imrad[k] = v
        else:
            bucket_key = "errata" if tag == "ERRATUM" else "supplements"
            existing = str(merged_imrad.get(bucket_key) or "").strip()
            addition = f"[{tag}: {pdf_path.name}]\n{parsed.full_text()}"
            merged_imrad[bucket_key] = f"{existing}\n\n{addition}".strip() if existing else addition

        for orig_p in sorted(parsed.page_texts):
            prefix = "" if tag == "PRIMARY" else f"[{tag}: {pdf_path.name} | Orig p.{orig_p}]\n"
            merged_pages[next_page] = f"{prefix}{parsed.page_texts[orig_p]}".strip()
            next_page += 1
        merged_tables.extend(parsed.tables_data)

    if bundle.primary_pdf and bundle.primary_pdf.is_file():
        _consume_pdf(bundle.primary_pdf, "PRIMARY")

    for supp in bundle.supplement_paths:
        if not supp.is_file():
            continue
        if supp.suffix.lower() == ".pdf":
            _consume_pdf(supp, "SUPPLEMENT")
        else:
            source_files.append(str(supp))
            bundle_hashes.append(hashlib.sha256(supp.read_bytes()).hexdigest())
            spages = _read_supplement_text_pages(supp)
            supp_parts: list[str] = []
            for p_idx in sorted(spages):
                block = f"[SUPPLEMENT: {supp.name} | Part {p_idx}]\n{spages[p_idx]}"
                merged_pages[next_page] = block
                supp_parts.append(block)
                next_page += 1
            if supp_parts:
                prev = str(merged_imrad.get("supplements") or "").strip()
                merged_imrad["supplements"] = (prev + "\n\n" + "\n\n".join(supp_parts)).strip()

    for err in bundle.erratum_paths:
        if not err.is_file():
            continue
        if err.suffix.lower() == ".pdf":
            _consume_pdf(err, "ERRATUM")
        else:
            source_files.append(str(err))
            bundle_hashes.append(hashlib.sha256(err.read_bytes()).hexdigest())
            epages = _read_supplement_text_pages(err)
            for p_idx in sorted(epages):
                block = f"[ERRATUM: {err.name}]\n{epages[p_idx]}"
                merged_pages[next_page] = block
                merged_imrad["errata"] = (str(merged_imrad.get("errata") or "") + "\n\n" + block).strip()
                next_page += 1

    if bundle.registry_json is not None:
        reg_str = json.dumps(bundle.registry_json, indent=2, ensure_ascii=False)
        merged_pages[next_page] = f"[REGISTRY_RECORD]\n{reg_str}"
        merged_imrad["registry"] = reg_str
        next_page += 1

    combined_hash = hashlib.sha256("|".join(bundle_hashes).encode("utf-8")).hexdigest()
    primary_str = str(bundle.primary_pdf) if bundle.primary_pdf else (source_files[0] if source_files else "")
    md_text = "\n\n".join(merged_pages[p] for p in sorted(merged_pages))
    return CachedPDFParse(
        pdf_hash=combined_hash,
        source_path=primary_str,
        page_texts=merged_pages,
        tables_data=merged_tables,
        imrad_chunks=merged_imrad,
        metadata={
            "study_id": bundle.study_id,
            "bundle_file_count": len(source_files),
            "bundle_files": source_files,
        },
        markdown=md_text,
        parser_backend="study_bundle",
    )


def _default_get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "ClinSynth-Suite/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_download_file(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "ClinSynth-Suite/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = resp.read()
    if not data:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


def resolve_open_access_pdfs(
    studies: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path | str,
    email: Optional[str] = None,
    http_get_json: Optional[Callable[[str], dict[str, Any]]] = None,
    http_download: Optional[Callable[[str, Path], bool]] = None,
) -> list[dict[str, Any]]:
    """Resolve and download legal Open-Access PDFs via Europe PMC / Unpaywall only.

    Never bypasses paywalls; marks closed-access items cleanly as ``CLOSED_OR_MANUAL_REQUIRED``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    getter = http_get_json or _default_get_json
    downloader = http_download or _default_download_file

    results: list[dict[str, Any]] = []
    for st in studies:
        sid = str(st.get("study_id") or st.get("record_id") or "Study").strip()
        doi = str(st.get("doi") or "").strip()
        pmcid = str(st.get("pmcid") or "").strip()
        pmid = str(st.get("pmid") or "").strip()

        pdf_url: Optional[str] = None
        oa_source: Optional[str] = None

        # 1. Europe PMC API (legal OA repository lookup via PMCID or PMID)
        query_term = f"PMCID:{pmcid}" if pmcid else (f"EXT_ID:{pmid}" if pmid else "")
        if query_term:
            epmc_url = (
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
                f"query={urllib.parse.quote(query_term)}&format=json&resultType=core"
            )
            try:
                epmc_data = getter(epmc_url)
                res_list = ((epmc_data.get("resultList") or {}).get("result") or [])
                if res_list and isinstance(res_list[0], Mapping):
                    ft_urls = ((res_list[0].get("fullTextUrlList") or {}).get("fullTextUrl") or [])
                    for entry in ft_urls:
                        if (
                            isinstance(entry, Mapping)
                            and str(entry.get("documentStyle") or "").lower() == "pdf"
                            and str(entry.get("availabilityCode") or "").upper() in {"OA", "F"}
                            and entry.get("url")
                        ):
                            pdf_url = str(entry["url"]).strip()
                            oa_source = "europe_pmc"
                            break
            except Exception:
                pass

        # 2. Unpaywall API (legal OA discovery by DOI when email is supplied)
        if not pdf_url and doi and email:
            upw_url = (
                f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}"
                f"?email={urllib.parse.quote(email)}"
            )
            try:
                upw_data = getter(upw_url)
                if upw_data.get("is_oa"):
                    best = upw_data.get("best_oa_location") or {}
                    cand = best.get("url_for_pdf") or best.get("url")
                    if cand and (best.get("url_for_pdf") or str(cand).lower().endswith(".pdf")):
                        pdf_url = str(cand).strip()
                        oa_source = "unpaywall"
            except Exception:
                pass

        safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", sid) or "Study"
        dest_path = out_dir / f"{safe_sid}.pdf"
        downloaded_path: Optional[str] = None
        status = "CLOSED_OR_MANUAL_REQUIRED"

        if pdf_url:
            try:
                if downloader(pdf_url, dest_path):
                    downloaded_path = str(dest_path)
                    status = "OA_DOWNLOADED"
                else:
                    status = "OA_URL_FOUND_DOWNLOAD_FAILED"
            except Exception:
                status = "OA_URL_FOUND_DOWNLOAD_FAILED"

        results.append(
            {
                "study_id": sid,
                "doi": doi or None,
                "pmcid": pmcid or None,
                "pmid": pmid or None,
                "retrieval_status": status,
                "oa_source": oa_source,
                "oa_url": pdf_url,
                "local_pdf_path": downloaded_path,
            }
        )
    return results


__all__ = [
    "StudyEvidenceBundle",
    "discover_study_bundles",
    "build_bundled_cached_parse",
    "resolve_open_access_pdfs",
]
