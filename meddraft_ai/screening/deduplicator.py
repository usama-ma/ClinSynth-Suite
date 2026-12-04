"""Fast 4-Pass ASySD/Covidence/Rayyan deduplication engine + legacy StudyDeduplicator.

Deterministic Python owns every score, cluster, master selection, and count:
- Pass 0: Text & bibliographic normalization (HTML, PubMed ``[brackets]``,
  diacritics, DOI resolvers, first-author surnames, start pages, special-record
  flags such as erratum / corrigendum / retraction / comment / reply / protocol).
- ASySD-style Multi-Round Blocking: DOI/PMID/PMCID, first-15-alnum title (and
  prefix-stripped base title), ``year±1 + first_author``, ``volume + start_page``,
  and longest-title-tokens fallback.
- Pass 1 (Auto-Drop): Exact normalized DOI/PMID/PMCID ONLY if title sim >= 60%.
- Pass 2 (Auto-Drop): Exact normalized title AND (year within ±1 OR first-author match)
  with no conflicting metadata.
- Pass 3 (Auto-Drop): Fuzzy title token-sort >= 95% AND (author >= 80% OR same start
  page + year within ±1) with no conflicting metadata.
- Pass 4 (Gray Zone — NEVER auto-drop): Title similarity 80–94%, conflicting
  author/year, low-title-sim ID match, or special-record mismatch -> exported to
  ``01b_dedup_manual_check.csv``.
- Smart Master-Record Picker (+5 abstract, +3 DOI/PMID, +2 PubMed/Scopus over Scholar,
  +1 metadata richness) + missing ID/metadata merge before dropping duplicates.
- ClinicalTrials.gov (``register``) protection: separated from ``database`` auto-drops
  and cross-linked via NCT ID / DOI / title similarity into ``nct_links``.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

from rapidfuzz import fuzz
from rich.console import Console
from rich.table import Table

from meddraft_ai.screening.db import ScreeningDB, utc_now
from meddraft_ai.screening.importers import (
    extract_nct_id,
    extract_start_page,
    extract_year,
    normalize_doi,
    normalize_first_author,
    normalize_pmcid,
    normalize_pmid,
)

console = Console()

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_SPECIAL_RECORD_RE = re.compile(
    r"\b(erratum|errata|corrigendum|retraction|retracted|comment|commentary|"
    r"reply|response|author\s+reply|letter\s+to\s+the\s+editor|protocol)\b",
    re.IGNORECASE,
)
_SPECIAL_PREFIX_RE = re.compile(
    r"^(?:erratum|errata|corrigendum|retraction(?:\s+notice)?|retracted|"
    r"comment(?:ary)?(?:\s+on)?|reply(?:\s+to)?|response(?:\s+to)?|"
    r"study\s+protocol|protocol)\s*[:\-–—]\s*",
    re.IGNORECASE,
)


@dataclass
class _NormalizedProfile:
    idx: int
    record_id: int
    source_name: str
    source_type: str
    norm_title: str
    base_title: str
    special_flags: frozenset[str]
    doi: Optional[str]
    pmid: Optional[str]
    pmcid: Optional[str]
    nct_id: Optional[str]
    first_author: Optional[str]
    authors_str: str
    year_int: Optional[int]
    volume: Optional[str]
    start_page: Optional[str]
    has_abstract: bool


@dataclass
class DedupResult:
    masters: list[dict[str, Any]] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    gray_zone_pairs: list[dict[str, Any]] = field(default_factory=list)
    register_records: list[dict[str, Any]] = field(default_factory=list)
    nct_links: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_title_pass0(title: Optional[str]) -> str:
    """Pass 0 title normalization: HTML, PubMed ``[brackets]``, accents, punctuation."""
    if not title:
        return ""
    text = html.unescape(str(title))
    text = _HTML_TAG_RE.sub(" ", text).strip()
    # Unwrap PubMed outer translated-title brackets like "[Title text]." before removing short tags
    outer = re.match(r"^\[(.+)\]\.?$", text)
    if outer:
        text = outer.group(1).strip()
    text = _BRACKET_TAG_RE.sub(" ", text)
    text = _strip_accents(text).lower()
    text = _NON_ALNUM_SPACE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_special_flags(title: Optional[str]) -> frozenset[str]:
    """Identify erratum/corrigendum/retraction/comment/reply/protocol markers."""
    if not title:
        return frozenset()
    clean = _strip_accents(html.unescape(str(title))).lower()
    flags = set()
    for match in _SPECIAL_RECORD_RE.finditer(clean):
        tok = re.sub(r"\s+", " ", match.group(1).lower()).strip()
        if tok in {"erratum", "errata"}:
            flags.add("erratum")
        elif tok == "corrigendum":
            flags.add("corrigendum")
        elif tok in {"retraction", "retracted"}:
            flags.add("retraction")
        elif tok in {"comment", "commentary", "letter to the editor"}:
            flags.add("comment")
        elif tok in {"reply", "response", "author reply"}:
            flags.add("reply")
        elif tok == "protocol":
            flags.add("protocol")
    return frozenset(flags)


def strip_special_prefix(title: Optional[str]) -> str:
    if not title:
        return ""
    raw = html.unescape(str(title)).strip()
    stripped = _SPECIAL_PREFIX_RE.sub("", raw)
    return normalize_title_pass0(stripped)


def _score_master_candidate(rec: dict[str, Any]) -> tuple[float, int]:
    """Smart Master-Record Picker score.

    Weights:
      +5 non-empty abstract
      +3 non-empty DOI or PMID
      +2 PubMed or Scopus (+1 ScienceDirect) over Google Scholar (+0)
      +1 metadata richness (up to +1.0 across journal, year, authors, volume, pages, keywords)
    """
    score = 0.0
    if (rec.get("abstract") or "").strip():
        score += 5.0
    if normalize_doi(rec.get("doi")) or normalize_pmid(rec.get("pmid")):
        score += 3.0

    src = str(rec.get("source_name") or "").strip().lower()
    if src in {"pubmed", "scopus"}:
        score += 2.0
    elif src in {"sciencedirect", "covidence", "rayyan", "distillersr", "zotero"}:
        score += 1.0

    meta_fields = [
        bool((rec.get("journal") or "").strip()),
        bool(extract_year(rec.get("year"))),
        bool(rec.get("authors")),
        bool((rec.get("volume") or "").strip()),
        bool((rec.get("pages") or rec.get("start_page") or "").strip()),
        bool(rec.get("keywords")),
    ]
    richness_count = sum(1 for present in meta_fields if present)
    score += round(richness_count / 6.0, 4)

    rid = int(rec.get("record_id") or 0)
    return (score, -rid)


def _merge_missing_metadata(master: dict[str, Any], dup: dict[str, Any]) -> dict[str, Any]:
    """Merge missing IDs and richer fields from ``dup`` into ``master`` before dropping."""
    merged = dict(master)
    for field_name in (
        "doi",
        "pmid",
        "pmcid",
        "nct_id",
        "abstract",
        "journal",
        "volume",
        "issue",
        "start_page",
        "pages",
        "year",
        "url",
        "pdf_path",
        "first_author_norm",
    ):
        if not merged.get(field_name) and dup.get(field_name):
            merged[field_name] = dup[field_name]

    for list_field in ("authors", "keywords"):
        existing = list(merged.get(list_field) or [])
        seen = {str(x).lower() for x in existing}
        for item in dup.get(list_field) or []:
            if str(item).lower() not in seen:
                existing.append(item)
                seen.add(str(item).lower())
        merged[list_field] = existing
    return merged


class FourPassDeduplicator:
    """Fast 4-pass ASySD/Covidence/Rayyan deduplication engine."""

    @staticmethod
    def _build_profile(idx: int, rec: dict[str, Any]) -> _NormalizedProfile:
        title = str(rec.get("title") or "")
        authors = list(rec.get("authors") or [])
        first_auth = rec.get("first_author_norm") or normalize_first_author(authors)
        year_str = extract_year(rec.get("year"))
        year_int = int(year_str) if year_str else None
        sp = rec.get("start_page") or extract_start_page(rec.get("pages"))
        vol = str(rec.get("volume") or "").strip().lower() or None
        source_name = str(rec.get("source_name") or "Unknown")
        source_type = str(rec.get("source_type") or "database").lower()
        if source_name.lower() == "clinicaltrials.gov":
            source_type = "register"

        return _NormalizedProfile(
            idx=idx,
            record_id=int(rec.get("record_id") or (idx + 1)),
            source_name=source_name,
            source_type=source_type,
            norm_title=normalize_title_pass0(title),
            base_title=strip_special_prefix(title),
            special_flags=extract_special_flags(title),
            doi=normalize_doi(rec.get("doi")),
            pmid=normalize_pmid(rec.get("pmid")),
            pmcid=normalize_pmcid(rec.get("pmcid")),
            nct_id=rec.get("nct_id") or extract_nct_id(title, rec.get("abstract"), rec.get("url")),
            first_author=first_auth,
            authors_str=_strip_accents(" ".join(str(a) for a in authors)).lower(),
            year_int=year_int,
            volume=vol,
            start_page=sp.lower() if sp else None,
            has_abstract=bool((rec.get("abstract") or "").strip()),
        )

    @staticmethod
    def _generate_candidate_pairs(profiles: list[_NormalizedProfile]) -> set[tuple[int, int]]:
        buckets: dict[str, list[int]] = {}

        def _add(key: str, idx: int) -> None:
            buckets.setdefault(key, []).append(idx)

        for p in profiles:
            if p.doi:
                _add(f"doi:{p.doi}", p.idx)
            if p.pmid:
                _add(f"pmid:{p.pmid}", p.idx)
            if p.pmcid:
                _add(f"pmcid:{p.pmcid}", p.idx)

            compact_t = p.norm_title.replace(" ", "")
            if len(compact_t) >= 6:
                _add(f"t15:{compact_t[:15]}", p.idx)
            compact_bt = p.base_title.replace(" ", "")
            if len(compact_bt) >= 6:
                _add(f"t15:{compact_bt[:15]}", p.idx)

            # Token block: top 2 longest words (>=4 chars) catch minor prefix edits
            tokens = sorted(
                {t for t in p.base_title.split() if len(t) >= 4},
                key=lambda x: (-len(x), x),
            )
            if len(tokens) >= 2:
                _add(f"tok2:{tokens[0]}|{tokens[1]}", p.idx)

            if p.year_int is not None and p.first_author:
                for y in (p.year_int - 1, p.year_int, p.year_int + 1):
                    _add(f"ya:{y}|{p.first_author}", p.idx)

            if p.volume and p.start_page:
                _add(f"vp:{p.volume}|{p.start_page}", p.idx)

        pairs: set[tuple[int, int]] = set()
        for indices in buckets.values():
            n = len(indices)
            if n < 2 or n > 250:
                continue
            for i in range(n):
                a = indices[i]
                for j in range(i + 1, n):
                    b = indices[j]
                    pairs.add((a, b) if a < b else (b, a))
        return pairs

    @staticmethod
    def _evaluate_pair(
        a: _NormalizedProfile,
        b: _NormalizedProfile,
    ) -> Optional[dict[str, Any]]:
        """Evaluate candidate pair across Passes 1–4.

        Returns ``None`` (no relation) or a dict:
        ``{"status": "AUTO_DROP" | "GRAY_ZONE", "pass_num": int, "title_sim": float, "author_sim": float, "reason": str}``.
        """
        title_sim = (
            100.0
            if (a.norm_title and a.norm_title == b.norm_title)
            else float(fuzz.token_sort_ratio(a.norm_title, b.norm_title))
        )
        base_sim = (
            100.0
            if (a.base_title and a.base_title == b.base_title)
            else float(fuzz.token_sort_ratio(a.base_title, b.base_title))
        )

        if a.first_author and b.first_author:
            if a.first_author == b.first_author:
                author_sim = 100.0
            else:
                author_sim = max(
                    float(fuzz.ratio(a.first_author, b.first_author)),
                    float(fuzz.token_sort_ratio(a.authors_str, b.authors_str))
                    if (a.authors_str and b.authors_str)
                    else 0.0,
                )
        elif a.authors_str and b.authors_str:
            author_sim = float(fuzz.token_sort_ratio(a.authors_str, b.authors_str))
        else:
            author_sim = 0.0

        year_diff = (
            abs(a.year_int - b.year_int)
            if (a.year_int is not None and b.year_int is not None)
            else None
        )
        year_within_1 = year_diff is not None and year_diff <= 1
        year_conflict = year_diff is not None and year_diff > 1

        author_match = bool(a.first_author and b.first_author and a.first_author == b.first_author)
        author_conflict = bool(a.first_author and b.first_author and author_sim < 60.0)
        same_start_page = bool(a.start_page and b.start_page and a.start_page == b.start_page)

        id_match = bool(
            (a.doi and b.doi and a.doi == b.doi)
            or (a.pmid and b.pmid and a.pmid == b.pmid)
            or (a.pmcid and b.pmcid and a.pmcid == b.pmcid)
        )

        # Guard: erratum / corrigendum / retraction / comment / reply / protocol mismatch
        if a.special_flags != b.special_flags and (
            id_match or title_sim >= 60.0 or base_sim >= 80.0
        ):
            return {
                "status": "GRAY_ZONE",
                "pass_num": 4,
                "title_sim": round(max(title_sim, base_sim), 2),
                "author_sim": round(author_sim, 2),
                "reason": "SPECIAL_RECORD_MISMATCH",
            }

        # Pass 1: Exact normalized DOI / PMID / PMCID ONLY if title similarity >= 60%
        if id_match:
            if title_sim >= 60.0:
                return {
                    "status": "AUTO_DROP",
                    "pass_num": 1,
                    "title_sim": round(title_sim, 2),
                    "author_sim": round(author_sim, 2),
                    "reason": "EXACT_ID_MATCH",
                }
            return {
                "status": "GRAY_ZONE",
                "pass_num": 4,
                "title_sim": round(title_sim, 2),
                "author_sim": round(author_sim, 2),
                "reason": "ID_MATCH_LOW_TITLE_SIM",
            }

        # Pass 2: Exact normalized title AND (year within +/-1 OR first-author match)
        if a.norm_title and a.norm_title == b.norm_title:
            if (year_within_1 or author_match) and not year_conflict and not author_conflict:
                return {
                    "status": "AUTO_DROP",
                    "pass_num": 2,
                    "title_sim": 100.0,
                    "author_sim": round(author_sim, 2),
                    "reason": "EXACT_TITLE_CORROBORATED",
                }
            return {
                "status": "GRAY_ZONE",
                "pass_num": 4,
                "title_sim": 100.0,
                "author_sim": round(author_sim, 2),
                "reason": "EXACT_TITLE_CONFLICTING_META",
            }

        # Pass 3: Fuzzy title token-sort >= 95% AND (author >= 80% OR same start page + year within +/-1)
        if title_sim >= 95.0:
            corroborated = author_sim >= 80.0 or (same_start_page and year_within_1)
            if corroborated and not year_conflict and not author_conflict:
                return {
                    "status": "AUTO_DROP",
                    "pass_num": 3,
                    "title_sim": round(title_sim, 2),
                    "author_sim": round(author_sim, 2),
                    "reason": "FUZZY_TITLE_95_CORROBORATED",
                }
            return {
                "status": "GRAY_ZONE",
                "pass_num": 4,
                "title_sim": round(title_sim, 2),
                "author_sim": round(author_sim, 2),
                "reason": "FUZZY_TITLE_95_CONFLICT_OR_UNCORROBORATED",
            }

        # Pass 4 (Gray Zone — NEVER auto-drop): title similarity 80-94%
        if 80.0 <= title_sim < 95.0:
            return {
                "status": "GRAY_ZONE",
                "pass_num": 4,
                "title_sim": round(title_sim, 2),
                "author_sim": round(author_sim, 2),
                "reason": "GRAY_ZONE_TITLE_80_94",
            }

        return None

    @classmethod
    def deduplicate_records(cls, records: list[dict[str, Any]]) -> DedupResult:
        """Run the full 4-pass engine over normalized records (database + register)."""
        db_records: list[dict[str, Any]] = []
        reg_records: list[dict[str, Any]] = []

        for idx, rec in enumerate(records):
            copy_rec = dict(rec)
            if "record_id" not in copy_rec or copy_rec["record_id"] is None:
                copy_rec["record_id"] = idx + 1
            src_name = str(copy_rec.get("source_name") or "").lower()
            src_type = str(copy_rec.get("source_type") or "database").lower()
            if src_type == "register" or src_name == "clinicaltrials.gov":
                copy_rec["source_type"] = "register"
                reg_records.append(copy_rec)
            else:
                copy_rec["source_type"] = src_type if src_type in {"database", "other"} else "database"
                db_records.append(copy_rec)

        # Deduplicate register records ONLY on exact identical NCT ID within register
        reg_by_nct: dict[str, dict[str, Any]] = {}
        unique_registers: list[dict[str, Any]] = []
        dropped_registers: list[dict[str, Any]] = []
        for reg in reg_records:
            nct = (
                reg.get("nct_id")
                or extract_nct_id(reg.get("title"), reg.get("abstract"), reg.get("url"))
            )
            if nct:
                nct = nct.upper()
                reg["nct_id"] = nct
                if nct in reg_by_nct:
                    existing = reg_by_nct[nct]
                    if _score_master_candidate(reg) > _score_master_candidate(existing):
                        existing["dedup_status"] = "DUPLICATE_DROPPED"
                        existing["dedup_master_id"] = reg["record_id"]
                        existing["dedup_pass"] = 1
                        existing["dedup_score"] = 100.0
                        existing["dedup_reason"] = "REGISTER_DUPLICATE_NCT"
                        dropped_registers.append(existing)
                        reg["dedup_status"] = "MASTER"
                        reg_by_nct[nct] = reg
                    else:
                        reg["dedup_status"] = "DUPLICATE_DROPPED"
                        reg["dedup_master_id"] = existing["record_id"]
                        reg["dedup_pass"] = 1
                        reg["dedup_score"] = 100.0
                        reg["dedup_reason"] = "REGISTER_DUPLICATE_NCT"
                        dropped_registers.append(reg)
                        existing["dedup_status"] = "MASTER"
                else:
                    reg["dedup_status"] = "UNIQUE"
                    reg_by_nct[nct] = reg
            else:
                reg["dedup_status"] = "UNIQUE"
                unique_registers.append(reg)
        surviving_registers = list(reg_by_nct.values()) + unique_registers

        # ASySD multi-round blocking + 4-pass pairwise comparison on database records
        profiles = [cls._build_profile(i, rec) for i, rec in enumerate(db_records)]
        candidate_pairs = cls._generate_candidate_pairs(profiles)

        uf = _UnionFind(len(db_records))
        auto_edge_info: dict[tuple[int, int], dict[str, Any]] = {}
        gray_candidates: list[tuple[int, int, dict[str, Any]]] = []

        for i, j in sorted(candidate_pairs):
            verdict = cls._evaluate_pair(profiles[i], profiles[j])
            if verdict is None:
                continue
            if verdict["status"] == "AUTO_DROP":
                uf.union(i, j)
                auto_edge_info[(i, j)] = verdict
            elif verdict["status"] == "GRAY_ZONE":
                gray_candidates.append((i, j, verdict))

        # Cluster members
        clusters: dict[int, list[int]] = {}
        for i in range(len(db_records)):
            root = uf.find(i)
            clusters.setdefault(root, []).append(i)

        masters: list[dict[str, Any]] = []
        dropped_db: list[dict[str, Any]] = []
        idx_to_master_idx: dict[int, int] = {}

        for cluster_num, (root, member_indices) in enumerate(sorted(clusters.items()), start=1):
            if len(member_indices) == 1:
                idx = member_indices[0]
                rec = dict(db_records[idx])
                rec["dedup_status"] = "UNIQUE"
                rec["dedup_cluster_id"] = None
                rec["dedup_master_id"] = rec["record_id"]
                masters.append(rec)
                idx_to_master_idx[idx] = idx
                continue

            cluster_id = f"CL-{cluster_num:05d}"
            # Smart Master-Record Picker
            best_idx = max(
                member_indices,
                key=lambda m_idx: _score_master_candidate(db_records[m_idx]),
            )
            master_rec = dict(db_records[best_idx])
            master_score = _score_master_candidate(master_rec)[0]

            for m_idx in member_indices:
                idx_to_master_idx[m_idx] = best_idx
                if m_idx == best_idx:
                    continue
                dup_rec = dict(db_records[m_idx])
                master_rec = _merge_missing_metadata(master_rec, dup_rec)

                # Find best connecting edge reason/pass for this duplicate
                pair_key = (min(best_idx, m_idx), max(best_idx, m_idx))
                edge = auto_edge_info.get(pair_key)
                if edge is None:
                    # Fallback to any edge in cluster touching m_idx
                    for (u, v), info in auto_edge_info.items():
                        if u == m_idx or v == m_idx:
                            edge = info
                            break
                dup_rec["dedup_status"] = "DUPLICATE_DROPPED"
                dup_rec["dedup_cluster_id"] = cluster_id
                dup_rec["dedup_master_id"] = master_rec["record_id"]
                dup_rec["dedup_pass"] = edge["pass_num"] if edge else 2
                dup_rec["dedup_score"] = edge["title_sim"] if edge else 100.0
                dup_rec["dedup_reason"] = edge["reason"] if edge else "CLUSTER_TRANSITIVE"
                dropped_db.append(dup_rec)

            master_rec["dedup_status"] = "MASTER"
            master_rec["dedup_cluster_id"] = cluster_id
            master_rec["dedup_master_id"] = master_rec["record_id"]
            master_rec["dedup_score"] = round(master_score, 4)
            masters.append(master_rec)

        # Deduplicate gray-zone pairs at master-representative level (exclude same cluster)
        seen_gray_keys: set[tuple[int, int]] = set()
        gray_zone_pairs: list[dict[str, Any]] = []
        for i, j, info in gray_candidates:
            mi = idx_to_master_idx[i]
            mj = idx_to_master_idx[j]
            if mi == mj:
                continue
            id_a = int(db_records[mi]["record_id"])
            id_b = int(db_records[mj]["record_id"])
            key = (min(id_a, id_b), max(id_a, id_b))
            if key in seen_gray_keys:
                continue
            seen_gray_keys.add(key)
            gray_zone_pairs.append(
                {
                    "record_a_id": key[0],
                    "record_b_id": key[1],
                    "title_similarity": info["title_sim"],
                    "author_similarity": info["author_sim"],
                    "flag_reason": info["reason"],
                }
            )

        # Cross-link surviving ClinicalTrials.gov register records to database masters
        nct_links: list[dict[str, Any]] = []
        master_profiles = [
            (m, normalize_title_pass0(m.get("title")), normalize_doi(m.get("doi")))
            for m in masters
        ]
        for reg in surviving_registers:
            reg_nct = (reg.get("nct_id") or "").upper()
            reg_title = normalize_title_pass0(reg.get("title"))
            reg_doi = normalize_doi(reg.get("doi"))
            for m, m_title, m_doi in master_profiles:
                m_nct = (
                    m.get("nct_id")
                    or extract_nct_id(m.get("title"), m.get("abstract"), m.get("url"))
                    or ""
                ).upper()
                if reg_nct and m_nct and reg_nct == m_nct:
                    nct_links.append(
                        {
                            "register_record_id": reg["record_id"],
                            "paper_record_id": m["record_id"],
                            "nct_id": reg_nct,
                            "match_method": "NCT_ID_EXACT",
                            "confidence": 1.0,
                        }
                    )
                    continue
                if reg_doi and m_doi and reg_doi == m_doi:
                    nct_links.append(
                        {
                            "register_record_id": reg["record_id"],
                            "paper_record_id": m["record_id"],
                            "nct_id": reg_nct or "UNKNOWN",
                            "match_method": "DOI_EXACT",
                            "confidence": 0.98,
                        }
                    )
                    continue
                if reg_title and m_title:
                    tsim = float(fuzz.token_sort_ratio(reg_title, m_title))
                    if tsim >= 90.0:
                        nct_links.append(
                            {
                                "register_record_id": reg["record_id"],
                                "paper_record_id": m["record_id"],
                                "nct_id": reg_nct or "UNKNOWN",
                                "match_method": "TITLE_SIMILARITY",
                                "confidence": round(tsim / 100.0, 3),
                            }
                        )

        all_dropped = dropped_db + dropped_registers
        stats = {
            "total_input": len(records),
            "database_input": len(db_records),
            "register_input": len(reg_records),
            "masters_and_unique": len(masters) + len(surviving_registers),
            "duplicates_removed": len(all_dropped),
            "gray_zone_pairs": len(gray_zone_pairs),
            "nct_links": len(nct_links),
        }
        return DedupResult(
            masters=masters,
            dropped=all_dropped,
            gray_zone_pairs=gray_zone_pairs,
            register_records=surviving_registers,
            nct_links=nct_links,
            stats=stats,
        )


def run_deduplication_on_db(db: ScreeningDB) -> DedupResult:
    """Execute 4-pass deduplication on all records in ``screening.db`` and persist updates."""
    records = db.get_all_records(active_only=False)
    result = FourPassDeduplicator.deduplicate_records(records)
    now = utc_now()

    with db.connect() as conn:
        conn.execute("DELETE FROM dedup_gray_pairs")
        conn.execute("DELETE FROM nct_links")

        for m in result.masters + result.register_records:
            conn.execute(
                """
                UPDATE records
                SET title = ?, abstract = ?, authors = ?, first_author_norm = ?,
                    year = ?, journal = ?, volume = ?, issue = ?, start_page = ?, pages = ?,
                    doi = ?, pmid = ?, pmcid = ?, nct_id = ?, url = ?, pdf_path = ?, keywords = ?,
                    dedup_status = ?, dedup_cluster_id = ?, dedup_master_id = ?, dedup_score = ?,
                    updated_at = ?
                WHERE record_id = ?
                """,
                (
                    m["title"],
                    m.get("abstract"),
                    json.dumps(list(m.get("authors") or []), ensure_ascii=False),
                    m.get("first_author_norm"),
                    m.get("year"),
                    m.get("journal"),
                    m.get("volume"),
                    m.get("issue"),
                    m.get("start_page"),
                    m.get("pages"),
                    m.get("doi"),
                    m.get("pmid"),
                    m.get("pmcid"),
                    m.get("nct_id"),
                    m.get("url"),
                    m.get("pdf_path"),
                    json.dumps(list(m.get("keywords") or []), ensure_ascii=False),
                    m.get("dedup_status", "UNIQUE"),
                    m.get("dedup_cluster_id"),
                    m.get("dedup_master_id") or m["record_id"],
                    m.get("dedup_score"),
                    now,
                    m["record_id"],
                ),
            )
            db._recompute_row_status(conn, int(m["record_id"]))

        for d in result.dropped:
            conn.execute(
                """
                UPDATE records
                SET dedup_status = 'DUPLICATE_DROPPED',
                    dedup_cluster_id = ?,
                    dedup_master_id = ?,
                    dedup_pass = ?,
                    dedup_score = ?,
                    dedup_reason = ?,
                    updated_at = ?
                WHERE record_id = ?
                """,
                (
                    d.get("dedup_cluster_id"),
                    d.get("dedup_master_id"),
                    d.get("dedup_pass"),
                    d.get("dedup_score"),
                    d.get("dedup_reason"),
                    now,
                    d["record_id"],
                ),
            )
            db._recompute_row_status(conn, int(d["record_id"]))

    for gp in result.gray_zone_pairs:
        db.add_gray_pair(
            gp["record_a_id"],
            gp["record_b_id"],
            gp["title_similarity"],
            gp["author_similarity"],
            gp["flag_reason"],
        )

    for link in result.nct_links:
        db.add_nct_link(
            link["register_record_id"],
            link["paper_record_id"],
            link["nct_id"],
            link["match_method"],
            link["confidence"],
        )

    return result


class StudyDeduplicator:
    """Backward-compatible wrapper + 4-pass ASySD/Covidence/Rayyan deduplication."""

    @staticmethod
    def clean_title(title: str) -> str:
        """Normalizes titles by lowering casing, stripping HTML/brackets/accents/punctuation."""
        return normalize_title_pass0(title)

    @staticmethod
    def clean_doi(doi: str) -> str:
        """Normalizes DOIs by converting to lowercase and stripping resolver URLs."""
        return normalize_doi(doi) or ""

    @classmethod
    def are_titles_similar(
        cls, title1: str, title2: str, threshold: float = 0.85
    ) -> tuple[bool, float]:
        """Calculates fuzzy similarity between normalized titles."""
        c1 = cls.clean_title(title1)
        c2 = cls.clean_title(title2)
        if not c1 or not c2:
            return False, 0.0
        if c1 == c2:
            return True, 1.0
        ratio = fuzz.token_sort_ratio(c1, c2) / 100.0
        if ratio < threshold:
            seq_ratio = SequenceMatcher(None, c1, c2).ratio()
            ratio = max(ratio, seq_ratio)
        return ratio >= threshold, ratio

    @classmethod
    def merge_records(cls, rec1: dict, rec2: dict) -> dict:
        """Merges two records, keeping the most complete metadata."""
        return _merge_missing_metadata(rec1, rec2)

    @classmethod
    def run_four_pass(cls, records: list[dict[str, Any]]) -> DedupResult:
        """Run the 4-pass ASySD/Covidence/Rayyan deduplication engine in memory."""
        return FourPassDeduplicator.deduplicate_records(records)

    @classmethod
    def deduplicate(
        cls, records: list[dict], threshold: float = 0.85, interactive: bool = False
    ) -> tuple[list[dict], int]:
        """Runs the de-duplication loop. Returns (deduplicated_list, number_of_duplicates_removed)."""
        if not interactive:
            res = cls.run_four_pass(records)
            surviving = res.masters + res.register_records
            return surviving, len(res.dropped)

        # Legacy interactive CLI fallback
        deduped = []
        removed_count = 0
        processed_indices = set()
        for i, rec in enumerate(records):
            if i in processed_indices:
                continue
            current_record = dict(rec)
            for j in range(i + 1, len(records)):
                if j in processed_indices:
                    continue
                other = records[j]
                doi1 = cls.clean_doi(current_record.get("doi"))
                doi2 = cls.clean_doi(other.get("doi"))
                match = bool(doi1 and doi2 and doi1 == doi2)
                match_type = "DOI Match" if match else ""
                if not match:
                    similar, similarity = cls.are_titles_similar(
                        current_record.get("title"), other.get("title"), threshold
                    )
                    if similar:
                        match = True
                        match_type = f"Fuzzy Title Similarity ({similarity:.2f})"
                if match:
                    console.print(f"\n[bold yellow]⚠️ Duplication Alert: {match_type}[/bold yellow]")
                    table = Table(title="Select the record to keep (or 'merge' to combine them)")
                    table.add_column("Field", style="bold cyan")
                    table.add_column("Record A (Current)", style="green")
                    table.add_column("Record B (Duplicate)", style="yellow")
                    table.add_row("Title", current_record.get("title"), other.get("title"))
                    table.add_row("Year", str(current_record.get("year") or ""), str(other.get("year") or ""))
                    table.add_row("DOI", current_record.get("doi"), other.get("doi"))
                    console.print(table)
                    choice = ""
                    while choice not in ("a", "b", "m", "s"):
                        choice = input("Keep Record [a], Duplicate [b], [m]erge both, or [s]kip? ").strip().lower()
                    if choice == "a":
                        processed_indices.add(j)
                        removed_count += 1
                    elif choice == "b":
                        current_record = dict(other)
                        processed_indices.add(j)
                        removed_count += 1
                    elif choice == "m":
                        current_record = cls.merge_records(current_record, other)
                        processed_indices.add(j)
                        removed_count += 1
            deduped.append(current_record)
        return deduped, removed_count
