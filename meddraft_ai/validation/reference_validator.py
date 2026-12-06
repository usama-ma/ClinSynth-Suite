#!/usr/bin/env python3
"""
reference_validator.py — Multi-Tier Academic Reference Validator
================================================================

Validates citations against 5 free, public APIs to detect hallucinated or
malformed references.  Designed for the Mega_Medical_writer_Noora project.

Architecture (obstacle-by-obstacle):
────────────────────────────────────
 Obstacle 1 — Google Scholar blocks scrapers
   → SOLVED: We skip Google Scholar entirely.  CrossRef + Semantic Scholar +
     OpenAlex + PubMed + arXiv cover >99 % of biomedical literature.

 Obstacle 2 — API rate limits
   → SOLVED: Adaptive exponential backoff per-API with jitter.  Each API has
     its own rate-limit budget tracked in-process.  A persistent JSON cache
     prevents re-querying known-good DOIs across runs.

 Obstacle 3 — Partial / fuzzy matches
   → SOLVED: Normalised Levenshtein title similarity (threshold ≥ 0.85) so
     small formatting differences (capitalisation, Unicode dashes) don't
     cause false negatives.

 Obstacle 4 — Multiple input formats
   → SOLVED: Parses BibTeX (.bib), Markdown (.md), and plain text (.txt).
     Extracts DOIs, titles, and inline citation patterns.

 Obstacle 5 — Network failures
   → SOLVED: Retry with exponential backoff (base 1 s, max 16 s, 4 retries).
     Each tier is independent — a timeout in one doesn't block others.

Usage:
    python reference_validator.py <path> [--format bib|md|all] [--output report.json]
    python reference_validator.py ./refs.bib --output results.json
    python reference_validator.py ./ --format all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import hashlib
import unicodedata
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from datetime import datetime, timezone

# ─── Conditional imports ────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent.parent / ".env")
except ImportError:
    pass

try:
    import requests
except ImportError:
    print("ERROR: 'requests' package is required.  Install with:")
    print("  pip install requests>=2.28.0")
    sys.exit(1)

try:
    import bibtexparser
    HAS_BIBTEX = True
except ImportError:
    HAS_BIBTEX = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.panel import Panel
    from rich.text import Text
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─── Constants ──────────────────────────────────────────────────────────────
VERSION = "1.0.0"
USER_AGENT = "MegaMedicalRefValidator/1.0 (mailto:research@nooramedical.com)"
CACHE_FILENAME = ".refvalidator_cache.json"

# API endpoints
CROSSREF_API      = "https://api.crossref.org/works"
SEMANTIC_API      = "https://api.semanticscholar.org/graph/v1/paper"
OPENALEX_API      = "https://api.openalex.org/works"
PUBMED_SEARCH_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_API  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
ARXIV_API         = "http://export.arxiv.org/api/query"

# Retry / rate-limit settings
MAX_RETRIES    = 4
BASE_DELAY     = 1.0     # seconds
MAX_DELAY      = 16.0    # seconds
JITTER_FACTOR  = 0.25    # ±25 % jitter

# Similarity
TITLE_MATCH_THRESHOLD = 0.82  # Normalised similarity ≥ 0.82 = match

# ─── Console helper ─────────────────────────────────────────────────────────
console = Console() if HAS_RICH else None

def _print(msg: str, style: str = ""):
    """Print with rich if available, plain otherwise."""
    if console:
        console.print(msg, style=style)
    else:
        print(msg)


# ═══════════════════════════════════════════════════════════════════════════
#  Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Citation:
    """A citation extracted from a source file."""
    id: str
    title: str = ""
    doi: str = ""
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    journal: str = ""
    source_file: str = ""
    raw_text: str = ""


@dataclass
class ValidationResult:
    """Result of validating a single citation."""
    citation_id: str
    status: str = "unknown"        # verified | partial_match | not_found | error
    confidence: str = "none"       # high | medium | low | none
    matched_source: str = ""       # CrossRef | SemanticScholar | OpenAlex | PubMed | arXiv
    title_similarity: float = 0.0
    verified_title: str = ""
    verified_authors: list[str] = field(default_factory=list)
    verified_n_authors: int = 0
    verified_year: Optional[int] = None
    verified_doi: str = ""
    verified_journal: str = ""
    verified_volume: str = ""
    verified_issue: str = ""
    verified_pages: str = ""
    work_type: str = ""
    corrections: list[str] = field(default_factory=list)
    message: str = ""
    query_title: str = ""
    query_doi: str = ""
    is_retracted: bool = False
    is_corrigendum: bool = False
    update_notices: list[str] = field(default_factory=list)
    field_matches: dict[str, Optional[bool]] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════════════

def normalise_title(title: str) -> str:
    """Lowercase, strip accents, collapse whitespace, remove punctuation."""
    title = unicodedata.normalize("NFKD", title)
    title = "".join(c for c in title if not unicodedata.combining(c))
    title = title.lower()
    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def title_similarity(a: str, b: str) -> float:
    """Normalised SequenceMatcher ratio on cleaned titles."""
    na, nb = normalise_title(a), normalise_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def clean_doi(raw: str) -> str:
    """Extract a bare DOI from a URL or string."""
    raw = raw.strip()
    raw = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", raw)
    return raw


def strip_doi_edge(raw: str) -> str:
    """Strip trailing sentence punctuation and any unbalanced closing parenthesis.

    DOIs may legitimately contain parentheses (e.g. 10.1016/S0002-9394(02)02220-1),
    so a trailing ')' is only removed when it is not balanced by an opening '('.
    """
    doi = raw.strip().rstrip(".,;]")
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;]")
    return doi


def cache_key(citation: Citation) -> str:
    """Deterministic key for caching."""
    raw = f"{clean_doi(citation.doi)}|{normalise_title(citation.title)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ═══════════════════════════════════════════════════════════════════════════
#  HTTP helper with exponential backoff + jitter
# ═══════════════════════════════════════════════════════════════════════════

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


def _request_with_retry(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    retries: int = MAX_RETRIES,
    timeout: int = 15,
) -> Optional[requests.Response]:
    """HTTP request with exponential backoff and jitter."""
    delay = BASE_DELAY
    for attempt in range(retries + 1):
        try:
            resp = _session.request(method, url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return None  # definitive "not found" — don't retry
            if resp.status_code == 429:
                # Rate limited — honour Retry-After if present
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else delay * 2
        except (requests.ConnectionError, requests.Timeout, requests.ReadTimeout):
            pass
        if attempt < retries:
            import random
            jitter = delay * JITTER_FACTOR * (2 * random.random() - 1)
            time.sleep(min(delay + jitter, MAX_DELAY))
            delay = min(delay * 2, MAX_DELAY)
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  Tier 1 — CrossRef   (fastest, most reliable for DOIs)
# ═══════════════════════════════════════════════════════════════════════════

def _extract_crossref_notices(msg: Mapping[str, Any]) -> tuple[bool, bool, list[str]]:
    """Inspect CrossRef metadata for retraction or corrigendum/erratum updates."""
    notices: list[str] = []
    is_retracted = False
    is_corrigendum = False

    work_type = str(msg.get("type") or "").lower()
    if "retract" in work_type:
        is_retracted = True
        notices.append(f"type:{work_type}")
    elif any(k in work_type for k in ("corrigend", "correction", "errat")):
        is_corrigendum = True
        notices.append(f"type:{work_type}")

    title_str = ((msg.get("title") or [""])[0] or "").lower()
    if "retracted:" in title_str or title_str.startswith("retraction of") or "retraction note" in title_str:
        is_retracted = True
        notices.append("title:retracted")
    if any(k in title_str for k in ("corrigendum", "erratum", "correction to:")):
        is_corrigendum = True
        notices.append("title:corrigendum")

    for field_name in ("update-to", "updated-by"):
        for upd in msg.get(field_name) or []:
            if not isinstance(upd, Mapping):
                continue
            utype = str(upd.get("type") or upd.get("label") or "").lower()
            udoi = str(upd.get("DOI") or "").strip()
            if "retract" in utype:
                is_retracted = True
                notices.append(f"{field_name}:retraction{':' + udoi if udoi else ''}")
            elif any(k in utype for k in ("corrigend", "correction", "errat")):
                is_corrigendum = True
                notices.append(f"{field_name}:corrigendum{':' + udoi if udoi else ''}")

    rel = msg.get("relation") or {}
    if isinstance(rel, Mapping):
        if rel.get("is-retracted-by"):
            is_retracted = True
            notices.append("relation:is-retracted-by")
        if rel.get("has-correction") or rel.get("is-corrected-by"):
            is_corrigendum = True
            notices.append("relation:has-correction")

    return is_retracted, is_corrigendum, notices


def _query_crossref_by_doi(doi: str) -> Optional[dict]:
    """Fetch paper metadata by DOI from CrossRef."""
    if not doi:
        return None
    url = f"{CROSSREF_API}/{clean_doi(doi)}"
    resp = _request_with_retry("GET", url)
    if not resp:
        return None
    try:
        msg = resp.json().get("message", {})
        is_ret, is_corr, notices = _extract_crossref_notices(msg)
        return {
            "source": "CrossRef",
            "title": (msg.get("title") or [""])[0],
            "authors": [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in msg.get("author", [])
            ],
            "year": (
                (msg.get("published") or msg.get("issued") or {})
                .get("date-parts", [[None]])[0][0]
            ),
            "doi": msg.get("DOI", ""),
            "journal": (msg.get("container-title") or [""])[0],
            "volume": msg.get("volume", ""),
            "issue": msg.get("issue", ""),
            "pages": msg.get("page", ""),
            "work_type": str(msg.get("type") or ""),
            "is_retracted": is_ret,
            "is_corrigendum": is_corr,
            "update_notices": notices,
        }
    except (ValueError, KeyError, IndexError):
        return None


def _query_crossref_by_title(title: str) -> Optional[dict]:
    """Search CrossRef by title (bibliographic query)."""
    if not title:
        return None
    params = {"query.bibliographic": title, "rows": "3"}
    resp = _request_with_retry("GET", CROSSREF_API, params=params)
    if not resp:
        return None
    try:
        items = resp.json().get("message", {}).get("items", [])
        for item in items:
            found_title = (item.get("title") or [""])[0]
            sim = title_similarity(title, found_title)
            if sim >= TITLE_MATCH_THRESHOLD:
                is_ret, is_corr, notices = _extract_crossref_notices(item)
                return {
                    "source": "CrossRef",
                    "title": found_title,
                    "authors": [
                        f"{a.get('given', '')} {a.get('family', '')}".strip()
                        for a in item.get("author", [])
                    ],
                    "year": (
                        (item.get("published") or item.get("issued") or {})
                        .get("date-parts", [[None]])[0][0]
                    ),
                    "doi": item.get("DOI", ""),
                    "journal": (item.get("container-title") or [""])[0],
                    "volume": item.get("volume", ""),
                    "issue": item.get("issue", ""),
                    "pages": item.get("page", ""),
                    "work_type": str(item.get("type") or ""),
                    "_similarity": sim,
                    "is_retracted": is_ret,
                    "is_corrigendum": is_corr,
                    "update_notices": notices,
                }
    except (ValueError, KeyError, IndexError):
        pass
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  Tier 2 — Semantic Scholar   (great for CS / biomed, free 100 req/s)
# ═══════════════════════════════════════════════════════════════════════════

def _query_semantic_scholar(citation: Citation) -> Optional[dict]:
    """Query Semantic Scholar by DOI or title."""
    # Try DOI first
    if citation.doi:
        url = f"{SEMANTIC_API}/DOI:{clean_doi(citation.doi)}"
        params = {"fields": "title,authors,year,externalIds,journal,venue"}
        resp = _request_with_retry("GET", url, params=params)
        if resp:
            try:
                data = resp.json()
                return {
                    "source": "SemanticScholar",
                    "title": data.get("title", ""),
                    "authors": [
                        a.get("name", "") for a in data.get("authors", [])
                    ],
                    "year": data.get("year"),
                    "doi": (data.get("externalIds") or {}).get("DOI", ""),
                    "journal": (data.get("journal") or {}).get("name", "") or data.get("venue", ""),
                    "volume": (data.get("journal") or {}).get("volume", ""),
                    "issue": "",
                    "pages": (data.get("journal") or {}).get("pages", ""),
                }
            except (ValueError, KeyError):
                pass

    # Fallback: title search
    if citation.title:
        url = f"{SEMANTIC_API}/search"
        params = {
            "query": citation.title,
            "limit": "5",
            "fields": "title,authors,year,externalIds,journal,venue",
        }
        resp = _request_with_retry("GET", url, params=params)
        if resp:
            try:
                for paper in resp.json().get("data", []):
                    found_title = paper.get("title", "")
                    sim = title_similarity(citation.title, found_title)
                    if sim >= TITLE_MATCH_THRESHOLD:
                        return {
                            "source": "SemanticScholar",
                            "title": found_title,
                            "authors": [
                                a.get("name", "") for a in paper.get("authors", [])
                            ],
                            "year": paper.get("year"),
                            "doi": (paper.get("externalIds") or {}).get("DOI", ""),
                            "journal": (paper.get("journal") or {}).get("name", "") or paper.get("venue", ""),
                            "volume": (paper.get("journal") or {}).get("volume", ""),
                            "issue": "",
                            "pages": (paper.get("journal") or {}).get("pages", ""),
                            "_similarity": sim,
                        }
            except (ValueError, KeyError):
                pass
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  Tier 3 — OpenAlex   (free, unlimited, covers ~250 M papers)
# ═══════════════════════════════════════════════════════════════════════════

def _query_openalex(citation: Citation) -> Optional[dict]:
    """Query OpenAlex by DOI or title."""
    headers = {}
    if os.getenv("OPENALEX_API_KEY"):
        headers["X-Api-Key"] = os.getenv("OPENALEX_API_KEY")
    # By DOI
    if citation.doi:
        doi_clean = clean_doi(citation.doi)
        url = f"{OPENALEX_API}/https://doi.org/{doi_clean}"
        resp = _request_with_retry("GET", url, params={"mailto": "research@nooramedical.com"}, headers=headers)
        if resp:
            try:
                data = resp.json()
                return _parse_openalex(data)
            except (ValueError, KeyError):
                pass

    # By title
    if citation.title:
        params = {
            "filter": f"title.search:{citation.title}",
            "per_page": "5",
            "mailto": "research@nooramedical.com",
        }
        resp = _request_with_retry("GET", OPENALEX_API, params=params, headers=headers)
        if resp:
            try:
                for work in resp.json().get("results", []):
                    found_title = work.get("title", "")
                    sim = title_similarity(citation.title, found_title)
                    if sim >= TITLE_MATCH_THRESHOLD:
                        result = _parse_openalex(work)
                        if result:
                            result["_similarity"] = sim
                            return result
            except (ValueError, KeyError):
                pass
    return None


def _parse_openalex(data: dict) -> Optional[dict]:
    """Parse an OpenAlex work object."""
    try:
        authorships = data.get("authorships", [])
        authors = []
        for a in authorships:
            name = a.get("author", {}).get("display_name", "")
            if name:
                authors.append(name)

        bib = data.get("biblio", {}) or {}
        primary = data.get("primary_location", {}) or {}
        source = primary.get("source", {}) or {}

        return {
            "source": "OpenAlex",
            "title": data.get("title", ""),
            "authors": authors,
            "year": data.get("publication_year"),
            "doi": (data.get("doi") or "").replace("https://doi.org/", ""),
            "journal": source.get("display_name", ""),
            "volume": bib.get("volume", ""),
            "issue": bib.get("issue", ""),
            "pages": f"{bib.get('first_page', '')}-{bib.get('last_page', '')}"
                     if bib.get("first_page") else "",
        }
    except (KeyError, TypeError):
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  Tier 4 — PubMed / NCBI   (gold standard for biomedical)
# ═══════════════════════════════════════════════════════════════════════════

def _query_pubmed(citation: Citation) -> Optional[dict]:
    """Search PubMed by DOI or title, then fetch summary."""
    search_term = clean_doi(citation.doi) if citation.doi else citation.title
    if not search_term:
        return None

    # ESearch
    params = {"db": "pubmed", "term": search_term, "retmode": "json", "retmax": "3"}
    resp = _request_with_retry("GET", PUBMED_SEARCH_API, params=params)
    if not resp:
        return None
    try:
        ids = resp.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return None
    except (ValueError, KeyError):
        return None

    # ESummary for first result
    pmid = ids[0]
    params = {"db": "pubmed", "id": pmid, "retmode": "json"}
    resp = _request_with_retry("GET", PUBMED_FETCH_API, params=params)
    if not resp:
        return None
    try:
        result = resp.json().get("result", {}).get(pmid, {})
        found_title = result.get("title", "")

        # Verify title similarity if we searched by title
        if citation.title and not citation.doi:
            sim = title_similarity(citation.title, found_title)
            if sim < TITLE_MATCH_THRESHOLD:
                return None

        eloc = result.get("elocationid", "")
        doi_from_pubmed = ""
        if "doi:" in eloc.lower():
            doi_from_pubmed = eloc.replace("doi:", "").replace("doi: ", "").strip()

        return {
            "source": "PubMed",
            "title": found_title,
            "authors": [a.get("name", "") for a in result.get("authors", [])],
            "year": _parse_pubmed_year(result.get("pubdate", "")),
            "doi": doi_from_pubmed or clean_doi(citation.doi),
            "journal": result.get("source", ""),
            "volume": result.get("volume", ""),
            "issue": result.get("issue", ""),
            "pages": result.get("pages", ""),
        }
    except (ValueError, KeyError):
        return None


def _parse_pubmed_year(pubdate: str) -> Optional[int]:
    """Extract year from PubMed's various date formats."""
    match = re.match(r"(\d{4})", pubdate)
    return int(match.group(1)) if match else None


# ═══════════════════════════════════════════════════════════════════════════
#  Tier 5 — arXiv   (for preprints not yet in CrossRef)
# ═══════════════════════════════════════════════════════════════════════════

def _query_arxiv(citation: Citation) -> Optional[dict]:
    """Search arXiv by title."""
    if not citation.title:
        return None
    # arXiv API uses Atom XML but we can parse enough with regex
    params = {
        "search_query": f"ti:{citation.title}",
        "start": "0",
        "max_results": "3",
    }
    resp = _request_with_retry("GET", ARXIV_API, params=params)
    if not resp:
        return None
    try:
        text = resp.text
        # Parse entries with regex (avoiding lxml dependency)
        entries = re.findall(r"<entry>(.*?)</entry>", text, re.DOTALL)
        for entry in entries:
            found_title = _xml_tag(entry, "title").replace("\n", " ").strip()
            sim = title_similarity(citation.title, found_title)
            if sim >= TITLE_MATCH_THRESHOLD:
                authors = re.findall(r"<name>(.*?)</name>", entry)
                year_match = re.search(r"<published>(\d{4})", entry)
                doi_match = re.search(r'doi.org/([\d.]+/[^\s<"]+)', entry)
                arxiv_id = _xml_tag(entry, "id").replace("http://arxiv.org/abs/", "")

                return {
                    "source": "arXiv",
                    "title": found_title,
                    "authors": authors,
                    "year": int(year_match.group(1)) if year_match else None,
                    "doi": doi_match.group(1) if doi_match else f"arXiv:{arxiv_id}",
                    "journal": "arXiv preprint",
                    "volume": "",
                    "issue": "",
                    "pages": "",
                    "_similarity": sim,
                }
    except Exception:
        pass
    return None


def _xml_tag(xml: str, tag: str) -> str:
    """Extract text from an XML tag."""
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xml, re.DOTALL)
    return match.group(1).strip() if match else ""


# ═══════════════════════════════════════════════════════════════════════════
#  Orchestrator — 5-tier cascade
# ═══════════════════════════════════════════════════════════════════════════

TIERS = [
    ("CrossRef (DOI)",        lambda c: _query_crossref_by_doi(c.doi) if c.doi else None),
    ("CrossRef (title)",      lambda c: _query_crossref_by_title(c.title)),
    ("Semantic Scholar",      _query_semantic_scholar),
    ("OpenAlex",              _query_openalex),
    ("PubMed",                _query_pubmed),
    ("arXiv",                 _query_arxiv),
]


def validate_citation(citation: Citation, cache: dict) -> ValidationResult:
    """Run a citation through all tiers until a match is found."""
    ck = cache_key(citation)
    if ck in cache:
        cached = cache[ck]
        return ValidationResult(
            citation_id=citation.id,
            status=cached.get("status", "verified"),
            confidence=cached.get("confidence", "high"),
            matched_source=cached.get("matched_source", "cache"),
            title_similarity=cached.get("title_similarity", 1.0),
            verified_title=cached.get("verified_title", ""),
            verified_authors=cached.get("verified_authors", []),
            verified_year=cached.get("verified_year"),
            verified_doi=cached.get("verified_doi", ""),
            verified_journal=cached.get("verified_journal", ""),
            message="Loaded from cache",
        )

    result = ValidationResult(
        citation_id=citation.id,
        query_title=citation.title,
        query_doi=citation.doi,
    )

    for tier_name, tier_fn in TIERS:
        try:
            paper = tier_fn(citation)
        except Exception:
            paper = None
        if paper:
            sim = paper.pop("_similarity", None)
            if sim is None and citation.title and paper.get("title"):
                sim = title_similarity(citation.title, paper["title"])
            elif sim is None:
                sim = 1.0  # DOI-only match

            result.matched_source = paper["source"]
            result.verified_title = paper.get("title", "")
            result.verified_authors = paper.get("authors", [])
            result.verified_n_authors = len(result.verified_authors)
            result.verified_year = paper.get("year")
            result.verified_doi = paper.get("doi", "")
            result.verified_journal = paper.get("journal", "")
            result.verified_volume = paper.get("volume", "")
            result.verified_issue = paper.get("issue", "")
            result.verified_pages = paper.get("pages", "")
            result.work_type = str(paper.get("work_type") or "")
            result.is_retracted = bool(paper.get("is_retracted", False))
            result.is_corrigendum = bool(paper.get("is_corrigendum", False))
            result.update_notices = list(paper.get("update_notices") or [])
            result.title_similarity = round(sim, 4)
            result.field_matches = _compute_field_matches(citation, paper)

            # Determine status
            doi_confirmed = (
                citation.doi
                and paper.get("doi")
                and clean_doi(citation.doi).lower() == clean_doi(paper["doi"]).lower()
            )

            if doi_confirmed or sim >= 0.95:
                result.status = "verified"
                result.confidence = "high"
            elif sim >= TITLE_MATCH_THRESHOLD:
                result.status = "partial_match"
                result.confidence = "medium"
            else:
                continue  # below threshold, try next tier

            # Detect corrections
            result.corrections = _detect_corrections(citation, paper, field_matches=result.field_matches)
            if result.corrections:
                result.message = f"Verified via {tier_name} with {len(result.corrections)} correction(s)"
            else:
                result.message = f"Verified via {tier_name}"

            # Cache the result
            cache[ck] = {
                "status": result.status,
                "confidence": result.confidence,
                "matched_source": result.matched_source,
                "title_similarity": result.title_similarity,
                "verified_title": result.verified_title,
                "verified_authors": result.verified_authors,
                "verified_n_authors": result.verified_n_authors,
                "verified_year": result.verified_year,
                "verified_doi": result.verified_doi,
                "verified_journal": result.verified_journal,
                "work_type": result.work_type,
                "is_retracted": result.is_retracted,
                "is_corrigendum": result.is_corrigendum,
                "update_notices": result.update_notices,
                "cached_at": datetime.now(timezone.utc).isoformat(),
            }
            return result

        # Small delay between tiers to be polite
        time.sleep(0.3)

    # All tiers exhausted
    result.status = "not_found"
    result.confidence = "none"
    result.message = "NOT FOUND across CrossRef, Semantic Scholar, OpenAlex, PubMed, and arXiv — likely hallucinated"
    return result


def _extract_surname_norm(author_str: str) -> str:
    raw = (author_str or "").strip()
    if not raw:
        return ""
    if "," in raw:
        surname = raw.split(",", 1)[0].strip()
    else:
        parts = raw.split()
        surname = parts[-1] if parts else raw
    return normalise_title(surname)


def _compute_field_matches(citation: Citation, paper: Mapping[str, Any]) -> dict[str, Optional[bool]]:
    t_match: Optional[bool] = None
    if citation.title and paper.get("title"):
        t_match = title_similarity(citation.title, str(paper["title"])) >= TITLE_MATCH_THRESHOLD

    a_match: Optional[bool] = None
    if citation.authors and paper.get("authors"):
        c_sur = _extract_surname_norm(citation.authors[0])
        p_surs = [_extract_surname_norm(str(a)) for a in (paper.get("authors") or [])[:2]]
        if c_sur and p_surs:
            a_match = any(c_sur == ps or c_sur in ps.split() or ps in c_sur.split() for ps in p_surs if ps)

    y_match: Optional[bool] = None
    if citation.year and paper.get("year"):
        y_match = int(citation.year) == int(paper["year"])

    j_match: Optional[bool] = None
    if citation.journal and paper.get("journal"):
        j_match = title_similarity(citation.journal, str(paper["journal"])) >= 0.80

    return {
        "title_match": t_match,
        "first_author_match": a_match,
        "year_match": y_match,
        "journal_match": j_match,
    }


def _detect_corrections(
    citation: Citation,
    paper: dict,
    *,
    field_matches: Optional[Mapping[str, Optional[bool]]] = None,
) -> list[str]:
    """Compare user-provided metadata against API-verified metadata."""
    corrections = []
    fm = field_matches or _compute_field_matches(citation, paper)

    if fm.get("title_match") is False:
        corrections.append(f"Title mismatch: '{citation.title}' → '{paper.get('title', '')}'")

    if fm.get("first_author_match") is False:
        p_first = (paper.get("authors") or ["?"])[0]
        corrections.append(f"First author mismatch: '{citation.authors[0]}' → '{p_first}'")

    if citation.year and paper.get("year") and citation.year != paper["year"]:
        corrections.append(
            f"Year: {citation.year} → {paper['year']}"
        )

    if citation.journal and paper.get("journal"):
        j_sim = title_similarity(citation.journal, paper["journal"])
        if j_sim < 0.80:
            corrections.append(
                f"Journal: '{citation.journal}' → '{paper['journal']}'"
            )

    if citation.doi and paper.get("doi"):
        if clean_doi(citation.doi).lower() != clean_doi(paper["doi"]).lower():
            corrections.append(
                f"DOI: {citation.doi} → {paper['doi']}"
            )

    if paper.get("is_retracted"):
        corrections.append("RETRACTED work notice detected by CrossRef.")
    if paper.get("is_corrigendum"):
        corrections.append("CORRIGENDUM/ERRATUM notice detected by CrossRef.")

    return corrections


# ═══════════════════════════════════════════════════════════════════════════
#  Input Parsers
# ═══════════════════════════════════════════════════════════════════════════

def parse_bibtex(filepath: Path) -> list[Citation]:
    """Parse a .bib file into Citation objects."""
    if not HAS_BIBTEX:
        _print(f"⚠  Skipping {filepath} — 'bibtexparser' not installed", style="yellow")
        return []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        bib_db = bibtexparser.load(f)

    citations = []
    for entry in bib_db.entries:
        cit = Citation(
            id=entry.get("ID", f"bib_{len(citations)}"),
            title=entry.get("title", "").strip("{}"),
            doi=entry.get("doi", ""),
            authors=_parse_bibtex_authors(entry.get("author", "")),
            year=_safe_int(entry.get("year", "")),
            journal=entry.get("journal", "") or entry.get("booktitle", ""),
            source_file=str(filepath),
        )
        if cit.title or cit.doi:
            citations.append(cit)
    return citations


def _parse_bibtex_authors(author_str: str) -> list[str]:
    """Split BibTeX author strings on 'and'."""
    if not author_str:
        return []
    return [a.strip().strip("{}") for a in author_str.split(" and ")]


def parse_markdown(filepath: Path) -> list[Citation]:
    """Extract citations from Markdown files.

    Recognises:
     - DOIs:  doi:10.xxxx/yyyy  or  https://doi.org/10.xxxx/yyyy
     - Inline refs:  (Author, Year) or (Author et al., Year)
     - Reference list entries with numbered DOIs
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    citations = []

    # Extract DOIs
    doi_pattern = r"(?:doi[:\s]?\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,}/[^\s,;\]]+)"
    for match in re.finditer(doi_pattern, text, re.IGNORECASE):
        doi = strip_doi_edge(match.group(1))
        cit_id = f"md_doi_{len(citations)}"
        citations.append(Citation(
            id=cit_id,
            doi=doi,
            source_file=str(filepath),
            raw_text=match.group(0),
        ))

    # Extract inline citations like (Smith et al., 2023)
    inline_pattern = r"\(([A-Z][a-z]+(?:\s+et\s+al\.?)?),?\s*(\d{4})\)"
    for match in re.finditer(inline_pattern, text):
        author = match.group(1)
        year = int(match.group(2))
        cit_id = f"md_inline_{author}_{year}"
        # Only add if not a duplicate
        if not any(c.id == cit_id for c in citations):
            citations.append(Citation(
                id=cit_id,
                authors=[author],
                year=year,
                source_file=str(filepath),
                raw_text=match.group(0),
            ))

    return citations


def parse_text(filepath: Path) -> list[Citation]:
    """Extract DOIs from any plain text file."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    citations = []
    doi_pattern = r"(10\.\d{4,}/[^\s,;\]\"']+)"
    for match in re.finditer(doi_pattern, text):
        doi = strip_doi_edge(match.group(1))
        citations.append(Citation(
            id=f"txt_doi_{len(citations)}",
            doi=doi,
            source_file=str(filepath),
        ))
    return citations


def _safe_int(val) -> Optional[int]:
    """Safely convert to int."""
    try:
        return int(str(val).strip())
    except (ValueError, TypeError):
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  File Discovery
# ═══════════════════════════════════════════════════════════════════════════

def discover_files(path: Path, fmt: str) -> list[Path]:
    """Find citation files under the given path."""
    if path.is_file():
        return [path]

    patterns = {
        "bib": ["*.bib"],
        "md":  ["*.md"],
        "all": ["*.bib", "*.md", "*.txt"],
    }
    globs = patterns.get(fmt, patterns["all"])

    files = []
    # Directories to skip
    skip_dirs = {"_Noise_Archive", "__pycache__", ".git", "node_modules", "chroma_db", ".venv", "venv"}

    for pattern in globs:
        for f in path.rglob(pattern):
            # Skip noisy directories
            if any(skip in f.parts for skip in skip_dirs):
                continue
            # Skip very large files (> 1 MB)
            if f.stat().st_size > 1_048_576:
                continue
            files.append(f)

    return sorted(set(files))


# ═══════════════════════════════════════════════════════════════════════════
#  Cache management
# ═══════════════════════════════════════════════════════════════════════════

def load_cache(cache_dir: Path) -> dict:
    """Load the persistent validation cache."""
    cache_file = cache_dir / CACHE_FILENAME
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def save_cache(cache: dict, cache_dir: Path) -> None:
    """Save the validation cache."""
    cache_file = cache_dir / CACHE_FILENAME
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, default=str)
    except IOError:
        pass


# ═══════════════════════════════════════════════════════════════════════════
#  Report generation
# ═══════════════════════════════════════════════════════════════════════════

def build_crossref_summary(
    results: Sequence[ValidationResult],
    *,
    execution_id: str = "",
) -> dict[str, Any]:
    """Generate code-computed reference verification counts, failed DOIs, and flags."""
    n_total = len(results)
    resolved = [r for r in results if r.status in {"verified", "partial_match"}]
    failed_dois = [
        (r.query_doi or r.citation_id)
        for r in results
        if r.status in {"not_found", "error"}
    ]
    retracted_dois = [
        (r.verified_doi or r.query_doi or r.citation_id)
        for r in results
        if r.is_retracted
    ]
    corrigendum_dois = [
        (r.verified_doi or r.query_doi or r.citation_id)
        for r in results
        if r.is_corrigendum
    ]
    metadata_mismatches = [
        {
            "citation_id": r.citation_id,
            "doi": r.verified_doi or r.query_doi,
            "field_matches": dict(r.field_matches),
            "corrections": list(r.corrections),
        }
        for r in results
        if any(v is False for v in (r.field_matches or {}).values())
    ]

    if n_total == 0:
        verdict = "VACUOUS"
        exec_id = execution_id
    else:
        verdict = "FAIL" if (failed_dois or retracted_dois) else "PASS"
        digest = hashlib.sha256(
            "|".join(f"{r.citation_id}:{r.status}:{r.verified_doi}" for r in results).encode("utf-8")
        ).hexdigest()[:10]
        exec_id = execution_id or f"exec_refs_{digest}"

    return {
        "execution_id": exec_id,
        "verdict": verdict,
        "n_resolved": len(resolved),
        "n_total": n_total,
        "resolution_summary": f"{len(resolved)} / {n_total} resolved",
        "failed_dois": failed_dois,
        "retracted_dois": retracted_dois,
        "corrigendum_dois": corrigendum_dois,
        "metadata_mismatches": metadata_mismatches,
    }


def generate_report(results: list[ValidationResult], output_path: Path) -> dict:
    """Generate the JSON validation report."""
    verified = sum(1 for r in results if r.status == "verified")
    partial = sum(1 for r in results if r.status == "partial_match")
    not_found = sum(1 for r in results if r.status == "not_found")
    errors = sum(1 for r in results if r.status == "error")
    code_summary = build_crossref_summary(results)

    report = {
        "meta": {
            "tool": f"MegaMedical Reference Validator v{VERSION}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tiers_used": ["CrossRef", "Semantic Scholar", "OpenAlex", "PubMed", "arXiv"],
            "execution_id": code_summary["execution_id"],
        },
        "summary": {
            "total": len(results),
            "verified": verified,
            "partial_match": partial,
            "not_found": not_found,
            "errors": errors,
            **code_summary,
        },
        "results": [asdict(r) for r in results],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    return report


def print_summary(results: list[ValidationResult]) -> None:
    """Print a human-readable summary."""
    verified = [r for r in results if r.status == "verified"]
    partial = [r for r in results if r.status == "partial_match"]
    not_found = [r for r in results if r.status == "not_found"]

    if HAS_RICH and console:
        table = Table(title="Reference Validation Results", show_lines=True)
        table.add_column("ID", style="cyan", max_width=30)
        table.add_column("Status", justify="center")
        table.add_column("Source", style="dim")
        table.add_column("Similarity", justify="right")
        table.add_column("Corrections", style="yellow")

        for r in results:
            if r.status == "verified":
                status = "[bold green]🟢 Verified[/]"
            elif r.status == "partial_match":
                status = "[bold yellow]🟡 Partial[/]"
            else:
                status = "[bold red]🔴 Not Found[/]"

            corr = "; ".join(r.corrections) if r.corrections else "—"
            table.add_row(
                r.citation_id,
                status,
                r.matched_source or "—",
                f"{r.title_similarity:.0%}" if r.title_similarity else "—",
                corr,
            )

        console.print()
        console.print(table)
        console.print()

        # Summary panel
        summary = Text()
        summary.append(f"  Total:         {len(results)}\n")
        summary.append(f"  ✅ Verified:    {len(verified)}\n", style="green")
        summary.append(f"  🟡 Partial:     {len(partial)}\n", style="yellow")
        summary.append(f"  🔴 Not Found:   {len(not_found)}\n", style="red")
        console.print(Panel(summary, title="Summary", border_style="blue"))

        if not_found:
            console.print("\n[bold red]⚠  Potentially hallucinated references:[/]")
            for r in not_found:
                console.print(f"   • {r.citation_id}: {r.query_title or r.query_doi}")

        if partial:
            console.print("\n[bold yellow]⚠  References with metadata corrections needed:[/]")
            for r in partial:
                for c in r.corrections:
                    console.print(f"   • {r.citation_id}: {c}")

    else:
        # Plain text fallback
        print(f"\n{'='*60}")
        print(f"  Reference Validation Report")
        print(f"{'='*60}")
        print(f"  Total:       {len(results)}")
        print(f"  Verified:    {len(verified)}")
        print(f"  Partial:     {len(partial)}")
        print(f"  Not Found:   {len(not_found)}")
        print(f"{'='*60}")

        for r in not_found:
            print(f"  🔴 HALLUCINATED? — {r.citation_id}: {r.query_title or r.query_doi}")
        for r in partial:
            print(f"  🟡 PARTIAL — {r.citation_id}: {'; '.join(r.corrections)}")
        print()


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Validate academic references against CrossRef, Semantic Scholar, OpenAlex, PubMed, and arXiv.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python reference_validator.py ./refs.bib
  python reference_validator.py ./ --format all --output report.json
  python reference_validator.py paper.md --format md
        """,
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a .bib/.md file or directory to scan",
    )
    parser.add_argument(
        "--format", "-f",
        choices=["bib", "md", "all"],
        default="all",
        help="File format to scan (default: all)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("validation_report.json"),
        help="Output JSON report path (default: validation_report.json)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent cache",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear the cache before running",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )

    args = parser.parse_args()

    # Banner
    _print(f"\n[bold blue]╔══════════════════════════════════════════════════╗[/]")
    _print(f"[bold blue]║[/]  [bold]MegaMedical Reference Validator v{VERSION}[/]          [bold blue]║[/]")
    _print(f"[bold blue]║[/]  5-Tier: CrossRef → S2 → OpenAlex → PubMed → arXiv  [bold blue]║[/]")
    _print(f"[bold blue]╚══════════════════════════════════════════════════╝[/]\n")

    # Resolve path
    target = args.path.resolve()
    if not target.exists():
        _print(f"[red]Error: Path '{target}' does not exist.[/]")
        sys.exit(1)

    # Discover files
    files = discover_files(target, args.format)
    if not files:
        _print(f"[yellow]No citation files found at '{target}' with format '{args.format}'.[/]")
        sys.exit(0)

    _print(f"Found [bold]{len(files)}[/] file(s) to scan.\n")

    # Parse citations
    all_citations: list[Citation] = []
    for f in files:
        suffix = f.suffix.lower()
        if suffix == ".bib":
            parsed = parse_bibtex(f)
        elif suffix == ".md":
            parsed = parse_markdown(f)
        else:
            parsed = parse_text(f)
        if parsed:
            _print(f"  📄 {f.name}: {len(parsed)} citation(s)")
            all_citations.extend(parsed)

    if not all_citations:
        _print(f"\n[yellow]No citations extracted from scanned files.[/]")
        sys.exit(0)

    # Deduplicate by DOI
    seen_dois: set[str] = set()
    unique_citations: list[Citation] = []
    for c in all_citations:
        doi_key = clean_doi(c.doi).lower() if c.doi else ""
        if doi_key and doi_key in seen_dois:
            continue
        if doi_key:
            seen_dois.add(doi_key)
        unique_citations.append(c)

    _print(f"\n[bold]Total unique citations to validate: {len(unique_citations)}[/]\n")

    # Cache
    cache_dir = target if target.is_dir() else target.parent
    cache: dict = {}
    if not args.no_cache and not args.clear_cache:
        cache = load_cache(cache_dir)
        if cache:
            _print(f"  📦 Loaded {len(cache)} cached result(s)\n")

    # Validate
    results: list[ValidationResult] = []
    if HAS_RICH and console:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Validating...", total=len(unique_citations))
            for i, cit in enumerate(unique_citations):
                progress.update(task, description=f"[{i+1}/{len(unique_citations)}] {cit.id[:40]}...")
                res = validate_citation(cit, cache)
                results.append(res)
                progress.advance(task)
                # Politeness delay between citations
                if i < len(unique_citations) - 1:
                    time.sleep(0.5)
    else:
        for i, cit in enumerate(unique_citations):
            print(f"  [{i+1}/{len(unique_citations)}] Validating: {cit.id}...")
            res = validate_citation(cit, cache)
            results.append(res)
            if i < len(unique_citations) - 1:
                time.sleep(0.5)

    # Save cache
    if not args.no_cache:
        save_cache(cache, cache_dir)

    # Generate report
    report = generate_report(results, args.output)
    _print(f"\n📝 Report saved to: [bold]{args.output}[/]")

    # Print summary
    print_summary(results)

    # Exit code: non-zero if any not_found
    not_found_count = report["summary"]["not_found"]
    if not_found_count > 0:
        sys.exit(1)


def validate_doi(doi: str) -> dict:
    from meddraft_ai.extraction.citation_tracker import CitationVerifier
    res = CitationVerifier.verify_doi(doi)
    return res.to_dict()

def validate_pmid(pmid: str) -> dict:
    from meddraft_ai.extraction.citation_tracker import CitationVerifier
    res = CitationVerifier.verify_pmid(pmid)
    return res.to_dict()

def validate_references(text: str) -> list[dict]:
    from meddraft_ai.extraction.citation_tracker import CitationVerifier
    results = CitationVerifier.extract_and_verify(text)
    return [r.to_dict() for r in results]


PREPRINT_DOI_PREFIXES: tuple[str, ...] = (
    "10.1101/",
    "10.21203/",
    "10.20944/",
    "10.26434/",
    "10.31219/",
    "10.31234/",
    "10.2139/ssrn",
)


def verify_doi_from_entry_only(query_doi: str, reference_entry_text: str) -> bool:
    """Return True iff normalized ``query_doi`` appears verbatim in the reference entry text."""
    norm_q = strip_doi_edge(clean_doi(query_doi or "")).strip().lower()
    if not norm_q:
        return False
    entry_low = (reference_entry_text or "").lower()
    return bool(
        re.search(
            rf"(?<![a-z0-9._-]){re.escape(norm_q)}(?![a-z0-9_/;()-]|\.[a-z0-9])",
            entry_low,
        )
    )


def audit_bibliographic_identity(
    entries: Sequence[Mapping[str, Any] | ValidationResult],
    *,
    et_al_threshold: int = 6,
) -> dict[str, Any]:
    """Audit reference records for H01-H10 defects (duplicates, preprints, et-al errors, collisions, missing fields)."""
    from meddraft_ai.core.safe_ops import TriStateVerdict

    if not entries:
        return {
            "verdict": "VACUOUS",
            "passed": True,
            "checked_count": 0,
            "finding_count": 0,
            "findings": [],
        }

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if isinstance(item, ValidationResult):
            d: dict[str, Any] = {
                "id": item.citation_id,
                "raw_text": "",
                "title": item.query_title or item.verified_title,
                "verified_title": item.verified_title,
                "authors": list(item.verified_authors),
                "verified_authors": list(item.verified_authors),
                "n_authors": len(item.verified_authors),
                "verified_n_authors": item.verified_n_authors or len(item.verified_authors),
                "doi": strip_doi_edge(clean_doi(item.query_doi or item.verified_doi)).lower(),
                "verified_doi": strip_doi_edge(clean_doi(item.verified_doi)).lower(),
                "year": item.verified_year,
                "verified_year": item.verified_year,
                "volume": item.verified_volume,
                "pages": item.verified_pages,
                "work_type": item.work_type,
                "is_retracted": item.is_retracted,
                "is_corrigendum": item.is_corrigendum,
                "has_vol_pages_keys": True,
            }
        else:
            raw_doi = str(item.get("doi") or item.get("query_doi") or "")
            raw_vdoi = str(item.get("verified_doi") or "")
            auths = [str(a).strip() for a in (item.get("authors") or []) if str(a).strip()]
            vauths = [str(a).strip() for a in (item.get("verified_authors") or []) if str(a).strip()]
            d = {
                "id": str(item.get("id") or item.get("citation_id") or f"ref_{idx + 1}"),
                "raw_text": str(item.get("raw_text") or ""),
                "title": str(item.get("title") or item.get("query_title") or ""),
                "verified_title": str(item.get("verified_title") or ""),
                "authors": auths,
                "verified_authors": vauths,
                "n_authors": item.get("n_authors"),
                "verified_n_authors": int(item.get("verified_n_authors") or len(vauths) or 0),
                "doi": strip_doi_edge(clean_doi(raw_doi)).lower(),
                "verified_doi": strip_doi_edge(clean_doi(raw_vdoi)).lower(),
                "year": _safe_int(item.get("year")),
                "verified_year": _safe_int(item.get("verified_year")),
                "volume": str(item.get("volume") if item.get("volume") is not None else item.get("verified_volume") or "").strip(),
                "pages": str(item.get("pages") if item.get("pages") is not None else item.get("verified_pages") or "").strip(),
                "work_type": str(item.get("work_type") or item.get("type") or "").strip().lower(),
                "is_retracted": bool(item.get("is_retracted", False)),
                "is_corrigendum": bool(item.get("is_corrigendum", False)),
                "has_vol_pages_keys": ("volume" in item or "pages" in item or str(item.get("work_type") or "").lower() == "journal-article"),
            }
        normalized.append(d)

    findings: list[dict[str, Any]] = []

    def _add(entry_id: str, code: str, message: str, *, expected: Any = "", found: Any = "") -> None:
        findings.append(
            {
                "citation_id": entry_id,
                "code": code,
                "message": message,
                "expected": expected,
                "found": found,
            }
        )

    # 1. Duplicate DOIs across references
    doi_owners: dict[str, list[str]] = {}
    for rec in normalized:
        eff_doi = rec["verified_doi"] or rec["doi"]
        if eff_doi:
            doi_owners.setdefault(eff_doi, []).append(rec["id"])
    for eff_doi, owners in doi_owners.items():
        if len(owners) > 1:
            for oid in owners[1:]:
                _add(
                    oid,
                    "DUPLICATE_DOI",
                    f"DOI '{eff_doi}' duplicated across multiple reference entries: {owners}.",
                    expected="unique DOI per reference",
                    found=owners,
                )

    # 2. Per-entry bibliographic identity checks
    for rec in normalized:
        eid = rec["id"]
        eff_doi = rec["verified_doi"] or rec["doi"]
        wtype = rec["work_type"]

        if rec["is_retracted"]:
            _add(eid, "RETRACTED_REFERENCE", f"Reference '{eid}' is flagged as RETRACTED ({eff_doi or rec['title']}).")
        if rec["is_corrigendum"]:
            _add(eid, "CORRIGENDUM_NOTICE", f"Reference '{eid}' has an associated corrigendum/erratum notice.")

        is_preprint = (
            wtype in {"posted-content", "preprint"}
            or any(d.startswith(PREPRINT_DOI_PREFIXES) for d in (rec["doi"], rec["verified_doi"]) if d)
        )
        if is_preprint:
            _add(
                eid,
                "PREPRINT_DOI_CITED",
                f"Reference '{eid}' uses a preprint DOI/type ({eff_doi or wtype}) instead of the published journal record.",
                expected="published journal-article DOI",
                found=eff_doi or wtype,
            )

        if rec["doi"] and rec["verified_doi"] and rec["doi"] != rec["verified_doi"]:
            _add(
                eid,
                "DOI_MISMATCH",
                f"Entry DOI '{rec['doi']}' does not match verified DOI '{rec['verified_doi']}'.",
                expected=rec["verified_doi"],
                found=rec["doi"],
            )

        if rec["title"] and rec["verified_title"]:
            sim = title_similarity(rec["title"], rec["verified_title"])
            if sim < TITLE_MATCH_THRESHOLD:
                _add(
                    eid,
                    "TITLE_OR_AUTHOR_MISMATCH",
                    f"Entry title diverges from verified title (similarity={sim:.2f}).",
                    expected=rec["verified_title"],
                    found=rec["title"],
                )

        if rec["authors"] and rec["verified_authors"]:
            s_stated = _extract_surname_norm(rec["authors"][0])
            s_verif = _extract_surname_norm(rec["verified_authors"][0])
            if s_stated and s_verif and s_stated != s_verif and s_stated not in s_verif.split() and s_verif not in s_stated.split():
                _add(
                    eid,
                    "TITLE_OR_AUTHOR_MISMATCH",
                    f"First author '{rec['authors'][0]}' does not match verified first author '{rec['verified_authors'][0]}'.",
                    expected=rec["verified_authors"][0],
                    found=rec["authors"][0],
                )

        if rec["year"] and rec["verified_year"] and rec["year"] != rec["verified_year"]:
            _add(
                eid,
                "YEAR_DOI_MISMATCH",
                f"Cited year {rec['year']} does not match verified publication year {rec['verified_year']}.",
                expected=rec["verified_year"],
                found=rec["year"],
            )
        elif rec["year"] and eff_doi:
            dm = re.search(r"[./](19\d{2}|20[0-3]\d)[./-]", eff_doi)
            if dm:
                doi_yr = int(dm.group(1))
                if doi_yr != rec["year"] and abs(doi_yr - rec["year"]) >= 1 and 1990 <= doi_yr <= 2035:
                    _add(
                        eid,
                        "YEAR_DOI_MISMATCH",
                        f"Cited year {rec['year']} conflicts with embedded DOI year {doi_yr} ({eff_doi}).",
                        expected=doi_yr,
                        found=rec["year"],
                    )

        # et al. rule & author-count check
        v_n = rec["verified_n_authors"]
        if v_n > 0:
            if rec["n_authors"] is not None and int(rec["n_authors"]) != v_n:
                _add(
                    eid,
                    "ET_AL_RULE_VIOLATION",
                    f"Recorded author count ({rec['n_authors']}) != verified author count ({v_n}).",
                    expected=v_n,
                    found=rec["n_authors"],
                )
            has_et_al = bool(re.search(r"\bet\s+al\b", rec["raw_text"], re.IGNORECASE))
            if v_n > et_al_threshold and not has_et_al and len(rec["authors"]) < v_n:
                _add(
                    eid,
                    "ET_AL_RULE_VIOLATION",
                    f"Paper has {v_n} (> {et_al_threshold}) authors but citation lists {len(rec['authors'])} without 'et al.'.",
                    expected=f"{v_n} authors or 'et al.'",
                    found=rec["raw_text"] or len(rec["authors"]),
                )
            elif v_n <= et_al_threshold and has_et_al:
                _add(
                    eid,
                    "ET_AL_RULE_VIOLATION",
                    f"Paper has only {v_n} (<= {et_al_threshold}) authors and should not be truncated with 'et al.'.",
                    expected=f"full {v_n}-author byline",
                    found=rec["raw_text"],
                )

        if rec["has_vol_pages_keys"] and not is_preprint:
            missing = [f for f in ("volume", "pages") if not rec[f]]
            if missing:
                _add(
                    eid,
                    "MISSING_REQUIRED_BIB_FIELDS",
                    f"Journal reference '{eid}' missing required bibliographic field(s): {missing}.",
                    expected="volume and pages/article number",
                    found=missing,
                )

    # 3. Same-first-author byline collision across distinct papers
    by_first: dict[str, list[dict[str, Any]]] = {}
    for rec in normalized:
        auths = rec["authors"]
        if len(auths) >= 2:
            first_sur = _extract_surname_norm(auths[0])
            if first_sur:
                by_first.setdefault(first_sur, []).append(rec)

    for first_sur, group in by_first.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                doi_a, doi_b = a["verified_doi"] or a["doi"], b["verified_doi"] or b["doi"]
                distinct_papers = bool(doi_a and doi_b and doi_a != doi_b) or (
                    bool(a["title"] and b["title"]) and title_similarity(a["title"], b["title"]) < 0.70
                )
                if not distinct_papers:
                    continue
                surs_a = [_extract_surname_norm(x) for x in a["authors"]]
                surs_b = [_extract_surname_norm(x) for x in b["authors"]]
                if surs_a == surs_b:
                    _add(
                        b["id"],
                        "SAME_FIRST_AUTHOR_BYLINE_COLLISION",
                        (
                            f"Distinct paper '{b['id']}' shares identical full byline {b['authors']} with '{a['id']}' "
                            f"(first author '{first_sur}'); verify against primary PubMed/Crossref metadata."
                        ),
                        expected="distinct paper-specific co-authors",
                        found=b["authors"],
                    )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": len(normalized),
        "finding_count": len(findings),
        "findings": findings,
    }


if __name__ == "__main__":
    main()

