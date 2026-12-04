"""SQLite lifecycle engine for Stage 0 Mini-Covidence screening (``screening.db``).

All counts, Kappa scores, status transitions, and ranked exclusion hierarchies
are deterministic Python — LLMs never compute screening math or write to the
database directly without going through explicit schema validators.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

DEFAULT_EXCLUSION_HIERARCHY: tuple[str, ...] = (
    "WRONG_DESIGN",
    "WRONG_POPULATION",
    "WRONG_INTERVENTION",
    "WRONG_COMPARATOR",
    "WRONG_OUTCOME",
    "WRONG_SETTING",
    "WRONG_TIMEFRAME",
    "DUPLICATE_REPORT",
    "LANGUAGE",
    "NO_EXTRACTABLE_DATA",
    "CONFERENCE_ABSTRACT_ONLY",
    "OTHER",
)

_REASON_SYNONYMS: dict[str, str] = {
    "design": "WRONG_DESIGN",
    "not an rct": "WRONG_DESIGN",
    "case report": "WRONG_DESIGN",
    "editorial": "WRONG_DESIGN",
    "review": "WRONG_DESIGN",
    "population": "WRONG_POPULATION",
    "cohort": "WRONG_POPULATION",
    "animal": "WRONG_POPULATION",
    "in vitro": "WRONG_POPULATION",
    "pediatric": "WRONG_POPULATION",
    "intervention": "WRONG_INTERVENTION",
    "exposure": "WRONG_INTERVENTION",
    "drug": "WRONG_INTERVENTION",
    "comparator": "WRONG_COMPARATOR",
    "control": "WRONG_COMPARATOR",
    "placebo": "WRONG_COMPARATOR",
    "outcome": "WRONG_OUTCOME",
    "endpoint": "WRONG_OUTCOME",
    "setting": "WRONG_SETTING",
    "timeframe": "WRONG_TIMEFRAME",
    "follow-up": "WRONG_TIMEFRAME",
    "duration": "WRONG_TIMEFRAME",
    "duplicate": "DUPLICATE_REPORT",
    "language": "LANGUAGE",
    "non-english": "LANGUAGE",
    "no data": "NO_EXTRACTABLE_DATA",
    "no extractable": "NO_EXTRACTABLE_DATA",
    "conference abstract": "CONFERENCE_ABSTRACT_ONLY",
    "abstract only": "CONFERENCE_ABSTRACT_ONLY",
}

VALID_TA_DECISIONS: frozenset[str] = frozenset({"INCLUDE", "EXCLUDE", "MAYBE"})
VALID_FT_DECISIONS: frozenset[str] = frozenset({"INCLUDE", "EXCLUDE", "MAYBE"})
VALID_SOURCE_TYPES: frozenset[str] = frozenset({"database", "register", "other"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_ta_decision(raw: Optional[str]) -> Optional[str]:
    """Normalize human/AI decision inputs (``I``/``E``/``M``, ``UNSURE``, etc.)."""
    if raw is None:
        return None
    val = str(raw).strip().upper()
    if not val:
        return None
    mapping = {
        "I": "INCLUDE",
        "INC": "INCLUDE",
        "INCLUDE": "INCLUDE",
        "INCLUDED": "INCLUDE",
        "YES": "INCLUDE",
        "1": "INCLUDE",
        "E": "EXCLUDE",
        "EXC": "EXCLUDE",
        "EXCLUDE": "EXCLUDE",
        "EXCLUDED": "EXCLUDE",
        "NO": "EXCLUDE",
        "0": "EXCLUDE",
        "M": "MAYBE",
        "MAYBE": "MAYBE",
        "UNSURE": "MAYBE",
        "UNCLEAR": "MAYBE",
        "CONFLICT": "MAYBE",
    }
    if val in mapping:
        return mapping[val]
    raise ValueError(f"Invalid screening decision: {raw!r}")


def select_primary_exclusion_reason(
    candidates: str | Sequence[str] | None,
    hierarchy: Sequence[str] = DEFAULT_EXCLUSION_HIERARCHY,
) -> tuple[str, int]:
    """Return the single highest-priority ``(exclusion_code, rank)`` tuple.

    Rank is 1-indexed according to ``hierarchy``. Unknown text maps via
    keyword synonyms or falls back to ``("OTHER", len(hierarchy))``.
    """
    ordered = [c.strip().upper() for c in hierarchy if c and c.strip()]
    if not ordered:
        ordered = list(DEFAULT_EXCLUSION_HIERARCHY)

    if candidates is None:
        raw_items: list[str] = []
    elif isinstance(candidates, str):
        raw_items = [part.strip() for part in candidates.replace(";", ",").split(",") if part.strip()]
        if not raw_items and candidates.strip():
            raw_items = [candidates.strip()]
    else:
        raw_items = [str(item).strip() for item in candidates if str(item).strip()]

    best_idx: Optional[int] = None
    best_code = "OTHER"

    for item in raw_items:
        upper = item.upper().replace(" ", "_")
        if upper in ordered:
            idx = ordered.index(upper)
            if best_idx is None or idx < best_idx:
                best_idx = idx
                best_code = ordered[idx]
            continue

        lowered = item.lower()
        for needle, mapped_code in _REASON_SYNONYMS.items():
            if needle in lowered and mapped_code in ordered:
                idx = ordered.index(mapped_code)
                if best_idx is None or idx < best_idx:
                    best_idx = idx
                    best_code = mapped_code

    if best_idx is None:
        rank = ordered.index("OTHER") + 1 if "OTHER" in ordered else len(ordered)
        return ("OTHER", rank)
    return (best_code, best_idx + 1)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_key TEXT,
    source_name TEXT NOT NULL DEFAULT 'Unknown',
    source_type TEXT NOT NULL DEFAULT 'database' CHECK (source_type IN ('database', 'register', 'other')),
    title TEXT NOT NULL,
    abstract TEXT,
    authors TEXT NOT NULL DEFAULT '[]',
    first_author_norm TEXT,
    year TEXT,
    journal TEXT,
    volume TEXT,
    issue TEXT,
    start_page TEXT,
    pages TEXT,
    doi TEXT,
    pmid TEXT,
    pmcid TEXT,
    nct_id TEXT,
    url TEXT,
    pdf_path TEXT,
    keywords TEXT NOT NULL DEFAULT '[]',
    raw_metadata TEXT NOT NULL DEFAULT '{}',

    dedup_status TEXT NOT NULL DEFAULT 'UNIQUE'
        CHECK (dedup_status IN ('UNIQUE', 'MASTER', 'DUPLICATE_DROPPED', 'RESTORED')),
    dedup_cluster_id TEXT,
    dedup_master_id INTEGER,
    dedup_pass INTEGER,
    dedup_score REAL,
    dedup_reason TEXT,
    dedup_human_override TEXT,
    dedup_human_verified INTEGER NOT NULL DEFAULT 0,

    is_pilot INTEGER NOT NULL DEFAULT 0,
    asreview_rank INTEGER,
    asreview_score REAL,

    r1_decision TEXT,
    r1_reason TEXT,
    r1_timestamp TEXT,
    r2_decision TEXT,
    r2_reason TEXT,
    r2_source TEXT,
    r2_timestamp TEXT,

    ai_decision TEXT,
    ai_exclusion_code TEXT,
    ai_confidence REAL,
    ai_verbatim_quote TEXT,

    ta_conflict INTEGER NOT NULL DEFAULT 0,
    ta_consensus_decision TEXT,
    ta_consensus_reason TEXT,
    ta_resolved_by TEXT,
    ta_human_override TEXT,
    ta_human_verified INTEGER NOT NULL DEFAULT 0,

    ft_sought INTEGER NOT NULL DEFAULT 0,
    ft_retrieval_status TEXT,
    ft_not_retrieved_reason TEXT,
    ft_decision TEXT,
    ft_exclusion_code TEXT,
    ft_exclusion_reason TEXT,
    ft_exclusion_rank INTEGER,
    ft_verbatim_quote TEXT,
    ft_page_number INTEGER,
    ft_human_decision TEXT,
    ft_human_verified INTEGER NOT NULL DEFAULT 0,

    final_status TEXT NOT NULL DEFAULT 'PENDING_TA',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_doi ON records(doi);
CREATE INDEX IF NOT EXISTS idx_records_pmid ON records(pmid);
CREATE INDEX IF NOT EXISTS idx_records_nct ON records(nct_id);
CREATE INDEX IF NOT EXISTS idx_records_dedup_status ON records(dedup_status);
CREATE INDEX IF NOT EXISTS idx_records_final_status ON records(final_status);

CREATE TABLE IF NOT EXISTS dedup_gray_pairs (
    pair_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_a_id INTEGER NOT NULL,
    record_b_id INTEGER NOT NULL,
    title_similarity REAL,
    author_similarity REAL,
    flag_reason TEXT NOT NULL,
    human_override TEXT,
    human_verified INTEGER NOT NULL DEFAULT 0,
    resolved_at TEXT,
    UNIQUE(record_a_id, record_b_id)
);

CREATE TABLE IF NOT EXISTS nct_links (
    link_id INTEGER PRIMARY KEY AUTOINCREMENT,
    register_record_id INTEGER NOT NULL,
    paper_record_id INTEGER NOT NULL,
    nct_id TEXT NOT NULL,
    match_method TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    UNIQUE(register_record_id, paper_record_id)
);

CREATE TABLE IF NOT EXISTS pilot_runs (
    pilot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_size INTEGER NOT NULL,
    kappa REAL NOT NULL,
    observed_agreement REAL NOT NULL,
    passed INTEGER NOT NULL,
    threshold REAL NOT NULL,
    created_at TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS audit_sync_log (
    sync_id INTEGER PRIMARY KEY AUTOINCREMENT,
    csv_name TEXT NOT NULL,
    rows_processed INTEGER NOT NULL,
    rows_updated INTEGER NOT NULL,
    synced_at TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
"""


class ScreeningDB:
    """SQLite persistence layer for Stage 0 screening, deduplication, and audit sync."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> Optional[dict[str, Any]]:
        if row is None:
            return None
        item = dict(row)
        for json_col, default in (("authors", []), ("keywords", []), ("raw_metadata", {})):
            raw = item.get(json_col)
            if isinstance(raw, str):
                try:
                    item[json_col] = json.loads(raw)
                except json.JSONDecodeError:
                    item[json_col] = default
        return item

    def insert_records(self, records: Iterable[dict[str, Any]]) -> list[int]:
        """Insert normalized bibliographic/register records and return their new IDs."""
        now = utc_now()
        inserted_ids: list[int] = []
        with self.connect() as conn:
            for rec in records:
                title = str(rec.get("title") or "").strip()
                if not title:
                    continue
                source_type = str(rec.get("source_type") or "database").strip().lower()
                if source_type not in VALID_SOURCE_TYPES:
                    source_type = "database"
                authors_val = rec.get("authors") or []
                keywords_val = rec.get("keywords") or []
                raw_meta = rec.get("raw_metadata") or {}

                cur = conn.execute(
                    """
                    INSERT INTO records (
                        external_key, source_name, source_type, title, abstract,
                        authors, first_author_norm, year, journal, volume, issue,
                        start_page, pages, doi, pmid, pmcid, nct_id, url, pdf_path,
                        keywords, raw_metadata,
                        r1_decision, r1_reason, r2_decision, r2_reason, r2_source,
                        final_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.get("external_key"),
                        str(rec.get("source_name") or "Unknown"),
                        source_type,
                        title,
                        rec.get("abstract"),
                        json.dumps(list(authors_val), ensure_ascii=False),
                        rec.get("first_author_norm"),
                        str(rec.get("year")) if rec.get("year") else None,
                        rec.get("journal"),
                        str(rec.get("volume")) if rec.get("volume") else None,
                        str(rec.get("issue")) if rec.get("issue") else None,
                        str(rec.get("start_page")) if rec.get("start_page") else None,
                        str(rec.get("pages")) if rec.get("pages") else None,
                        rec.get("doi"),
                        str(rec.get("pmid")) if rec.get("pmid") else None,
                        rec.get("pmcid"),
                        rec.get("nct_id"),
                        rec.get("url"),
                        rec.get("pdf_path"),
                        json.dumps(list(keywords_val), ensure_ascii=False),
                        json.dumps(raw_meta, ensure_ascii=False),
                        normalize_ta_decision(rec.get("r1_decision")),
                        rec.get("r1_reason"),
                        normalize_ta_decision(rec.get("r2_decision")),
                        rec.get("r2_reason"),
                        rec.get("r2_source"),
                        "PENDING_TA",
                        now,
                        now,
                    ),
                )
                rid = int(cur.lastrowid)
                inserted_ids.append(rid)
                self._recompute_row_status(conn, rid)
        return inserted_ids

    def get_record(self, record_id: int) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
        return self._row_to_dict(row)

    def get_all_records(self, active_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM records"
        if active_only:
            query += " WHERE dedup_status != 'DUPLICATE_DROPPED'"
        query += " ORDER BY record_id ASC"
        with self.connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_dict(r) for r in rows if r is not None]

    def get_unscreened_ta_records(
        self, reviewer: str = "r1", order_by_active_learning: bool = True
    ) -> list[dict[str, Any]]:
        col = "r1_decision" if reviewer.lower() == "r1" else "r2_decision"
        order = (
            "ORDER BY CASE WHEN asreview_rank IS NULL THEN 1 ELSE 0 END, "
            "asreview_rank ASC, record_id ASC"
            if order_by_active_learning
            else "ORDER BY record_id ASC"
        )
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM records
                WHERE dedup_status != 'DUPLICATE_DROPPED'
                  AND ({col} IS NULL OR {col} = '')
                {order}
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows if r is not None]

    def update_record_fields(self, record_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = utc_now()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [record_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE records SET {cols} WHERE record_id = ?", vals)
            self._recompute_row_status(conn, record_id)

    def _compute_effective_ta(self, row: sqlite3.Row) -> tuple[Optional[str], int]:
        """Return ``(effective_ta_decision, ta_conflict_flag)``."""
        override = normalize_ta_decision(row["ta_human_override"])
        consensus = normalize_ta_decision(row["ta_consensus_decision"])
        r1 = normalize_ta_decision(row["r1_decision"])
        r2 = normalize_ta_decision(row["r2_decision"])

        if override is not None:
            return override, 0
        if consensus is not None:
            return consensus, 0

        if r1 and r2:
            if r1 == r2:
                return r1, 0
            return None, 1
        if r1:
            return r1, 0
        if r2:
            return r2, 0
        return None, 0

    def _recompute_row_status(self, conn: sqlite3.Connection, record_id: int) -> str:
        row = conn.execute(
            "SELECT * FROM records WHERE record_id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Record {record_id} not found.")

        if row["dedup_status"] == "DUPLICATE_DROPPED":
            final_status = "DUPLICATE_DROPPED"
            conn.execute(
                "UPDATE records SET final_status = ?, ta_conflict = 0 WHERE record_id = ?",
                (final_status, record_id),
            )
            return final_status

        effective_ta, conflict = self._compute_effective_ta(row)
        if conflict:
            final_status = "TA_CONFLICT"
            conn.execute(
                "UPDATE records SET ta_conflict = 1, ft_sought = 0, final_status = ? WHERE record_id = ?",
                (final_status, record_id),
            )
            return final_status

        if effective_ta is None:
            final_status = "PENDING_TA"
            conn.execute(
                "UPDATE records SET ta_conflict = 0, ft_sought = 0, final_status = ? WHERE record_id = ?",
                (final_status, record_id),
            )
            return final_status

        if effective_ta == "EXCLUDE":
            final_status = "TA_EXCLUDED"
            conn.execute(
                "UPDATE records SET ta_conflict = 0, ft_sought = 0, final_status = ? WHERE record_id = ?",
                (final_status, record_id),
            )
            return final_status

        # Effective T/A is INCLUDE or MAYBE -> moves to full-text sought
        ft_sought = 1
        retrieval = (row["ft_retrieval_status"] or "").strip().upper()
        if retrieval == "NOT_RETRIEVED":
            final_status = "FT_NOT_RETRIEVED"
        else:
            ft_eff = normalize_ta_decision(row["ft_human_decision"]) or normalize_ta_decision(
                row["ft_decision"]
            )
            if ft_eff == "INCLUDE":
                final_status = "INCLUDED"
            elif ft_eff == "EXCLUDE":
                final_status = "FT_EXCLUDED"
            elif ft_eff == "MAYBE":
                final_status = "FT_MAYBE"
            elif retrieval == "RETRIEVED":
                final_status = "FT_PENDING_ASSESSMENT"
            else:
                final_status = "FT_PENDING_RETRIEVAL"

        conn.execute(
            "UPDATE records SET ta_conflict = 0, ft_sought = ?, final_status = ? WHERE record_id = ?",
            (ft_sought, final_status, record_id),
        )
        return final_status

    def recompute_final_status(self, record_id: int) -> str:
        with self.connect() as conn:
            return self._recompute_row_status(conn, record_id)

    def record_ta_decision(
        self,
        record_id: int,
        reviewer: str,
        decision: str,
        reason: str = "",
        source: str = "human",
    ) -> str:
        norm = normalize_ta_decision(decision)
        if norm not in VALID_TA_DECISIONS:
            raise ValueError(f"Unsupported T/A decision: {decision!r}")
        now = utc_now()
        rev = reviewer.strip().lower()
        with self.connect() as conn:
            if rev in ("r1", "reviewer1", "reviewer_1"):
                conn.execute(
                    "UPDATE records SET r1_decision = ?, r1_reason = ?, r1_timestamp = ?, updated_at = ? WHERE record_id = ?",
                    (norm, reason, now, now, record_id),
                )
            elif rev in ("r2", "reviewer2", "reviewer_2"):
                conn.execute(
                    "UPDATE records SET r2_decision = ?, r2_reason = ?, r2_source = ?, r2_timestamp = ?, updated_at = ? WHERE record_id = ?",
                    (norm, reason, source, now, now, record_id),
                )
            else:
                raise ValueError(f"Unknown reviewer '{reviewer}'. Expected r1 or r2.")
            return self._recompute_row_status(conn, record_id)

    def resolve_ta_conflict(
        self,
        record_id: int,
        decision: str,
        reason: str = "",
        resolved_by: str = "adjudicator",
        verified: bool = True,
    ) -> str:
        norm = normalize_ta_decision(decision)
        if norm not in VALID_TA_DECISIONS:
            raise ValueError(f"Unsupported consensus decision: {decision!r}")
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE records
                SET ta_consensus_decision = ?, ta_consensus_reason = ?, ta_resolved_by = ?,
                    ta_conflict = 0, ta_human_verified = ?, updated_at = ?
                WHERE record_id = ?
                """,
                (norm, reason, resolved_by, 1 if verified else 0, now, record_id),
            )
            return self._recompute_row_status(conn, record_id)

    def record_fulltext_decision(
        self,
        record_id: int,
        retrieval_status: str,
        decision: Optional[str] = None,
        exclusion_reason: Optional[str] = None,
        exclusion_codes: str | Sequence[str] | None = None,
        verbatim_quote: Optional[str] = None,
        page_number: Optional[int] = None,
        not_retrieved_reason: Optional[str] = None,
        hierarchy: Sequence[str] = DEFAULT_EXCLUSION_HIERARCHY,
        human_decision: Optional[str] = None,
        human_verified: bool = False,
    ) -> str:
        ret_norm = str(retrieval_status or "").strip().upper()
        if ret_norm not in {"RETRIEVED", "NOT_RETRIEVED"}:
            raise ValueError(f"Invalid retrieval_status: {retrieval_status!r}")

        dec_norm = normalize_ta_decision(decision) if decision else None
        h_dec_norm = normalize_ta_decision(human_decision) if human_decision else None
        effective_dec = h_dec_norm or dec_norm

        ex_code = None
        ex_rank = None
        if ret_norm == "RETRIEVED" and effective_dec == "EXCLUDE":
            ex_code, ex_rank = select_primary_exclusion_reason(
                exclusion_codes if exclusion_codes is not None else exclusion_reason,
                hierarchy=hierarchy,
            )

        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE records
                SET ft_sought = 1,
                    ft_retrieval_status = ?,
                    ft_not_retrieved_reason = ?,
                    ft_decision = ?,
                    ft_exclusion_code = ?,
                    ft_exclusion_reason = ?,
                    ft_exclusion_rank = ?,
                    ft_verbatim_quote = ?,
                    ft_page_number = ?,
                    ft_human_decision = COALESCE(?, ft_human_decision),
                    ft_human_verified = ?,
                    updated_at = ?
                WHERE record_id = ?
                """,
                (
                    ret_norm,
                    not_retrieved_reason,
                    dec_norm,
                    ex_code,
                    exclusion_reason,
                    ex_rank,
                    verbatim_quote,
                    page_number,
                    h_dec_norm,
                    1 if human_verified else 0,
                    now,
                    record_id,
                ),
            )
            return self._recompute_row_status(conn, record_id)

    def add_gray_pair(
        self,
        record_a_id: int,
        record_b_id: int,
        title_similarity: float,
        author_similarity: float,
        flag_reason: str,
    ) -> None:
        a_id, b_id = sorted((int(record_a_id), int(record_b_id)))
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO dedup_gray_pairs (
                    record_a_id, record_b_id, title_similarity, author_similarity, flag_reason
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (a_id, b_id, float(title_similarity), float(author_similarity), flag_reason),
            )

    def get_gray_pairs(self, unresolved_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM dedup_gray_pairs"
        if unresolved_only:
            query += " WHERE human_verified = 0"
        query += " ORDER BY pair_id ASC"
        with self.connect() as conn:
            rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]

    def add_nct_link(
        self,
        register_record_id: int,
        paper_record_id: int,
        nct_id: str,
        match_method: str,
        confidence: float = 1.0,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO nct_links (
                    register_record_id, paper_record_id, nct_id, match_method, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(register_record_id),
                    int(paper_record_id),
                    nct_id.upper(),
                    match_method,
                    float(confidence),
                    utc_now(),
                ),
            )

    def get_nct_links(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM nct_links ORDER BY link_id ASC").fetchall()
        return [dict(r) for r in rows]

    def log_pilot_run(
        self,
        sample_size: int,
        kappa: float,
        observed_agreement: float,
        passed: bool,
        threshold: float,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO pilot_runs (
                    sample_size, kappa, observed_agreement, passed, threshold, created_at, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample_size,
                    kappa,
                    observed_agreement,
                    1 if passed else 0,
                    threshold,
                    utc_now(),
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )

    def get_latest_pilot_run(self) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM pilot_runs ORDER BY pilot_id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def log_audit_sync(
        self, csv_name: str, rows_processed: int, rows_updated: int, notes: str = ""
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_sync_log (csv_name, rows_processed, rows_updated, synced_at, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (csv_name, rows_processed, rows_updated, utc_now(), notes),
            )

    def check_downstream_ready(self, require_human_verified: bool = False) -> tuple[bool, list[str]]:
        """Gate downstream Stage 1/2 drafting until Stage 0 screening has zero blockers."""
        issues: list[str] = []
        with self.connect() as conn:
            gray_open = conn.execute(
                "SELECT COUNT(*) FROM dedup_gray_pairs WHERE human_verified = 0"
            ).fetchone()[0]
            if gray_open:
                issues.append(f"{gray_open} deduplication gray-zone pair(s) unverified.")

            conflicts = conn.execute(
                "SELECT COUNT(*) FROM records WHERE final_status = 'TA_CONFLICT'"
            ).fetchone()[0]
            if conflicts:
                issues.append(f"{conflicts} title/abstract conflict(s) unresolved.")

            pending_ta = conn.execute(
                "SELECT COUNT(*) FROM records WHERE final_status = 'PENDING_TA'"
            ).fetchone()[0]
            if pending_ta:
                issues.append(f"{pending_ta} active record(s) pending title/abstract screening.")

            pending_ft = conn.execute(
                "SELECT COUNT(*) FROM records WHERE final_status IN ('FT_PENDING_RETRIEVAL', 'FT_PENDING_ASSESSMENT', 'FT_MAYBE')"
            ).fetchone()[0]
            if pending_ft:
                issues.append(f"{pending_ft} sought full-text record(s) still pending assessment.")

            if require_human_verified:
                unverified_ft = conn.execute(
                    "SELECT COUNT(*) FROM records WHERE final_status IN ('INCLUDED', 'FT_EXCLUDED', 'FT_NOT_RETRIEVED') AND ft_human_verified = 0"
                ).fetchone()[0]
                if unverified_ft:
                    issues.append(f"{unverified_ft} full-text decision(s) await human_verified=1 sync.")

        return (len(issues) == 0, issues)
