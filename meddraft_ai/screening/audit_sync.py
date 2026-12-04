"""Two-way CSV audit firewall: sync human edits from ``audit_exports/*.csv`` into ``screening.db``."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meddraft_ai.screening.active_screener import import_reviewer2_blind_csv
from meddraft_ai.screening.db import (
    ScreeningDB,
    normalize_ta_decision,
    select_primary_exclusion_reason,
    utc_now,
)
from meddraft_ai.screening.deduplicator import _merge_missing_metadata


@dataclass
class SyncReport:
    files_synced: list[str] = field(default_factory=list)
    rows_processed: int = 0
    rows_updated: int = 0
    downstream_ready: bool = False
    blocking_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_synced": self.files_synced,
            "rows_processed": self.rows_processed,
            "rows_updated": self.rows_updated,
            "downstream_ready": self.downstream_ready,
            "blocking_issues": self.blocking_issues,
        }


def _is_truthy_verified(raw: Any) -> bool:
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "verified"}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8-sig")
    return list(csv.DictReader(text.splitlines()))


def _sync_01_dedup_removed(db: ScreeningDB, path: Path) -> tuple[int, int]:
    rows = _read_csv_rows(path)
    updated = 0
    now = utc_now()
    with db.connect() as conn:
        for row in rows:
            rid_raw = (row.get("record_id") or "").strip()
            if not rid_raw:
                continue
            rid = int(rid_raw)
            override = (row.get("human_override") or "").strip().upper()
            verified = 1 if _is_truthy_verified(row.get("human_verified")) else 0

            if override == "RESTORE":
                conn.execute(
                    """
                    UPDATE records
                    SET dedup_status = 'RESTORED',
                        dedup_human_override = 'RESTORE',
                        dedup_human_verified = ?,
                        updated_at = ?
                    WHERE record_id = ?
                    """,
                    (verified, now, rid),
                )
                db._recompute_row_status(conn, rid)
                updated += 1
            elif override in {"KEEP_DROP", "DROP", ""}:
                if override == "KEEP_DROP":
                    conn.execute(
                        """
                        UPDATE records
                        SET dedup_status = 'DUPLICATE_DROPPED',
                            dedup_human_override = 'KEEP_DROP',
                            dedup_human_verified = ?,
                            updated_at = ?
                        WHERE record_id = ?
                        """,
                        (verified, now, rid),
                    )
                    db._recompute_row_status(conn, rid)
                    updated += 1
    db.log_audit_sync(path.name, len(rows), updated)
    return len(rows), updated


def _sync_01b_gray_zone(db: ScreeningDB, path: Path) -> tuple[int, int]:
    rows = _read_csv_rows(path)
    updated = 0
    now = utc_now()
    for row in rows:
        pair_raw = (row.get("pair_id") or "").strip()
        a_raw = (row.get("record_a_id") or "").strip()
        b_raw = (row.get("record_b_id") or "").strip()
        override = (row.get("human_override") or "").strip().upper()
        verified = _is_truthy_verified(row.get("human_verified"))
        if not override and not verified:
            continue
        if not a_raw or not b_raw:
            continue
        id_a, id_b = int(a_raw), int(b_raw)

        with db.connect() as conn:
            if pair_raw:
                conn.execute(
                    """
                    UPDATE dedup_gray_pairs
                    SET human_override = ?, human_verified = ?, resolved_at = ?
                    WHERE pair_id = ?
                    """,
                    (override or "KEEP_SEPARATE", 1 if (verified or override) else 0, now, int(pair_raw)),
                )
            else:
                lo, hi = sorted((id_a, id_b))
                conn.execute(
                    """
                    UPDATE dedup_gray_pairs
                    SET human_override = ?, human_verified = ?, resolved_at = ?
                    WHERE record_a_id = ? AND record_b_id = ?
                    """,
                    (override or "KEEP_SEPARATE", 1 if (verified or override) else 0, now, lo, hi),
                )

        if override in {"MERGE_KEEP_A", "MERGE_KEEP_B"}:
            keep_id = id_a if override == "MERGE_KEEP_A" else id_b
            drop_id = id_b if override == "MERGE_KEEP_A" else id_a
            keep_rec = db.get_record(keep_id)
            drop_rec = db.get_record(drop_id)
            if keep_rec and drop_rec:
                merged = _merge_missing_metadata(keep_rec, drop_rec)
                db.update_record_fields(
                    keep_id,
                    doi=merged.get("doi"),
                    pmid=merged.get("pmid"),
                    pmcid=merged.get("pmcid"),
                    nct_id=merged.get("nct_id"),
                    abstract=merged.get("abstract"),
                    journal=merged.get("journal"),
                    volume=merged.get("volume"),
                    issue=merged.get("issue"),
                    start_page=merged.get("start_page"),
                    pages=merged.get("pages"),
                    year=merged.get("year"),
                    dedup_status="MASTER",
                    dedup_human_verified=1,
                )
                db.update_record_fields(
                    drop_id,
                    dedup_status="DUPLICATE_DROPPED",
                    dedup_master_id=keep_id,
                    dedup_pass=4,
                    dedup_reason=f"MANUAL_{override}",
                    dedup_human_override=override,
                    dedup_human_verified=1,
                )
        elif override == "KEEP_SEPARATE":
            for rid in (id_a, id_b):
                rec = db.get_record(rid)
                if rec and rec.get("dedup_status") == "DUPLICATE_DROPPED":
                    db.update_record_fields(
                        rid,
                        dedup_status="RESTORED",
                        dedup_human_override="KEEP_SEPARATE",
                        dedup_human_verified=1,
                    )
        updated += 1

    db.log_audit_sync(path.name, len(rows), updated)
    return len(rows), updated


def _sync_ta_audit_csv(db: ScreeningDB, path: Path) -> tuple[int, int]:
    rows = _read_csv_rows(path)
    updated = 0
    for row in rows:
        rid_raw = (row.get("record_id") or "").strip()
        if not rid_raw:
            continue
        rid = int(rid_raw)
        raw_override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified"))
        if not raw_override and not verified:
            continue

        fields: dict[str, Any] = {}
        if raw_override:
            fields["ta_human_override"] = normalize_ta_decision(raw_override)
        if verified:
            fields["ta_human_verified"] = 1
        if fields:
            db.update_record_fields(rid, **fields)
            updated += 1
    db.log_audit_sync(path.name, len(rows), updated)
    return len(rows), updated


def _sync_conflicts_csv(db: ScreeningDB, path: Path) -> tuple[int, int]:
    rows = _read_csv_rows(path)
    updated = 0
    for row in rows:
        rid_raw = (row.get("record_id") or "").strip()
        raw_override = (row.get("human_override") or "").strip()
        if not rid_raw or not raw_override:
            continue
        rid = int(rid_raw)
        reason = (row.get("resolution_reason") or "").strip()
        raw_ver = row.get("human_verified")
        verified = True if raw_ver in (None, "") else _is_truthy_verified(raw_ver)
        db.resolve_ta_conflict(
            rid,
            decision=raw_override,
            reason=reason,
            resolved_by="human_csv_audit",
            verified=verified,
        )
        updated += 1
    db.log_audit_sync(path.name, len(rows), updated)
    return len(rows), updated


def _sync_04_fulltext_audit(db: ScreeningDB, path: Path) -> tuple[int, int]:
    rows = _read_csv_rows(path)
    updated = 0
    for row in rows:
        rid_raw = (row.get("record_id") or "").strip()
        if not rid_raw:
            continue
        rid = int(rid_raw)
        retrieval = (row.get("ft_retrieval_status") or "").strip().upper()
        human_dec_raw = (row.get("human_decision") or "").strip()
        ft_dec_raw = (row.get("ft_decision") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified"))

        if not retrieval and not human_dec_raw and not verified:
            continue

        eff_retrieval = retrieval if retrieval in {"RETRIEVED", "NOT_RETRIEVED"} else (
            "RETRIEVED" if (human_dec_raw or ft_dec_raw) else ""
        )
        if not eff_retrieval:
            continue

        ex_reason = (row.get("ft_exclusion_reason") or "").strip()
        ex_code = (row.get("ft_exclusion_code") or "").strip()
        quote = (row.get("ft_verbatim_quote") or "").strip() or None
        page_raw = (row.get("ft_page_number") or "").strip()
        page_num = int(page_raw) if page_raw.isdigit() else None
        not_ret_reason = (row.get("ft_not_retrieved_reason") or "").strip() or None

        eff_h_dec = normalize_ta_decision(human_dec_raw) if human_dec_raw else None
        eff_ft_dec = normalize_ta_decision(ft_dec_raw) if ft_dec_raw else eff_h_dec

        codes_input = ex_code if ex_code else ex_reason
        if eff_retrieval == "RETRIEVED" and (eff_h_dec or eff_ft_dec) == "EXCLUDE":
            ex_code_norm, _ = select_primary_exclusion_reason(codes_input)
        else:
            ex_code_norm = ex_code or None

        db.record_fulltext_decision(
            rid,
            retrieval_status=eff_retrieval,
            decision=eff_ft_dec,
            exclusion_reason=ex_reason or None,
            exclusion_codes=ex_code_norm,
            verbatim_quote=quote,
            page_number=page_num,
            not_retrieved_reason=not_ret_reason,
            human_decision=eff_h_dec,
            human_verified=verified,
        )
        updated += 1
    db.log_audit_sync(path.name, len(rows), updated)
    return len(rows), updated


def sync_csv_file(
    db: ScreeningDB,
    csv_path: Path | str,
    *,
    require_human_verified: bool = False,
) -> SyncReport:
    """Ingest human edits from one audit CSV into ``screening.db``."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audit CSV not found: {p}")

    name = p.name.lower()
    if name == "01_dedup_removed.csv":
        proc, upd = _sync_01_dedup_removed(db, p)
    elif name == "01b_dedup_manual_check.csv":
        proc, upd = _sync_01b_gray_zone(db, p)
    elif name == "reviewer_2_blind.csv":
        res = import_reviewer2_blind_csv(db, p)
        proc, upd = res["processed"], res["updated"]
    elif name == "conflicts_to_resolve.csv":
        proc, upd = _sync_conflicts_csv(db, p)
    elif name in {"02_ta_irrelevant_excluded.csv", "03_ta_included_and_maybe.csv"}:
        proc, upd = _sync_ta_audit_csv(db, p)
    elif name == "04_fulltext_audit.csv":
        proc, upd = _sync_04_fulltext_audit(db, p)
    else:
        raise ValueError(
            f"Unrecognized audit CSV filename {p.name!r}; no sync handler registered."
        )

    ready, issues = db.check_downstream_ready(require_human_verified=require_human_verified)
    return SyncReport(
        files_synced=[p.name],
        rows_processed=proc,
        rows_updated=upd,
        downstream_ready=ready,
        blocking_issues=issues,
    )


_SYNC_ORDER: tuple[str, ...] = (
    "01_dedup_removed.csv",
    "01b_dedup_manual_check.csv",
    "reviewer_2_blind.csv",
    "conflicts_to_resolve.csv",
    "02_ta_irrelevant_excluded.csv",
    "03_ta_included_and_maybe.csv",
    "04_fulltext_audit.csv",
)


def sync_audit_directory(
    db: ScreeningDB,
    audit_dir: Path | str,
    *,
    require_human_verified: bool = False,
) -> SyncReport:
    """Ingest all present audit CSVs from ``projects/<study>/audit_exports/`` in order."""
    directory = Path(audit_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Audit directory not found: {directory}")

    report = SyncReport()
    for fname in _SYNC_ORDER:
        candidate = directory / fname
        if candidate.is_file():
            single = sync_csv_file(
                db, candidate, require_human_verified=require_human_verified
            )
            report.files_synced.extend(single.files_synced)
            report.rows_processed += single.rows_processed
            report.rows_updated += single.rows_updated

    ready, issues = db.check_downstream_ready(require_human_verified=require_human_verified)
    report.downstream_ready = ready
    report.blocking_issues = issues
    return report
