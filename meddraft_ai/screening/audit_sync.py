"""Two-way CSV audit firewall: sync human edits from ``audit_exports/*.csv`` into ``screening.db``."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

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


_STAGE0_SYNC_ORDER: tuple[str, ...] = (
    "01_dedup_removed.csv",
    "01b_dedup_manual_check.csv",
    "reviewer_2_blind.csv",
    "conflicts_to_resolve.csv",
    "02_ta_irrelevant_excluded.csv",
    "03_ta_included_and_maybe.csv",
    "04_fulltext_audit.csv",
)

_META_SYNC_ORDER: tuple[str, ...] = (
    "extraction_review.csv",
    "inspect_sr_review.csv",
    "rob2_review.csv",
    "robins_i_review.csv",
    "jbi_nos_review.csv",
    "amstar2_robis_review.csv",
    "grade_review.csv",
)

_SYNC_ORDER: tuple[str, ...] = (*_STAGE0_SYNC_ORDER, *_META_SYNC_ORDER)


def _infer_meta_dir(csv_path: Path, explicit_meta_dir: Optional[Path | str]) -> Path:
    if explicit_meta_dir is not None:
        return Path(explicit_meta_dir)
    if csv_path.parent.name.lower() == "audit_exports":
        return csv_path.parent.parent / "meta"
    return csv_path.parent / "meta"


def _parse_override_value(raw_val: str, field_type: str) -> Any:
    val = (raw_val or "").strip()
    if val.upper() == "NOT_REPORTED":
        return "NOT_REPORTED"
    if field_type == "number":
        cleaned = val.replace(",", "")
        try:
            num = float(cleaned)
            return int(num) if num.is_integer() and "." not in cleaned else num
        except ValueError:
            return val
    if field_type == "boolean":
        low = val.lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
        return val
    if field_type == "list":
        if val.startswith("["):
            try:
                loaded = json.loads(val)
                if isinstance(loaded, list):
                    return loaded
            except json.JSONDecodeError:
                pass
        return [p.strip() for p in val.split(";") if p.strip()]
    return val


def _sync_extraction_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / "extracted_studies.json"
    meta_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8-sig"))

    studies_by_id: dict[str, dict[str, Any]] = {}
    for st in existing.get("studies") or []:
        if isinstance(st, dict) and st.get("study_id"):
            studies_by_id[str(st["study_id"])] = st

    updated = 0
    unverified_rows = 0
    for row in rows:
        sid = (row.get("study_id") or "").strip()
        field_name = (row.get("field") or "").strip()
        if not sid or not field_name:
            continue

        override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified_rows += 1

        st_entry = studies_by_id.setdefault(
            sid,
            {
                "study_id": sid,
                "pdf_path": row.get("pdf_path") or "",
                "pdf_hash": row.get("pdf_hash") or "",
                "template_name": row.get("template_name") or "custom_extraction_template",
                "cells": [],
            },
        )
        cells = list(st_entry.get("cells") or [])
        cell_idx = next((i for i, c in enumerate(cells) if c.get("field") == field_name), None)
        ftype = (row.get("field_type") or "string").strip().lower()

        if override:
            final_val = _parse_override_value(override, ftype)
            status = "HUMAN_OVERRIDDEN"
            updated += 1
        else:
            raw_val = row.get("value") or "NOT_REPORTED"
            final_val = _parse_override_value(raw_val, ftype)
            orig_status = (row.get("verification_status") or "VERIFIED").strip()
            status = "HUMAN_VERIFIED" if verified and orig_status != "NOT_REPORTED" else orig_status
            if verified:
                updated += 1

        page_raw = (row.get("page") or "").strip()
        page_num = int(page_raw) if page_raw.isdigit() else None
        new_cell = {
            "field": field_name,
            "value": final_val,
            "verbatim_quote": row.get("verbatim_quote") or "",
            "page": page_num,
            "section": row.get("section") or "",
            "verification_status": status,
        }
        if cell_idx is None:
            cells.append(new_cell)
        else:
            cells[cell_idx] = new_cell
        st_entry["cells"] = cells

    issues: list[str] = []
    if require_human_verified and unverified_rows > 0:
        issues.append(f"{csv_path.name}: {unverified_rows} extraction cell(s) remain unverified.")

    payload = {
        "schema_version": "1.0",
        "locked": not issues,
        "study_count": len(studies_by_id),
        "studies": list(studies_by_id.values()),
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _sync_inspect_sr_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / "inspect_sr_results.json"
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "1.0", "tool": "inspect_sr", "results": []}
    )
    by_id: dict[str, dict[str, Any]] = {
        str(r.get("study_id")): r
        for r in (payload.get("results") or [])
        if isinstance(r, dict) and r.get("study_id")
    }

    updated = 0
    unverified = 0
    for row in rows:
        sid = (row.get("study_id") or "").strip()
        if not sid:
            continue
        override = (row.get("human_override") or "").strip().upper()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        rec = by_id.setdefault(sid, {"study_id": sid, "status": row.get("ai_rating") or "CONCERN"})
        if override in {"PASS", "CONCERN", "QUARANTINE"}:
            rec["status"] = override
            rec["human_override"] = override
            rec["exclude_in_primary_sensitivity"] = override == "QUARANTINE"
            rec["exclude_in_sensitivity_analysis"] = override in {"CONCERN", "QUARANTINE"}
            updated += 1
        elif verified:
            updated += 1
        rec["human_verified"] = bool(verified)

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} INSPECT-SR study row(s) unverified.")

    results_list = list(by_id.values())
    payload["results"] = results_list
    payload["study_count"] = len(results_list)
    payload["summary_counts"] = {
        "PASS": sum(1 for r in results_list if r.get("status") == "PASS"),
        "CONCERN": sum(1 for r in results_list if r.get("status") == "CONCERN"),
        "QUARANTINE": sum(1 for r in results_list if r.get("status") == "QUARANTINE"),
    }
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _sync_rob_domain_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    tool: str,
    meta_filename: str,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    from meddraft_ai.appraisal.rob2 import score_rob2_overall
    from meddraft_ai.appraisal.robins_i import score_robins_overall

    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / meta_filename
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "1.0", "tool": tool, "results": []}
    )
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for item in payload.get("results") or []:
        if isinstance(item, dict) and item.get("study_id"):
            by_key[(str(item["study_id"]), str(item.get("outcome") or "Primary Outcome"))] = item

    updated = 0
    unverified = 0
    touched: set[tuple[str, str]] = set()
    for row in rows:
        sid = (row.get("study_id") or "").strip()
        outcome = (row.get("outcome") or "Primary Outcome").strip()
        dom = (row.get("domain_or_item") or "").strip()
        if not sid:
            continue
        key = (sid, outcome)
        rec = by_key.setdefault(
            key,
            {"study_id": sid, "outcome": outcome, "domains": {}, "overall_rating": row.get("overall_rating") or ""},
        )
        override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        if override:
            if dom and dom in (rec.get("domains") or {}):
                rec["domains"][dom]["rating"] = override
                touched.add(key)
            elif dom and not dom.lower().startswith("overall"):
                rec.setdefault("domains", {})[dom] = {"domain": dom, "rating": override, "signaling_answers": []}
                touched.add(key)
            else:
                rec["overall_rating"] = override
            rec["human_override"] = override
            updated += 1
        elif verified:
            updated += 1
        if verified:
            rec["human_verified"] = True

    for key in touched:
        rec = by_key[key]
        dom_map = {k: v["rating"] for k, v in (rec.get("domains") or {}).items() if isinstance(v, dict) and v.get("rating")}
        if dom_map:
            if tool == "rob2":
                overall, multi = score_rob2_overall(dom_map)  # type: ignore[arg-type]
                rec["overall_rating"] = overall
                rec["multiple_some_concerns_note"] = multi
            else:
                rec["overall_rating"] = score_robins_overall(dom_map)  # type: ignore[arg-type]

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} {tool} row(s) unverified.")

    payload["results"] = list(by_key.values())
    payload["study_count"] = len(payload["results"])
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _sync_jbi_nos_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / "jbi_nos_results.json"
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "1.0", "tool": "jbi_nos", "results": []}
    )
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in payload.get("results") or []:
        if isinstance(item, dict) and item.get("study_id"):
            by_key[
                (
                    str(item["study_id"]),
                    str(item.get("outcome") or "Primary Outcome"),
                    str(item.get("tool") or "jbi_cross_sectional"),
                )
            ] = item

    updated = 0
    unverified = 0
    for row in rows:
        sid = (row.get("study_id") or "").strip()
        outcome = (row.get("outcome") or "Primary Outcome").strip()
        tool = (row.get("tool") or "jbi_cross_sectional").strip()
        if not sid:
            continue
        rec = by_key.setdefault(
            (sid, outcome, tool),
            {"study_id": sid, "outcome": outcome, "tool": tool, "overall_rating": row.get("overall_rating") or ""},
        )
        override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        if override:
            rec["overall_rating"] = override
            rec["human_override"] = override
            updated += 1
        elif verified:
            updated += 1
        rec["human_verified"] = bool(verified)

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} JBI/NOS row(s) unverified.")

    payload["results"] = list(by_key.values())
    payload["study_count"] = len(payload["results"])
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _sync_amstar2_robis_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / "amstar2_robis_results.json"
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "1.0", "tool": "amstar2_robis", "results": []}
    )
    by_id: dict[str, dict[str, Any]] = {
        str(r.get("review_id")): r
        for r in (payload.get("results") or [])
        if isinstance(r, dict) and r.get("review_id")
    }

    updated = 0
    unverified = 0
    for row in rows:
        rid = (row.get("study_id") or "").strip()
        tool = (row.get("tool") or "").strip().lower()
        if not rid:
            continue
        rec = by_id.setdefault(rid, {"review_id": rid, "mode": "both"})
        override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        if override:
            if tool == "amstar2" and isinstance(rec.get("amstar2"), dict):
                rec["amstar2"]["overall_confidence"] = override
            elif tool == "robis" and isinstance(rec.get("robis"), dict):
                rec["robis"]["overall_risk"] = override
            rec["human_override"] = override
            updated += 1
        elif verified:
            updated += 1
        rec["human_verified"] = bool(verified)

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} AMSTAR2/ROBIS row(s) unverified.")

    payload["results"] = list(by_id.values())
    payload["review_count"] = len(payload["results"])
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _sync_grade_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / "grade_evidence_profile.json"
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "1.0", "tool": "grade", "profiles": []}
    )
    by_outcome: dict[str, dict[str, Any]] = {
        str(p.get("outcome")): p
        for p in (payload.get("profiles") or [])
        if isinstance(p, dict) and p.get("outcome")
    }
    label_to_score = {"high": 4, "moderate": 3, "low": 2, "very low": 1}

    updated = 0
    unverified = 0
    for row in rows:
        out_name = (row.get("outcome") or "").strip()
        if not out_name:
            continue
        prof = by_outcome.setdefault(
            out_name,
            {"outcome": out_name, "certainty": row.get("ai_certainty") or "Low"},
        )
        override = (row.get("human_override") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        if override:
            prof["certainty"] = override
            prof["human_override"] = override
            mapped = label_to_score.get(override.lower())
            if mapped is not None:
                prof["final_score"] = mapped
            updated += 1
        elif verified:
            updated += 1
        if (row.get("sof_footnote") or "").strip():
            prof["sof_footnote"] = row["sof_footnote"].strip()
        prof["human_verified"] = bool(verified)

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} GRADE outcome row(s) unverified.")

    payload["profiles"] = list(by_outcome.values())
    payload["outcome_count"] = len(payload["profiles"])
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def sync_csv_file(
    db: Optional[ScreeningDB],
    csv_path: Path | str,
    *,
    meta_dir: Optional[Path | str] = None,
    require_human_verified: bool = False,
) -> SyncReport:
    """Ingest human edits from one Stage 0–3 audit CSV into ``screening.db`` or ``meta/*.json``."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audit CSV not found: {p}")

    name = p.name.lower()
    meta_issues: list[str] = []

    if name in _STAGE0_SYNC_ORDER:
        if db is None:
            raise ValueError(f"ScreeningDB is required to sync Stage 0 file {p.name!r}.")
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
        else:
            proc, upd = _sync_04_fulltext_audit(db, p)
    elif name in _META_SYNC_ORDER:
        resolved_meta = _infer_meta_dir(p, meta_dir)
        if name == "extraction_review.csv":
            proc, upd, meta_issues = _sync_extraction_review(
                p, resolved_meta, require_human_verified=require_human_verified
            )
        elif name == "inspect_sr_review.csv":
            proc, upd, meta_issues = _sync_inspect_sr_review(
                p, resolved_meta, require_human_verified=require_human_verified
            )
        elif name == "rob2_review.csv":
            proc, upd, meta_issues = _sync_rob_domain_review(
                p, resolved_meta, tool="rob2", meta_filename="rob2_results.json",
                require_human_verified=require_human_verified,
            )
        elif name == "robins_i_review.csv":
            proc, upd, meta_issues = _sync_rob_domain_review(
                p, resolved_meta, tool="robins_i", meta_filename="robins_i_results.json",
                require_human_verified=require_human_verified,
            )
        elif name == "jbi_nos_review.csv":
            proc, upd, meta_issues = _sync_jbi_nos_review(
                p, resolved_meta, require_human_verified=require_human_verified
            )
        elif name == "amstar2_robis_review.csv":
            proc, upd, meta_issues = _sync_amstar2_robis_review(
                p, resolved_meta, require_human_verified=require_human_verified
            )
        else:
            proc, upd, meta_issues = _sync_grade_review(
                p, resolved_meta, require_human_verified=require_human_verified
            )
    else:
        raise ValueError(
            f"Unrecognized audit CSV filename {p.name!r}; no sync handler registered."
        )

    issues: list[str] = list(meta_issues)
    if db is not None:
        db_ready, db_issues = db.check_downstream_ready(require_human_verified=require_human_verified)
        issues.extend(db_issues)
        ready = db_ready and not meta_issues
    else:
        ready = not meta_issues

    return SyncReport(
        files_synced=[p.name],
        rows_processed=proc,
        rows_updated=upd,
        downstream_ready=ready,
        blocking_issues=issues,
    )


def sync_audit_directory(
    db: Optional[ScreeningDB],
    audit_dir: Path | str,
    *,
    meta_dir: Optional[Path | str] = None,
    require_human_verified: bool = False,
) -> SyncReport:
    """Ingest all present Stage 0–3 audit CSVs from ``projects/<study>/audit_exports/`` in order."""
    directory = Path(audit_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Audit directory not found: {directory}")

    resolved_meta = Path(meta_dir) if meta_dir is not None else directory.parent / "meta"
    report = SyncReport()
    all_issues: list[str] = []

    for fname in _SYNC_ORDER:
        if fname in _STAGE0_SYNC_ORDER and db is None:
            continue
        candidate = directory / fname
        if candidate.is_file():
            single = sync_csv_file(
                db,
                candidate,
                meta_dir=resolved_meta,
                require_human_verified=require_human_verified,
            )
            report.files_synced.extend(single.files_synced)
            report.rows_processed += single.rows_processed
            report.rows_updated += single.rows_updated
            all_issues.extend(single.blocking_issues)

    dedup_issues: list[str] = []
    seen_issues: set[str] = set()
    if db is not None:
        _db_ready, db_issues = db.check_downstream_ready(require_human_verified=require_human_verified)
        for iss in db_issues:
            if iss not in seen_issues:
                seen_issues.add(iss)
                dedup_issues.append(iss)
    for iss in all_issues:
        if iss not in seen_issues:
            seen_issues.add(iss)
            dedup_issues.append(iss)

    report.blocking_issues = dedup_issues
    report.downstream_ready = len(dedup_issues) == 0
    return report
