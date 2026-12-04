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

    v112_to_legacy = {
        "no concerns": "PASS",
        "some concerns": "CONCERN",
        "serious concerns": "QUARANTINE",
    }
    legacy_to_v112 = {
        "PASS": "No concerns",
        "CONCERN": "Some concerns",
        "QUARANTINE": "Serious concerns",
    }

    updated = 0
    unverified = 0
    for row in rows:
        sid = (row.get("study_id") or "").strip()
        if not sid:
            continue
        raw_ovr = (row.get("human_override") or "").strip()
        ovr_upper = raw_ovr.upper()
        ovr_v112_mapped = v112_to_legacy.get(raw_ovr.lower(), "")
        override = ovr_v112_mapped or (ovr_upper if ovr_upper in {"PASS", "CONCERN", "QUARANTINE"} else "")

        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1
        rec = by_id.setdefault(sid, {"study_id": sid, "status": row.get("ai_rating") or "CONCERN"})
        if override in {"PASS", "CONCERN", "QUARANTINE"}:
            rec["status"] = override
            rec["overall_judgement"] = legacy_to_v112[override]
            rec["human_override"] = raw_ovr if ovr_v112_mapped else override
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
    payload["v1_1_2_summary_counts"] = {
        "No concerns": payload["summary_counts"]["PASS"],
        "Some concerns": payload["summary_counts"]["CONCERN"],
        "Serious concerns": payload["summary_counts"]["QUARANTINE"],
    }
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def _parse_signaling_summary(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for chunk in (raw or "").split(";"):
        part = chunk.strip()
        if "=" not in part:
            continue
        qid, ans = part.split("=", 1)
        if qid.strip() and ans.strip():
            parsed[qid.strip()] = ans.strip().upper()
    return parsed


def _sync_rob_domain_review(
    csv_path: Path,
    meta_dir: Path,
    *,
    tool: str,
    meta_filename: str,
    require_human_verified: bool,
) -> tuple[int, int, list[str]]:
    from meddraft_ai.appraisal.common import SignalingAnswer
    from meddraft_ai.appraisal.rob2 import (
        RoB2Result,
        compute_rob2_from_signaling,
        compute_rob2_weighted_summary,
        score_rob2_overall,
    )
    from meddraft_ai.appraisal.robins_i import (
        ROBINS_I_V2_DOMAINS,
        RobinsIResult,
        compute_robins_i_from_signaling,
        compute_robins_i_weighted_summary,
        score_robins_overall,
    )

    rows = _read_csv_rows(csv_path)
    meta_path = meta_dir / meta_filename
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "2.0", "tool": tool, "results": []}
    )
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_uid: dict[str, dict[str, Any]] = {}
    for item in payload.get("results") or []:
        if isinstance(item, dict) and item.get("study_id"):
            k = (str(item["study_id"]), str(item.get("outcome") or "Primary Outcome"))
            by_key[k] = item
            uid = str(item.get("unique_id") or "").strip().lower()
            if uid:
                by_uid[uid] = item

    updated = 0
    unverified = 0
    touched: set[tuple[str, str]] = set()
    sig_recompute: set[tuple[str, str]] = set()

    for row in rows:
        sid = (row.get("study_id") or "").strip()
        outcome = (row.get("outcome") or "Primary Outcome").strip()
        uid_raw = (row.get("unique_id") or "").strip()
        dom = (row.get("domain_or_item") or "").strip()
        if not sid and not uid_raw:
            continue
        key = (sid, outcome)
        rec = by_uid.get(uid_raw.lower()) if uid_raw else None
        if rec is None:
            rec = by_key.get(key)
        if rec is None:
            rec = {
                "unique_id": uid_raw or f"{sid}__{outcome}",
                "study_id": sid,
                "outcome": outcome,
                "domains": {},
                "overall_rating": row.get("overall_rating") or "",
            }
            by_key[key] = rec
        if uid_raw:
            rec.setdefault("unique_id", uid_raw)
            by_uid[uid_raw.lower()] = rec

        if row.get("weight") not in (None, ""):
            try:
                rec["weight"] = float(str(row["weight"]).strip())
            except ValueError:
                pass
        eff_var = (row.get("effect_or_variant") or "").strip()
        if eff_var:
            if tool == "rob2":
                rec["effect_of_interest"] = "adhering" if "pp" in eff_var.lower() or "adher" in eff_var.lower() else "assignment"
            else:
                rec["variant"] = "B" if "b" in eff_var.lower() or "pp" in eff_var.lower() else "A"

        override = (row.get("assessor_override") or row.get("human_override") or "").strip()
        just = (row.get("override_justification") or "").strip()
        pred_dir = (row.get("predicted_direction") or "").strip()
        notes = (row.get("reviewer_notes") or "").strip()
        sig_sum = (row.get("signaling_summary") or "").strip()
        verified = _is_truthy_verified(row.get("human_verified")) or bool(override)
        if not verified:
            unverified += 1

        # Sync edited signaling_summary answers (including WN/SN/WY/SY/NA) if present
        if sig_sum and dom and not dom.lower().startswith("overall"):
            dom_dict = rec.setdefault("domains", {}).setdefault(
                dom,
                {"domain": dom, "rating": row.get("ai_rating") or "", "signaling_answers": []},
            )
            parsed_sig = _parse_signaling_summary(sig_sum)
            existing_ans = {
                str(sa.get("question_id")): sa
                for sa in (dom_dict.get("signaling_answers") or [])
                if isinstance(sa, dict) and sa.get("question_id")
            }
            changed_sig = False
            for qid, new_ans in parsed_sig.items():
                old_obj = existing_ans.get(qid)
                if old_obj is None:
                    existing_ans[qid] = SignalingAnswer(question_id=qid, domain=dom, answer=new_ans).model_dump(mode="json")
                    changed_sig = True
                elif str(old_obj.get("answer") or "").upper() != new_ans:
                    old_obj["answer"] = new_ans
                    changed_sig = True
            if changed_sig:
                dom_dict["signaling_answers"] = list(existing_ans.values())
                sig_recompute.add(key)

        if override:
            if dom and dom in (rec.get("domains") or {}):
                rec["domains"][dom]["rating"] = override
                rec["domains"][dom]["assessor_judgement"] = override
                if just:
                    rec["domains"][dom]["override_justification"] = just
                touched.add(key)
            elif dom and not dom.lower().startswith("overall"):
                rec.setdefault("domains", {})[dom] = {
                    "domain": dom,
                    "rating": override,
                    "assessor_judgement": override,
                    "override_justification": just,
                    "signaling_answers": [],
                }
                touched.add(key)
            else:
                rec["overall_rating"] = override
                rec["assessor_overall"] = override
                if just:
                    rec["override_justification"] = just
            rec["human_override"] = override
            updated += 1
        elif verified:
            updated += 1

        if dom and dom in (rec.get("domains") or {}):
            if pred_dir:
                rec["domains"][dom]["predicted_direction_of_bias"] = pred_dir
            if notes:
                rec["domains"][dom]["domain_note"] = notes
        elif pred_dir:
            rec["predicted_direction_of_bias"] = pred_dir

        if just and not (dom and dom in (rec.get("domains") or {})):
            rec["override_justification"] = just
        if verified:
            rec["human_verified"] = True

    # Recompute domain scores if signaling answers changed without explicit domain override
    for key in sig_recompute:
        rec = by_key.get(key)
        if not rec:
            continue
        all_ans: list[SignalingAnswer] = []
        for dom_key, dom_obj in (rec.get("domains") or {}).items():
            if not isinstance(dom_obj, dict):
                continue
            for sa in dom_obj.get("signaling_answers") or []:
                if isinstance(sa, dict):
                    all_ans.append(SignalingAnswer.model_validate(sa))
        if tool == "rob2":
            recomp = compute_rob2_from_signaling(
                all_ans,
                study_id=str(rec.get("study_id") or ""),
                outcome=str(rec.get("outcome") or "Primary Outcome"),
                unique_id=str(rec.get("unique_id") or ""),
                effect_of_interest=str(rec.get("effect_of_interest") or "assignment"),
                weight=float(rec.get("weight") or 1.0),
            )
        else:
            recomp = compute_robins_i_from_signaling(
                all_ans,
                study_id=str(rec.get("study_id") or ""),
                outcome=str(rec.get("outcome") or "Primary Outcome"),
                unique_id=str(rec.get("unique_id") or ""),
                version=str(rec.get("version") or "v2"),  # type: ignore[arg-type]
                variant=str(rec.get("variant") or "A"),  # type: ignore[arg-type]
                weight=float(rec.get("weight") or 1.0),
                pre_specified_confounders=list(rec.get("pre_specified_confounders") or []),
            )
        for d_k, new_dom in recomp.domains.items():
            cur_dom = rec.setdefault("domains", {}).get(d_k)
            if isinstance(cur_dom, dict):
                was_overridden = (
                    cur_dom.get("assessor_judgement")
                    and cur_dom.get("algorithm_judgement")
                    and cur_dom.get("assessor_judgement") != cur_dom.get("algorithm_judgement")
                ) or bool(cur_dom.get("override_justification"))
                cur_dom["algorithm_judgement"] = new_dom.algorithm_judgement
                cur_dom["signaling_answers"] = [sa.model_dump(mode="json") for sa in new_dom.signaling_answers]
                if not was_overridden:
                    cur_dom["rating"] = new_dom.rating
                    cur_dom["assessor_judgement"] = new_dom.assessor_judgement
            else:
                rec["domains"][d_k] = new_dom.model_dump(mode="json")
        touched.add(key)

    for key in touched:
        rec = by_key.get(key)
        if not rec:
            continue
        dom_map = {
            k: str(v.get("assessor_judgement") or v.get("rating") or "")
            for k, v in (rec.get("domains") or {}).items()
            if isinstance(v, dict) and (v.get("assessor_judgement") or v.get("rating"))
        }
        if dom_map:
            if tool == "rob2":
                overall, multi = score_rob2_overall(dom_map)  # type: ignore[arg-type]
                rec["overall_rating"] = overall
                rec["algorithm_overall"] = overall
                rec["assessor_overall"] = overall
                rec["multiple_some_concerns_note"] = multi
            else:
                ov = score_robins_overall(dom_map)
                rec["overall_rating"] = ov
                rec["algorithm_overall"] = ov
                rec["assessor_overall"] = ov

    issues: list[str] = []
    if require_human_verified and unverified > 0:
        issues.append(f"{csv_path.name}: {unverified} {tool} row(s) unverified.")

    results_list = list({id(v): v for v in by_key.values()}.values())
    if tool == "rob2":
        try:
            typed_r2 = [RoB2Result.model_validate(r) for r in results_list]
            payload["weighted_summary"] = {
                "itt": compute_rob2_weighted_summary(typed_r2, effect_of_interest="assignment"),
                "pp": compute_rob2_weighted_summary(typed_r2, effect_of_interest="adhering"),
                "all": compute_rob2_weighted_summary(typed_r2),
            }
        except Exception:
            pass
    else:
        try:
            typed_ri = [RobinsIResult.model_validate(r) for r in results_list]
            if any(isinstance(r.get("domains"), dict) and set(r["domains"]) & set(ROBINS_I_V2_DOMAINS) for r in results_list):
                payload["weighted_summary"] = {
                    "variant_a": compute_robins_i_weighted_summary(typed_ri, variant_filter="A"),
                    "variant_b": compute_robins_i_weighted_summary(typed_ri, variant_filter="B"),
                    "all": compute_robins_i_weighted_summary(typed_ri),
                }
        except Exception:
            pass

    payload["results"] = results_list
    payload["study_count"] = len(results_list)
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows), updated, issues


def sync_appraisal_xlsx(
    xlsx_path: Path | str,
    *,
    meta_dir: Path | str,
    tool: str = "rob2",
    require_human_verified: bool = False,
) -> SyncReport:
    """Two-way sync from edited ``.xlsx`` workbook to ``meta/*.json``.

    Supports RoB 2.0, ROBINS-I V2, INSPECT-SR v1.1.2 (``Summary``, ``Check_Matrix_21``,
    ``PostPub_Recheck_Log``, ``Author_IPD_Log``), and GRADE (``Evidence_Profile`` /
    ``Summary_of_Findings``). Matches assessments case-insensitively, ingests edited
    judgements/responses/logs/verifications, and deterministically recomputes downstream
    summaries.
    """
    import openpyxl

    from meddraft_ai.appraisal.common import SignalingAnswer
    from meddraft_ai.appraisal.rob2 import (
        RoB2Result,
        compute_rob2_from_signaling,
        compute_rob2_weighted_summary,
        score_rob2_overall,
    )
    from meddraft_ai.appraisal.robins_i import (
        RobinsIResult,
        compute_robins_i_from_signaling,
        compute_robins_i_weighted_summary,
        score_robins_v2_overall,
    )

    wb_path = Path(xlsx_path)
    if not wb_path.is_file():
        raise FileNotFoundError(f"Appraisal workbook not found: {wb_path}")

    tool_key = (tool or "rob2").strip().lower().replace("-", "_")
    if tool_key == "inspect_sr":
        return sync_inspect_sr_xlsx(
            wb_path,
            meta_dir=meta_dir,
            require_human_verified=require_human_verified,
        )
    if tool_key == "grade":
        return sync_grade_xlsx(
            wb_path,
            meta_dir=meta_dir,
            require_human_verified=require_human_verified,
        )

    tool_norm = "rob2" if tool_key == "rob2" else "robins_i"
    meta_filename = "rob2_results.json" if tool_norm == "rob2" else "robins_i_results.json"
    m_dir = Path(meta_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    meta_path = m_dir / meta_filename

    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "2.0", "tool": tool_norm, "results": []}
    )
    by_uid: dict[str, dict[str, Any]] = {}
    for item in payload.get("results") or []:
        if isinstance(item, dict) and item.get("study_id"):
            uid = (str(item.get("unique_id") or "").strip() or f"{item['study_id']}__{item.get('outcome', 'Primary Outcome')}").lower()
            by_uid[uid] = item

    wb = openpyxl.load_workbook(wb_path, data_only=True)

    # 1. Read Signalling_Questions edits grouped by case-insensitive unique_id
    sig_rows_by_uid: dict[str, list[dict[str, Any]]] = {}
    rows_processed = 0
    if "Signalling_Questions" in wb.sheetnames:
        ws_sig = wb["Signalling_Questions"]
        headers = [str(ws_sig.cell(1, c).value or "").strip() for c in range(1, ws_sig.max_column + 1)]
        for r in range(2, ws_sig.max_row + 1):
            row_d = {headers[c]: ws_sig.cell(r, c + 1).value for c in range(len(headers)) if headers[c]}
            uid_s = str(row_d.get("Unique ID") or "").strip()
            if not uid_s:
                continue
            rows_processed += 1
            sig_rows_by_uid.setdefault(uid_s.lower(), []).append(row_d)

    # 2. Read Summary table edits (stop when blank separator before weighted summary table)
    sum_by_uid: dict[str, dict[str, Any]] = {}
    if "Summary" in wb.sheetnames:
        ws_sum = wb["Summary"]
        s_headers = [str(ws_sum.cell(1, c).value or "").strip() for c in range(1, ws_sum.max_column + 1)]
        for r in range(2, ws_sum.max_row + 1):
            first_cell = ws_sum.cell(r, 1).value
            if first_cell is None or str(first_cell).strip() == "":
                break
            row_d = {s_headers[c]: ws_sum.cell(r, c + 1).value for c in range(len(s_headers)) if s_headers[c]}
            sum_by_uid[str(first_cell).strip().lower()] = row_d

    all_uids = list(dict.fromkeys([*by_uid.keys(), *sum_by_uid.keys(), *sig_rows_by_uid.keys()]))
    updated = 0
    unverified_cnt = 0
    missing_override_justs: list[str] = []

    for uid_low in all_uids:
        existing = by_uid.get(uid_low, {})
        s_row = sum_by_uid.get(uid_low, {})
        q_rows = sig_rows_by_uid.get(uid_low, [])

        uid_display = str(
            s_row.get("Unique ID")
            or (q_rows[0].get("Unique ID") if q_rows else "")
            or existing.get("unique_id")
            or uid_low
        ).strip()
        study_id = str(
            s_row.get("Study ID")
            or (q_rows[0].get("Study ID") if q_rows else "")
            or existing.get("study_id")
            or uid_display
        ).strip()
        outcome = str(
            s_row.get("Outcome")
            or (q_rows[0].get("Outcome") if q_rows else "")
            or existing.get("outcome")
            or "Primary Outcome"
        ).strip()
        weight_raw = s_row.get("Weight") if s_row.get("Weight") not in (None, "") else existing.get("weight", 1.0)
        weight_val = float(weight_raw) if weight_raw not in (None, "") else 1.0

        # Build updated signaling answer list
        orig_ans_map: dict[str, dict[str, Any]] = {}
        for dom_obj in (existing.get("domains") or {}).values():
            if isinstance(dom_obj, dict):
                for sa in dom_obj.get("signaling_answers") or []:
                    if isinstance(sa, dict) and sa.get("question_id"):
                        orig_ans_map[str(sa["question_id"])] = dict(sa)

        sig_answers: list[SignalingAnswer] = []
        sig_changed = False
        explicit_dom_overrides: dict[str, str] = {}
        dom_justs: dict[str, str] = {}
        dom_dirs: dict[str, str] = {}
        dom_notes: dict[str, str] = {}
        verified = bool(existing.get("human_verified", False))

        if q_rows:
            for qr in q_rows:
                qid = str(qr.get("Question ID") or "").strip()
                dom = str(qr.get("Domain") or "").strip()
                resp = str(qr.get("Response") or "").strip()
                if qid:
                    old_sa = orig_ans_map.get(qid, {})
                    if old_sa and str(old_sa.get("answer") or "").strip().upper() != resp.upper():
                        sig_changed = True
                    pg_val = qr.get("Page")
                    pg_int = int(pg_val) if str(pg_val or "").strip().isdigit() else old_sa.get("page")
                    sig_answers.append(
                        SignalingAnswer(
                            question_id=qid,
                            domain=dom,
                            answer=resp or str(old_sa.get("answer") or "NI"),
                            verbatim_quote=str(qr.get("Verbatim Quote") or old_sa.get("verbatim_quote") or ""),
                            page=pg_int,
                            rationale=str(qr.get("Rationale") or old_sa.get("rationale") or ""),
                            quote_verified=bool(old_sa.get("quote_verified", True)),
                        )
                    )
                if _is_truthy_verified(qr.get("Human Verified")) or str(qr.get("Human Override") or "").strip():
                    verified = True
                # Check Assessor Judgement vs Algorithm Judgement on Signalling_Questions
                algo_col = str(qr.get("Algorithm Judgement") or "").strip()
                ass_col = str(qr.get("Assessor Judgement") or "").strip()
                ovr_col = str(qr.get("Human Override") or "").strip()
                just_col = str(qr.get("Override Justification") or "").strip()
                dir_col = str(qr.get("Predicted Direction") or "").strip()
                if ovr_col and dom:
                    explicit_dom_overrides[dom] = ovr_col
                elif ass_col and algo_col and ass_col != algo_col and dom:
                    explicit_dom_overrides[dom] = ass_col
                if just_col and dom:
                    dom_justs[dom] = just_col
                if dir_col and dom:
                    dom_dirs[dom] = dir_col
        else:
            for sa_d in orig_ans_map.values():
                sig_answers.append(SignalingAnswer.model_validate(sa_d))

        if not verified:
            unverified_cnt += 1

        # Apply Summary tab domain/note/overall overrides (Summary wins if modified vs existing)
        dom_short_map = (
            {
                "D1": "D1_randomization",
                "D2": "D2_deviations",
                "D3": "D3_missing_data",
                "D4": "D4_measurement",
                "D5": "D5_reported_result",
            }
            if tool_norm == "rob2"
            else {
                "D1": "D1_confounding",
                "D2": "D2_classification",
                "D3": "D3_selection",
                "D4": "D4_missing_data",
                "D5": "D5_measurement",
                "D6": "D6_reported_result",
            }
        )
        for short_k, full_dom in dom_short_map.items():
            if short_k in s_row and str(s_row[short_k] or "").strip():
                sum_val = str(s_row[short_k]).strip()
                prev_dom = (existing.get("domains") or {}).get(full_dom, {})
                prev_rating = str(prev_dom.get("assessor_judgement") or prev_dom.get("rating") or "").strip()
                if sum_val != prev_rating:
                    explicit_dom_overrides[full_dom] = sum_val
                    updated += 1
                elif prev_dom.get("assessor_judgement") and prev_dom.get("algorithm_judgement") and prev_dom.get("assessor_judgement") != prev_dom.get("algorithm_judgement") and not sig_changed:
                    explicit_dom_overrides.setdefault(full_dom, sum_val)
            note_key = f"{short_k} Note"
            if note_key in s_row and s_row[note_key] is not None:
                dom_notes[full_dom] = str(s_row[note_key]).strip()

        if tool_norm == "rob2":
            eff_raw = s_row.get("Aim") or (q_rows[0].get("Effect of Interest") if q_rows else "") or existing.get("effect_of_interest") or "assignment"
            prev_ov = str(existing.get("assessor_overall") or existing.get("overall_rating") or "").strip()
            sum_ov = str(s_row.get("Overall") or "").strip()
            manual_ov = sum_ov if (sum_ov and sum_ov != prev_ov and not sig_changed) else ""

            res_obj = compute_rob2_from_signaling(
                sig_answers,
                unique_id=uid_display,
                study_id=study_id,
                assessor=str(s_row.get("Assessor") or existing.get("assessor") or ""),
                reference=str(s_row.get("Reference") or existing.get("reference") or ""),
                study_design=str(s_row.get("Study Design") or existing.get("study_design") or "parallel"),  # type: ignore[arg-type]
                experimental=str(s_row.get("Experimental") or existing.get("experimental") or ""),
                comparator=str(s_row.get("Comparator") or existing.get("comparator") or ""),
                outcome=outcome,
                results_text=str(s_row.get("Result") or existing.get("results_text") or ""),
                effect_of_interest=str(eff_raw),
                adhering_deviations=list(existing.get("adhering_deviations") or []),
                weight=weight_val,
                sources=list(existing.get("sources") or []),
                protocol_linked=bool(existing.get("protocol_linked", False)),
                protocol_summary=str(existing.get("protocol_summary") or ""),
                assessor_domain_overrides=explicit_dom_overrides or None,  # type: ignore[arg-type]
                domain_override_justifications=dom_justs or None,
                domain_notes=dom_notes or None,
                domain_directions=dom_dirs or None,
                assessor_overall=manual_ov,
                override_justification=str(s_row.get("Override Justification") or existing.get("override_justification") or ""),
                overall_note=str(s_row.get("Overall Note") or existing.get("overall_note") or ""),
                predicted_direction_of_bias=str(s_row.get("Predicted Direction") or existing.get("predicted_direction_of_bias") or ""),
            ).model_copy(update={"human_verified": verified})
            eff_map = {k: v.assessor_judgement or v.rating for k, v in res_obj.domains.items()}
            if not manual_ov:
                ov, multi = score_rob2_overall(eff_map)
                res_obj = res_obj.model_copy(
                    update={"overall_rating": ov, "assessor_overall": ov, "multiple_some_concerns_note": multi}
                )
        else:
            var_raw = str(s_row.get("Variant") or (q_rows[0].get("Variant") if q_rows else "") or existing.get("variant") or "A")
            var_letter: Any = "B" if "b" in var_raw.lower() else "A"
            prev_ov = str(existing.get("assessor_overall") or existing.get("overall_rating") or "").strip()
            sum_ov = str(s_row.get("Overall") or "").strip()
            manual_ov = sum_ov if (sum_ov and sum_ov != prev_ov and not sig_changed) else ""

            prelim_data = existing.get("preliminary")
            from meddraft_ai.appraisal.robins_i import ConfounderEvaluationRecord, RobinsIPreliminaryConsiderations

            prelim_obj = RobinsIPreliminaryConsiderations.model_validate(prelim_data) if isinstance(prelim_data, dict) else None
            cf_objs = [
                ConfounderEvaluationRecord.model_validate(c)
                for c in (existing.get("confounding_factors") or [])
                if isinstance(c, dict)
            ]
            res_obj = compute_robins_i_from_signaling(
                sig_answers,
                unique_id=uid_display,
                study_id=study_id,
                assessor=str(s_row.get("Assessor") or existing.get("assessor") or ""),
                reference=str(s_row.get("Reference") or existing.get("reference") or ""),
                outcome=outcome,
                weight=weight_val,
                version="v2",
                variant=var_letter,
                pre_specified_confounders=list(existing.get("pre_specified_confounders") or []),
                co_interventions=list(existing.get("co_interventions") or []),
                preliminary=prelim_obj,
                confounding_factors=cf_objs,
                assessor_domain_overrides=explicit_dom_overrides or None,
                domain_override_justifications=dom_justs or None,
                domain_directions=dom_dirs or None,
                domain_notes=dom_notes or None,
                assessor_overall=manual_ov,
                override_justification=str(s_row.get("Override Justification") or existing.get("override_justification") or ""),
                predicted_direction_of_bias=str(s_row.get("Predicted Direction") or existing.get("predicted_direction_of_bias") or ""),
                require_override_justification=False,
            ).model_copy(update={"human_verified": verified})
            if not manual_ov and not res_obj.early_critical_stop:
                eff_map = {k: v.assessor_judgement or v.rating for k, v in res_obj.domains.items()}
                ov, _note = score_robins_v2_overall(eff_map)
                res_obj = res_obj.model_copy(update={"overall_rating": ov, "assessor_overall": ov})
            for d_name, d_obj in res_obj.domains.items():
                if (
                    d_obj.assessor_judgement
                    and d_obj.algorithm_judgement
                    and d_obj.assessor_judgement != d_obj.algorithm_judgement
                    and not (d_obj.override_justification or "").strip()
                ):
                    missing_override_justs.append(f"{uid_display}:{d_name}")
            if (
                res_obj.assessor_overall
                and res_obj.algorithm_overall
                and res_obj.assessor_overall != res_obj.algorithm_overall
                and not (res_obj.override_justification or "").strip()
            ):
                missing_override_justs.append(f"{uid_display}:Overall")

        if sig_changed or s_row:
            updated += 1
        by_uid[uid_low] = res_obj.model_dump(mode="json")

    results_list = list(by_uid.values())
    if tool_norm == "rob2":
        typed_r2 = [RoB2Result.model_validate(r) for r in results_list]
        payload["weighted_summary"] = {
            "itt": compute_rob2_weighted_summary(typed_r2, effect_of_interest="assignment"),
            "pp": compute_rob2_weighted_summary(typed_r2, effect_of_interest="adhering"),
            "all": compute_rob2_weighted_summary(typed_r2),
        }
    else:
        typed_ri = [RobinsIResult.model_validate(r) for r in results_list]
        payload["weighted_summary"] = {
            "variant_a": compute_robins_i_weighted_summary(typed_ri, variant_filter="A"),
            "variant_b": compute_robins_i_weighted_summary(typed_ri, variant_filter="B"),
            "all": compute_robins_i_weighted_summary(typed_ri),
        }

    issues: list[str] = []
    if require_human_verified and unverified_cnt > 0:
        issues.append(f"{wb_path.name}: {unverified_cnt} {tool_norm} study assessment(s) unverified.")
    if require_human_verified and missing_override_justs:
        issues.append(
            f"{wb_path.name}: missing override_justification for {', '.join(missing_override_justs)}."
        )

    payload["schema_version"] = "2.0"
    payload["tool"] = tool_norm
    payload["results"] = results_list
    payload["study_count"] = len(results_list)
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return SyncReport(
        files_synced=[wb_path.name],
        rows_processed=max(rows_processed, len(sum_by_uid)),
        rows_updated=updated,
        downstream_ready=not issues,
        blocking_issues=issues,
    )


def sync_inspect_sr_xlsx(
    xlsx_path: Path | str,
    *,
    meta_dir: Path | str,
    require_human_verified: bool = False,
) -> SyncReport:
    """Two-way sync from edited ``INSPECT_SR_Assessment.xlsx`` back to ``meta/inspect_sr_results.json``."""
    import openpyxl

    from meddraft_ai.appraisal.inspect_sr import (
        INSPECT_SR_DOMAIN_TITLES,
        InspectSRStudyResult,
        partition_inspect_sr_studies,
        resolve_inspect_sr_judgement,
    )

    wb_path = Path(xlsx_path)
    if not wb_path.is_file():
        raise FileNotFoundError(f"INSPECT-SR workbook not found: {wb_path}")

    m_dir = Path(meta_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    meta_path = m_dir / "inspect_sr_results.json"

    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "2.0", "tool": "inspect_sr", "version": "1.1.2", "results": []}
    )
    records_list: list[dict[str, Any]] = [
        item for item in (payload.get("results") or []) if isinstance(item, dict) and item.get("study_id")
    ]
    by_uid: dict[str, dict[str, Any]] = {}
    by_sid: dict[str, dict[str, Any]] = {}
    for item in records_list:
        sid = str(item["study_id"]).strip()
        uid = (str(item.get("unique_id") or "").strip() or f"{sid}__inspect_sr").lower()
        by_uid[uid] = item
        by_sid[sid.lower()] = item

    def _get_record(uid_raw: str, sid_raw: str) -> Optional[dict[str, Any]]:
        uid_k = uid_raw.strip().lower()
        sid_k = sid_raw.strip().lower()
        if uid_k and uid_k in by_uid:
            return by_uid[uid_k]
        if sid_k and sid_k in by_sid:
            return by_sid[sid_k]
        if not sid_raw.strip():
            return None
        new_rec: dict[str, Any] = {
            "study_id": sid_raw.strip(),
            "unique_id": uid_raw.strip() or f"{sid_raw.strip()}__inspect_sr",
            "status": "PASS",
            "overall_judgement": "No concerns",
            "domains": {},
            "recheck_log": {},
            "correspondence": {},
            "human_verified": False,
        }
        records_list.append(new_rec)
        by_uid[new_rec["unique_id"].lower()] = new_rec
        by_sid[sid_k] = new_rec
        return new_rec

    def _row_val(row: tuple[Any, ...], h_map: dict[str, int], col: str) -> Any:
        idx = h_map.get(col)
        if idx is None or idx >= len(row):
            return None
        return row[idx]

    def _row_str(row: tuple[Any, ...], h_map: dict[str, int], col: str) -> str:
        val = _row_val(row, h_map, col)
        return "" if val is None else str(val).strip()

    judgement_norm_map = {
        "no concerns": "No concerns",
        "some concerns": "Some concerns",
        "serious concerns": "Serious concerns",
        "pass": "No concerns",
        "concern": "Some concerns",
        "quarantine": "Serious concerns",
    }
    status_from_judgement = {
        "No concerns": ("PASS", False, False),
        "Some concerns": ("CONCERN", False, True),
        "Serious concerns": ("QUARANTINE", True, True),
    }

    wb = openpyxl.load_workbook(wb_path, data_only=True)
    rows_processed = 0
    updated = 0

    if "Summary" in wb.sheetnames:
        ws_sum = wb["Summary"]
        hdr = next(ws_sum.iter_rows(min_row=1, max_row=1, values_only=True), ())
        h_map = {str(h).strip(): idx for idx, h in enumerate(hdr) if h is not None}
        for row in ws_sum.iter_rows(min_row=2, values_only=True):
            uid_s = _row_str(row, h_map, "Unique ID")
            sid_s = _row_str(row, h_map, "Study ID")
            if not uid_s and not sid_s:
                continue
            rec = _get_record(uid_s, sid_s)
            if rec is None:
                continue
            rows_processed += 1
            if uid_s:
                rec["unique_id"] = uid_s
            assessor = _row_str(row, h_map, "Assessor")
            if assessor:
                rec["assessor"] = assessor
            reference = _row_str(row, h_map, "Reference")
            if reference:
                rec["reference"] = reference
            just = _row_str(row, h_map, "Overall Justification")
            if just:
                rec["overall_justification"] = just

            early_raw = _row_val(row, h_map, "Early Terminated")
            if early_raw is not None:
                rec["early_terminated"] = _is_truthy_verified(early_raw)
            early_chk = _row_str(row, h_map, "Early Stop Check")
            if early_chk:
                rec["early_termination_check"] = early_chk

            dom_col_map = (
                ("D1_post_publication", "D1 Post-Pub"),
                ("D2_conduct_governance", "D2 Conduct/Gov"),
                ("D3_text_figures", "D3 Text/Figures"),
                ("D4_results", "D4 Results"),
            )
            valid_dom_judgements = {
                "No concerns",
                "Some concerns",
                "Serious concerns",
                "Not assessed (early termination)",
            }
            doms = rec.setdefault("domains", {})
            for dom_k, col_k in dom_col_map:
                d_raw = _row_str(row, h_map, col_k)
                if d_raw in valid_dom_judgements:
                    d_dict = doms.setdefault(
                        dom_k,
                        {
                            "domain": dom_k,
                            "domain_title": INSPECT_SR_DOMAIN_TITLES.get(dom_k, dom_k),
                            "judgement": d_raw,
                            "checks": [],
                        },
                    )
                    d_dict["judgement"] = d_raw

            ov_raw = _row_str(row, h_map, "Overall Judgement")
            leg_raw = _row_str(row, h_map, "Legacy Status")
            ov_norm = judgement_norm_map.get(ov_raw.lower()) or judgement_norm_map.get(leg_raw.lower())
            if ov_norm:
                prev_ov = str(rec.get("overall_judgement") or "")
                rec["overall_judgement"] = ov_norm
                st, ex_p, ex_s = status_from_judgement[ov_norm]
                rec["status"] = st
                rec["exclude_in_primary_sensitivity"] = ex_p
                rec["exclude_in_sensitivity_analysis"] = ex_s
                rec["judgement_confirmed_by_reviewer"] = True
                if prev_ov and prev_ov != ov_norm:
                    rec["human_override"] = ov_norm

            hv_raw = _row_val(row, h_map, "Human Verified")
            if hv_raw is not None:
                rec["human_verified"] = _is_truthy_verified(hv_raw)
            updated += 1

    if "Check_Matrix_21" in wb.sheetnames:
        valid_dom_judgements_chk = {
            "No concerns",
            "Some concerns",
            "Serious concerns",
            "Not assessed (early termination)",
        }
        ws_chk = wb["Check_Matrix_21"]
        hdr = next(ws_chk.iter_rows(min_row=1, max_row=1, values_only=True), ())
        h_map = {str(h).strip(): idx for idx, h in enumerate(hdr) if h is not None}
        for row in ws_chk.iter_rows(min_row=2, values_only=True):
            uid_s = _row_str(row, h_map, "Unique ID")
            sid_s = _row_str(row, h_map, "Study ID")
            dom_s = _row_str(row, h_map, "Domain")
            cid_s = _row_str(row, h_map, "Check ID")
            if not (sid_s or uid_s) or not dom_s or not cid_s:
                continue
            rec = _get_record(uid_s, sid_s)
            if rec is None:
                continue
            rows_processed += 1
            doms = rec.setdefault("domains", {})
            d_dict = doms.setdefault(
                dom_s,
                {
                    "domain": dom_s,
                    "domain_title": _row_str(row, h_map, "Domain Title") or INSPECT_SR_DOMAIN_TITLES.get(dom_s, dom_s),
                    "judgement": "Some concerns",
                    "checks": [],
                },
            )
            dj_raw = _row_str(row, h_map, "Domain Judgement")
            if dj_raw in valid_dom_judgements_chk and "Summary" not in wb.sheetnames:
                d_dict["judgement"] = dj_raw

            checks = d_dict.setdefault("checks", [])
            target_chk = next((c for c in checks if isinstance(c, dict) and str(c.get("check_id")) == cid_s), None)
            if target_chk is None:
                target_chk = {
                    "check_id": cid_s,
                    "domain": dom_s,
                    "question": _row_str(row, h_map, "Official Question"),
                    "response": "Unclear",
                    "reviewer_comments": "",
                    "verbatim_quote": "",
                    "page": None,
                }
                checks.append(target_chk)

            resp_s = _row_str(row, h_map, "Response")
            if resp_s in {"Yes", "No", "Unclear", "Not applicable", "Not assessed (early termination)"}:
                target_chk["response"] = resp_s
            comm_s = _row_str(row, h_map, "Reviewer Comments")
            if comm_s:
                target_chk["reviewer_comments"] = comm_s
            quote_s = _row_str(row, h_map, "Verbatim Quote")
            if quote_s:
                target_chk["verbatim_quote"] = quote_s
            pg_raw = _row_val(row, h_map, "Page")
            if pg_raw is not None and str(pg_raw).strip():
                try:
                    target_chk["page"] = int(float(str(pg_raw).strip()))
                except (TypeError, ValueError):
                    pass

            if "Summary" not in wb.sheetnames:
                hv_chk = _row_val(row, h_map, "Human Verified")
                if hv_chk is not None:
                    rec["human_verified"] = _is_truthy_verified(hv_chk)
            updated += 1

    if "PostPub_Recheck_Log" in wb.sheetnames:
        ws_rec = wb["PostPub_Recheck_Log"]
        hdr = next(ws_rec.iter_rows(min_row=1, max_row=1, values_only=True), ())
        h_map = {str(h).strip(): idx for idx, h in enumerate(hdr) if h is not None}
        for row in ws_rec.iter_rows(min_row=2, values_only=True):
            uid_s = _row_str(row, h_map, "Unique ID")
            sid_s = _row_str(row, h_map, "Study ID")
            if not uid_s and not sid_s:
                continue
            rec = _get_record(uid_s, sid_s)
            if rec is None:
                continue
            ret_s = _row_str(row, h_map, "Retraction Status")
            if ret_s:
                rec["retraction_status"] = ret_s
            reg_s = _row_str(row, h_map, "Registration Timing")
            if reg_s:
                rec["registration_timing"] = reg_s
            lg = rec.setdefault("recheck_log", {})
            for field_k, col_k in (
                ("initial_check_date", "Initial Check Date"),
                ("presubmission_recheck_1_1_date", "Pre-Sub 1.1 Recheck"),
                ("presubmission_recheck_1_2_date", "Pre-Sub 1.2 Recheck"),
                ("post_meta_analysis_recheck_4_7_date", "Post-MA 4.7 Recheck"),
                ("recheck_notes", "Recheck Notes"),
            ):
                val_s = _row_str(row, h_map, col_k)
                if val_s:
                    lg[field_k] = val_s

    if "Author_IPD_Log" in wb.sheetnames:
        ws_ipd = wb["Author_IPD_Log"]
        hdr = next(ws_ipd.iter_rows(min_row=1, max_row=1, values_only=True), ())
        h_map = {str(h).strip(): idx for idx, h in enumerate(hdr) if h is not None}
        for row in ws_ipd.iter_rows(min_row=2, values_only=True):
            uid_s = _row_str(row, h_map, "Unique ID")
            sid_s = _row_str(row, h_map, "Study ID")
            if not uid_s and not sid_s:
                continue
            rec = _get_record(uid_s, sid_s)
            if rec is None:
                continue
            corr = rec.setdefault("correspondence", {})
            ac_raw = _row_val(row, h_map, "Authors Contacted")
            if ac_raw is not None:
                corr["authors_contacted"] = _is_truthy_verified(ac_raw)
            c_date = _row_str(row, h_map, "Contact Date")
            if c_date:
                corr["contact_date"] = c_date
            a_resp = _row_str(row, h_map, "Author Response Summary")
            if a_resp:
                corr["author_response_summary"] = a_resp
            ipd_req = _row_val(row, h_map, "IPD Requested")
            if ipd_req is not None:
                corr["ipd_requested"] = _is_truthy_verified(ipd_req)
            ipd_rec = _row_val(row, h_map, "IPD Received")
            if ipd_rec is not None:
                corr["ipd_received"] = _is_truthy_verified(ipd_rec)
            j_stat = _row_str(row, h_map, "Cochrane Journal Report Status")
            if j_stat in {"not_needed", "planned", "drafted", "submitted"}:
                corr["cochrane_journal_report_status"] = j_stat
            j_date = _row_str(row, h_map, "Journal Report Date")
            if j_date:
                corr["journal_report_date"] = j_date

    typed_results = [InspectSRStudyResult.model_validate(r) for r in records_list]
    unverified_cnt = sum(1 for r in typed_results if not r.human_verified)
    issues: list[str] = []
    if require_human_verified and unverified_cnt > 0:
        issues.append(f"{wb_path.name}: {unverified_cnt} INSPECT-SR study assessment(s) unverified.")

    summary_counts = {
        "PASS": sum(1 for r in typed_results if r.status == "PASS"),
        "CONCERN": sum(1 for r in typed_results if r.status == "CONCERN"),
        "QUARANTINE": sum(1 for r in typed_results if r.status == "QUARANTINE"),
    }
    judgements = [resolve_inspect_sr_judgement(r) for r in typed_results]
    v112_counts = {
        "No concerns": sum(1 for j in judgements if j == "No concerns"),
        "Some concerns": sum(1 for j in judgements if j == "Some concerns"),
        "Serious concerns": sum(1 for j in judgements if j == "Serious concerns"),
    }
    payload["schema_version"] = "2.0"
    payload["tool"] = "inspect_sr"
    payload["version"] = "1.1.2"
    payload["locked"] = not issues
    payload["study_count"] = len(typed_results)
    payload["summary_counts"] = summary_counts
    payload["v1_1_2_summary_counts"] = v112_counts
    payload["sensitivity_partitions"] = {
        "strict_primary": partition_inspect_sr_studies(typed_results, mode="strict_primary").model_dump(mode="json"),
        "inclusive_primary": partition_inspect_sr_studies(typed_results, mode="inclusive_primary").model_dump(mode="json"),
    }
    payload["results"] = [r.model_dump(mode="json") for r in typed_results]
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return SyncReport(
        files_synced=[wb_path.name],
        rows_processed=rows_processed,
        rows_updated=updated,
        downstream_ready=not issues,
        blocking_issues=issues,
    )


def sync_grade_xlsx(
    xlsx_path: Path | str,
    *,
    meta_dir: Path | str,
    require_human_verified: bool = False,
) -> SyncReport:
    """Two-way sync from edited ``GRADE_Summary_of_Findings.xlsx`` back to ``meta/grade_evidence_profile.json``."""
    import re
    import openpyxl

    wb_path = Path(xlsx_path)
    if not wb_path.is_file():
        raise FileNotFoundError(f"GRADE workbook not found: {wb_path}")

    m_dir = Path(meta_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    meta_path = m_dir / "grade_evidence_profile.json"

    payload: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if meta_path.is_file()
        else {"schema_version": "2.0", "tool": "grade", "profiles": []}
    )
    profiles_list: list[dict[str, Any]] = [
        p for p in (payload.get("profiles") or []) if isinstance(p, dict) and p.get("outcome")
    ]
    by_outcome: dict[str, dict[str, Any]] = {
        str(p["outcome"]).strip().lower(): p for p in profiles_list
    }

    certainty_meta = {
        "High": ("⊕⊕⊕⊕", "A", 4),
        "Moderate": ("⊕⊕⊕◯", "B", 3),
        "Low": ("⊕⊕◯◯", "C", 2),
        "Very Low": ("⊕◯◯◯", "D", 1),
    }

    def _parse_grade_certainty_label(raw: Any) -> Optional[str]:
        if raw is None:
            return None
        cleaned = (
            re.sub(r"\([^)]*\)", "", str(raw))
            .replace("⊕", "")
            .replace("◯", "")
            .strip()
            .lower()
        )
        return {
            "high": "High",
            "moderate": "Moderate",
            "low": "Low",
            "very low": "Very Low",
        }.get(cleaned)

    wb = openpyxl.load_workbook(wb_path, data_only=True)
    rows_processed = 0
    updated = 0

    if "Evidence_Profile" in wb.sheetnames:
        ws_ep = wb["Evidence_Profile"]
        hdr = next(ws_ep.iter_rows(min_row=1, max_row=1, values_only=True), ())
        h_map = {str(h).strip(): idx for idx, h in enumerate(hdr) if h is not None}
        out_idx = h_map.get("Outcome")
        cert_idx = h_map.get("Certainty (GRADE)")
        hv_idx = h_map.get("Human Verified")
        expl_idx = h_map.get("Explanations")

        if out_idx is not None:
            for row in ws_ep.iter_rows(min_row=2, values_only=True):
                raw_out = row[out_idx] if out_idx < len(row) else None
                out_name = "" if raw_out is None else str(raw_out).strip()
                if not out_name:
                    continue
                rows_processed += 1
                key = out_name.lower()
                prof = by_outcome.get(key)
                if prof is None:
                    prof = {"outcome": out_name, "certainty": "Low", "final_score": 2}
                    profiles_list.append(prof)
                    by_outcome[key] = prof

                raw_cert = row[cert_idx] if (cert_idx is not None and cert_idx < len(row)) else None
                parsed_cert = _parse_grade_certainty_label(raw_cert)
                hv_raw = row[hv_idx] if (hv_idx is not None and hv_idx < len(row)) else None
                hv_flag = _is_truthy_verified(hv_raw)

                if parsed_cert:
                    if parsed_cert != prof.get("certainty"):
                        prof["human_override"] = parsed_cert
                        hv_flag = True
                    sym, ltr, sc = certainty_meta[parsed_cert]
                    prof["certainty"] = parsed_cert
                    prof["certainty_symbol"] = sym
                    prof["certainty_letter"] = ltr
                    prof["final_score"] = sc

                if hv_raw is not None or parsed_cert:
                    prof["human_verified"] = bool(hv_flag)

                if expl_idx is not None and expl_idx < len(row) and row[expl_idx] is not None:
                    expl_txt = str(row[expl_idx]).strip()
                    if expl_txt:
                        prof["sof_footnote"] = expl_txt
                updated += 1

    elif "Summary_of_Findings" in wb.sheetnames:
        ws_sof = wb["Summary_of_Findings"]
        h_map = {}
        start_row = 2
        for r_idx, row in enumerate(ws_sof.iter_rows(values_only=True), start=1):
            vals = [str(c).strip() if c is not None else "" for c in row]
            if "Outcomes" in vals and "Certainty of the evidence (GRADE)" in vals:
                h_map = {v: i for i, v in enumerate(vals) if v}
                start_row = r_idx + 1
                break
        out_idx = h_map.get("Outcomes")
        cert_idx = h_map.get("Certainty of the evidence (GRADE)")
        if out_idx is not None:
            for row in ws_sof.iter_rows(min_row=start_row, values_only=True):
                raw_out = row[out_idx] if out_idx < len(row) else None
                out_str = "" if raw_out is None else str(raw_out).strip()
                if not out_str or out_str.upper() == "EXPLANATIONS":
                    break
                if out_str.startswith("—") or out_str.startswith("*Assumed"):
                    continue
                prof = by_outcome.get(out_str.lower())
                if prof is None:
                    base_out = re.sub(r"\s*\[[^\]]*\]\s*$", "", out_str).strip()
                    base_out = re.sub(r"\s*\([^)]*\)\s*$", "", base_out).strip()
                    prof = by_outcome.get(base_out.lower())
                if prof is None:
                    continue
                rows_processed += 1
                raw_cert = row[cert_idx] if (cert_idx is not None and cert_idx < len(row)) else None
                parsed_cert = _parse_grade_certainty_label(raw_cert)
                if parsed_cert:
                    if parsed_cert != prof.get("certainty"):
                        prof["human_override"] = parsed_cert
                        prof["human_verified"] = True
                    sym, ltr, sc = certainty_meta[parsed_cert]
                    prof["certainty"] = parsed_cert
                    prof["certainty_symbol"] = sym
                    prof["certainty_letter"] = ltr
                    prof["final_score"] = sc
                updated += 1

    unverified = [str(p.get("outcome") or "?") for p in profiles_list if not p.get("human_verified")]
    issues: list[str] = []
    if require_human_verified and unverified:
        issues.append(f"{wb_path.name}: unverified GRADE outcome(s): {', '.join(unverified)}.")

    payload["schema_version"] = "2.0"
    payload["tool"] = "grade"
    payload["profiles"] = profiles_list
    payload["outcome_count"] = len(profiles_list)
    payload["locked"] = not issues
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return SyncReport(
        files_synced=[wb_path.name],
        rows_processed=rows_processed,
        rows_updated=updated,
        downstream_ready=not issues,
        blocking_issues=issues,
    )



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
