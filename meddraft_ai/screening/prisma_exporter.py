"""Deterministic PRISMA 2020 / PRISMA-ScR / PRIOR balancer and 8-file CSV audit pack exporter."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from meddraft_ai.screening.db import ScreeningDB


class PrismaBalanceError(ValueError):
    """Raised when deterministic flow-diagram counts violate PRISMA/PRIOR arithmetic."""


FRAMEWORK_LABELS: dict[str, dict[str, str]] = {
    "prisma2020": {
        "framework_name": "PRISMA 2020",
        "identified_databases": "Records identified from databases",
        "identified_registers": "Records identified from registers (ClinicalTrials.gov)",
        "identified_other": "Records identified from other sources",
        "duplicates_removed": "Duplicate records removed before screening",
        "records_screened": "Records screened (Title & Abstract)",
        "records_excluded_ta": "Records excluded (Title & Abstract)",
        "reports_sought": "Reports sought for retrieval",
        "reports_not_retrieved": "Reports not retrieved",
        "reports_assessed": "Reports assessed for eligibility (Full-Text)",
        "reports_excluded_ft": "Reports excluded (Full-Text)",
        "studies_included": "Studies included in review",
    },
    "prisma_scr": {
        "framework_name": "PRISMA-ScR",
        "identified_databases": "Records identified from databases",
        "identified_registers": "Records identified from registers (ClinicalTrials.gov)",
        "identified_other": "Records identified from grey/other sources",
        "duplicates_removed": "Duplicate records removed",
        "records_screened": "Sources screened (Title & Abstract)",
        "records_excluded_ta": "Sources excluded at Title & Abstract",
        "reports_sought": "Full-text sources sought for retrieval",
        "reports_not_retrieved": "Full-text sources not retrieved",
        "reports_assessed": "Full-text sources assessed for eligibility",
        "reports_excluded_ft": "Full-text sources excluded with reasons",
        "studies_included": "Sources of evidence included in scoping review",
    },
    "prior": {
        "framework_name": "PRIOR (Overviews of Reviews)",
        "identified_databases": "Systematic review records identified from databases",
        "identified_registers": "Protocols/records identified from registers",
        "identified_other": "Records identified from other sources",
        "duplicates_removed": "Duplicate systematic review records removed",
        "records_screened": "Records screened (Title & Abstract)",
        "records_excluded_ta": "Records excluded (Title & Abstract)",
        "reports_sought": "Full-text reviews sought for retrieval",
        "reports_not_retrieved": "Full-text reviews not retrieved",
        "reports_assessed": "Full-text reviews assessed for eligibility",
        "reports_excluded_ft": "Full-text reviews excluded with reasons",
        "studies_included": "Overviews / systematic reviews included",
    },
}


def compute_prisma_stats(
    db: ScreeningDB,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Compute and assert deterministic PRISMA/PRIOR flow counts from ``screening.db``."""
    all_records = db.get_all_records(active_only=False)

    identified_databases = sum(1 for r in all_records if r.get("source_type") == "database")
    identified_registers = sum(1 for r in all_records if r.get("source_type") == "register")
    identified_other = sum(
        1 for r in all_records if r.get("source_type") not in {"database", "register"}
    )
    identified_total = len(all_records)

    duplicates_removed = sum(
        1 for r in all_records if r.get("dedup_status") == "DUPLICATE_DROPPED"
    )
    active_records = [
        r for r in all_records if r.get("dedup_status") != "DUPLICATE_DROPPED"
    ]
    records_screened = len(active_records)

    ta_pending = sum(
        1 for r in active_records if r.get("final_status") in {"PENDING_TA", "TA_CONFLICT"}
    )
    records_excluded_ta = sum(
        1 for r in active_records if r.get("final_status") == "TA_EXCLUDED"
    )
    reports_sought = sum(1 for r in active_records if int(r.get("ft_sought") or 0) == 1)

    reports_not_retrieved = sum(
        1 for r in active_records if r.get("final_status") == "FT_NOT_RETRIEVED"
    )
    reports_assessed = sum(
        1
        for r in active_records
        if int(r.get("ft_sought") or 0) == 1
        and r.get("final_status") != "FT_NOT_RETRIEVED"
    )

    ft_excluded_rows = [
        r for r in active_records if r.get("final_status") == "FT_EXCLUDED"
    ]
    reports_excluded_ft = len(ft_excluded_rows)
    ft_pending = sum(
        1
        for r in active_records
        if r.get("final_status") in {"FT_PENDING_RETRIEVAL", "FT_PENDING_ASSESSMENT", "FT_MAYBE"}
    )
    studies_included = sum(
        1 for r in active_records if r.get("final_status") == "INCLUDED"
    )

    reason_counts = Counter(
        (r.get("ft_exclusion_code") or "OTHER") for r in ft_excluded_rows
    )

    stats: dict[str, Any] = {
        "identified_databases": identified_databases,
        "identified_registers": identified_registers,
        "identified_other": identified_other,
        "identified_total": identified_total,
        "duplicates_removed": duplicates_removed,
        "records_screened": records_screened,
        "ta_pending": ta_pending,
        "records_excluded_ta": records_excluded_ta,
        "reports_sought": reports_sought,
        "reports_not_retrieved": reports_not_retrieved,
        "reports_assessed": reports_assessed,
        "ft_pending": ft_pending,
        "reports_excluded_ft": reports_excluded_ft,
        "studies_included": studies_included,
        "ft_exclusion_reasons": dict(sorted(reason_counts.items())),
        "nct_cross_links": len(db.get_nct_links()),
    }
    assert_prisma_balance(stats, strict=strict)
    return stats


def assert_prisma_balance(stats: dict[str, Any], *, strict: bool = False) -> None:
    """Assert every PRISMA 2020 / PRISMA-ScR / PRIOR accounting equation."""
    if (
        stats["identified_databases"]
        + stats["identified_registers"]
        + stats["identified_other"]
        != stats["identified_total"]
    ):
        raise PrismaBalanceError("Identified source subtotal mismatch.")

    if stats["identified_total"] - stats["duplicates_removed"] != stats["records_screened"]:
        raise PrismaBalanceError(
            f"identified ({stats['identified_total']}) - duplicates ({stats['duplicates_removed']}) "
            f"!= screened ({stats['records_screened']})."
        )

    if (
        stats["records_screened"] - stats["records_excluded_ta"] - stats["ta_pending"]
        != stats["reports_sought"]
    ):
        raise PrismaBalanceError(
            "screened - abstract_excluded - ta_pending != reports_sought."
        )

    if stats["reports_sought"] - stats["reports_not_retrieved"] != stats["reports_assessed"]:
        raise PrismaBalanceError(
            "sought - not_retrieved != assessed."
        )

    reasons_total = sum(stats.get("ft_exclusion_reasons", {}).values())
    if reasons_total != stats["reports_excluded_ft"]:
        raise PrismaBalanceError(
            f"Sum of full-text exclusion reasons ({reasons_total}) != reports_excluded_ft ({stats['reports_excluded_ft']})."
        )

    if (
        stats["reports_assessed"] - reasons_total - stats["ft_pending"]
        != stats["studies_included"]
    ):
        raise PrismaBalanceError(
            "assessed - sum(reasons) - ft_pending != included."
        )

    if strict and (stats["ta_pending"] != 0 or stats["ft_pending"] != 0):
        raise PrismaBalanceError(
            f"Strict PRISMA gate failed: ta_pending={stats['ta_pending']}, ft_pending={stats['ft_pending']}."
        )


def evaluate_prisma_balance(stats: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Tri-state PRISMA balance evaluator returning ``PASS``, ``FAIL``, or ``VACUOUS``."""
    if not stats or int(stats.get("identified_total", 0) or 0) == 0:
        return {"verdict": "VACUOUS", "error": ""}
    try:
        assert_prisma_balance(stats, strict=strict)
        return {"verdict": "PASS", "error": ""}
    except PrismaBalanceError as exc:
        return {"verdict": "FAIL", "error": str(exc)}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def export_audit_pack(
    db: ScreeningDB,
    audit_dir: Path | str,
    *,
    framework: str = "prisma2020",
    strict: bool = False,
    include_flow_diagram: bool = False,
) -> dict[str, Path]:
    """Export all 8 human-auditable Stage 0 CSVs into ``projects/<study>/audit_exports/``."""
    fw_key = (framework or "prisma2020").strip().lower().replace("-", "_")
    if fw_key not in FRAMEWORK_LABELS:
        raise ValueError(
            f"Unsupported framework {framework!r}. Expected one of {sorted(FRAMEWORK_LABELS)}."
        )
    labels = FRAMEWORK_LABELS[fw_key]
    out_dir = Path(audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = compute_prisma_stats(db, strict=strict)
    all_records = db.get_all_records(active_only=False)
    rec_by_id = {int(r["record_id"]): r for r in all_records}

    # 00_pilot_kappa_report.csv
    with db.connect() as conn:
        pilot_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM pilot_runs ORDER BY pilot_id ASC").fetchall()
        ]
    p00 = _write_csv(
        out_dir / "00_pilot_kappa_report.csv",
        ["pilot_id", "sample_size", "kappa", "observed_agreement", "passed", "threshold", "created_at", "details"],
        pilot_rows,
    )

    # 01_dedup_removed.csv
    dropped_rows = []
    for r in all_records:
        if r.get("dedup_status") == "DUPLICATE_DROPPED" or r.get("dedup_human_override"):
            master = rec_by_id.get(int(r.get("dedup_master_id") or 0), {})
            dropped_rows.append(
                {
                    "record_id": r["record_id"],
                    "source_name": r.get("source_name") or "",
                    "source_type": r.get("source_type") or "",
                    "title": r.get("title") or "",
                    "year": r.get("year") or "",
                    "doi": r.get("doi") or "",
                    "pmid": r.get("pmid") or "",
                    "dedup_status": r.get("dedup_status") or "",
                    "dedup_cluster_id": r.get("dedup_cluster_id") or "",
                    "dedup_master_id": r.get("dedup_master_id") or "",
                    "master_title": master.get("title") or "",
                    "master_source": master.get("source_name") or "",
                    "dedup_pass": r.get("dedup_pass") or "",
                    "dedup_score": r.get("dedup_score") or "",
                    "dedup_reason": r.get("dedup_reason") or "",
                    "human_override": r.get("dedup_human_override") or "KEEP_DROP",
                    "human_verified": int(r.get("dedup_human_verified") or 0),
                }
            )
    p01 = _write_csv(
        out_dir / "01_dedup_removed.csv",
        [
            "record_id", "source_name", "source_type", "title", "year", "doi", "pmid",
            "dedup_status", "dedup_cluster_id", "dedup_master_id", "master_title",
            "master_source", "dedup_pass", "dedup_score", "dedup_reason",
            "human_override", "human_verified",
        ],
        dropped_rows,
    )

    # 01b_dedup_manual_check.csv
    gray_rows = []
    for gp in db.get_gray_pairs(unresolved_only=False):
        ra = rec_by_id.get(int(gp["record_a_id"]), {})
        rb = rec_by_id.get(int(gp["record_b_id"]), {})
        gray_rows.append(
            {
                "pair_id": gp["pair_id"],
                "record_a_id": gp["record_a_id"],
                "title_a": ra.get("title") or "",
                "authors_a": "; ".join(ra.get("authors") or []),
                "year_a": ra.get("year") or "",
                "doi_a": ra.get("doi") or "",
                "record_b_id": gp["record_b_id"],
                "title_b": rb.get("title") or "",
                "authors_b": "; ".join(rb.get("authors") or []),
                "year_b": rb.get("year") or "",
                "doi_b": rb.get("doi") or "",
                "title_similarity": gp.get("title_similarity") or "",
                "author_similarity": gp.get("author_similarity") or "",
                "flag_reason": gp.get("flag_reason") or "",
                "human_override": gp.get("human_override") or "",
                "human_verified": int(gp.get("human_verified") or 0),
            }
        )
    p01b = _write_csv(
        out_dir / "01b_dedup_manual_check.csv",
        [
            "pair_id", "record_a_id", "title_a", "authors_a", "year_a", "doi_a",
            "record_b_id", "title_b", "authors_b", "year_b", "doi_b",
            "title_similarity", "author_similarity", "flag_reason",
            "human_override", "human_verified",
        ],
        gray_rows,
    )

    # 02_ta_irrelevant_excluded.csv
    ta_excl_rows = []
    for r in all_records:
        if r.get("final_status") == "TA_EXCLUDED":
            ta_excl_rows.append(
                {
                    "record_id": r["record_id"],
                    "source_name": r.get("source_name") or "",
                    "title": r.get("title") or "",
                    "abstract": r.get("abstract") or "",
                    "year": r.get("year") or "",
                    "doi": r.get("doi") or "",
                    "r1_decision": r.get("r1_decision") or "",
                    "r1_reason": r.get("r1_reason") or "",
                    "r2_decision": r.get("r2_decision") or "",
                    "r2_reason": r.get("r2_reason") or "",
                    "ai_decision": r.get("ai_decision") or "",
                    "ai_exclusion_code": r.get("ai_exclusion_code") or "",
                    "ai_confidence": r.get("ai_confidence") or "",
                    "ai_verbatim_quote": r.get("ai_verbatim_quote") or "",
                    "human_override": r.get("ta_human_override") or "EXCLUDE",
                    "human_verified": int(r.get("ta_human_verified") or 0),
                }
            )
    p02 = _write_csv(
        out_dir / "02_ta_irrelevant_excluded.csv",
        [
            "record_id", "source_name", "title", "abstract", "year", "doi",
            "r1_decision", "r1_reason", "r2_decision", "r2_reason",
            "ai_decision", "ai_exclusion_code", "ai_confidence", "ai_verbatim_quote",
            "human_override", "human_verified",
        ],
        ta_excl_rows,
    )

    # 03_ta_included_and_maybe.csv
    ta_inc_rows = []
    for r in all_records:
        if r.get("dedup_status") != "DUPLICATE_DROPPED" and int(r.get("ft_sought") or 0) == 1:
            ta_inc_rows.append(
                {
                    "record_id": r["record_id"],
                    "source_name": r.get("source_name") or "",
                    "source_type": r.get("source_type") or "",
                    "title": r.get("title") or "",
                    "abstract": r.get("abstract") or "",
                    "year": r.get("year") or "",
                    "doi": r.get("doi") or "",
                    "nct_id": r.get("nct_id") or "",
                    "r1_decision": r.get("r1_decision") or "",
                    "r2_decision": r.get("r2_decision") or "",
                    "ta_consensus_decision": r.get("ta_consensus_decision") or "",
                    "human_override": r.get("ta_human_override") or "",
                    "human_verified": int(r.get("ta_human_verified") or 0),
                }
            )
    p03 = _write_csv(
        out_dir / "03_ta_included_and_maybe.csv",
        [
            "record_id", "source_name", "source_type", "title", "abstract", "year",
            "doi", "nct_id", "r1_decision", "r2_decision", "ta_consensus_decision",
            "human_override", "human_verified",
        ],
        ta_inc_rows,
    )

    # 04_fulltext_audit.csv
    ft_rows = []
    for r in all_records:
        if r.get("dedup_status") != "DUPLICATE_DROPPED" and int(r.get("ft_sought") or 0) == 1:
            ft_rows.append(
                {
                    "record_id": r["record_id"],
                    "source_name": r.get("source_name") or "",
                    "title": r.get("title") or "",
                    "doi": r.get("doi") or "",
                    "pdf_path": r.get("pdf_path") or "",
                    "ft_retrieval_status": r.get("ft_retrieval_status") or "",
                    "ft_not_retrieved_reason": r.get("ft_not_retrieved_reason") or "",
                    "ft_decision": r.get("ft_decision") or "",
                    "ft_exclusion_code": r.get("ft_exclusion_code") or "",
                    "ft_exclusion_rank": r.get("ft_exclusion_rank") or "",
                    "ft_exclusion_reason": r.get("ft_exclusion_reason") or "",
                    "ft_verbatim_quote": r.get("ft_verbatim_quote") or "",
                    "ft_page_number": r.get("ft_page_number") or "",
                    "human_decision": r.get("ft_human_decision") or (r.get("ft_decision") or ""),
                    "human_verified": int(r.get("ft_human_verified") or 0),
                }
            )
    p04 = _write_csv(
        out_dir / "04_fulltext_audit.csv",
        [
            "record_id", "source_name", "title", "doi", "pdf_path",
            "ft_retrieval_status", "ft_not_retrieved_reason", "ft_decision",
            "ft_exclusion_code", "ft_exclusion_rank", "ft_exclusion_reason",
            "ft_verbatim_quote", "ft_page_number", "human_decision", "human_verified",
        ],
        ft_rows,
    )

    # 05_master_screening_ledger.csv
    ledger_rows = []
    for r in all_records:
        ledger_rows.append(
            {
                "record_id": r["record_id"],
                "source_name": r.get("source_name") or "",
                "source_type": r.get("source_type") or "",
                "title": r.get("title") or "",
                "year": r.get("year") or "",
                "journal": r.get("journal") or "",
                "doi": r.get("doi") or "",
                "pmid": r.get("pmid") or "",
                "nct_id": r.get("nct_id") or "",
                "dedup_status": r.get("dedup_status") or "",
                "dedup_master_id": r.get("dedup_master_id") or "",
                "is_pilot": int(r.get("is_pilot") or 0),
                "asreview_rank": r.get("asreview_rank") or "",
                "r1_decision": r.get("r1_decision") or "",
                "r2_decision": r.get("r2_decision") or "",
                "ta_conflict": int(r.get("ta_conflict") or 0),
                "ta_consensus_decision": r.get("ta_consensus_decision") or "",
                "ft_retrieval_status": r.get("ft_retrieval_status") or "",
                "ft_decision": r.get("ft_decision") or "",
                "ft_exclusion_code": r.get("ft_exclusion_code") or "",
                "final_status": r.get("final_status") or "",
            }
        )
    p05 = _write_csv(
        out_dir / "05_master_screening_ledger.csv",
        [
            "record_id", "source_name", "source_type", "title", "year", "journal",
            "doi", "pmid", "nct_id", "dedup_status", "dedup_master_id", "is_pilot",
            "asreview_rank", "r1_decision", "r2_decision", "ta_conflict",
            "ta_consensus_decision", "ft_retrieval_status", "ft_decision",
            "ft_exclusion_code", "final_status",
        ],
        ledger_rows,
    )

    # 06_prisma2020_ready.csv (supports PRISMA 2020, PRISMA-ScR, PRIOR labels)
    prisma_rows = [
        {"framework": labels["framework_name"], "stage": "Identification", "metric": "identified_databases", "label": labels["identified_databases"], "count": stats["identified_databases"]},
        {"framework": labels["framework_name"], "stage": "Identification", "metric": "identified_registers", "label": labels["identified_registers"], "count": stats["identified_registers"]},
        {"framework": labels["framework_name"], "stage": "Identification", "metric": "identified_other", "label": labels["identified_other"], "count": stats["identified_other"]},
        {"framework": labels["framework_name"], "stage": "Identification", "metric": "identified_total", "label": "Total records identified", "count": stats["identified_total"]},
        {"framework": labels["framework_name"], "stage": "Identification", "metric": "duplicates_removed", "label": labels["duplicates_removed"], "count": stats["duplicates_removed"]},
        {"framework": labels["framework_name"], "stage": "Screening", "metric": "records_screened", "label": labels["records_screened"], "count": stats["records_screened"]},
        {"framework": labels["framework_name"], "stage": "Screening", "metric": "records_excluded_ta", "label": labels["records_excluded_ta"], "count": stats["records_excluded_ta"]},
        {"framework": labels["framework_name"], "stage": "Screening", "metric": "ta_pending", "label": "Pending / conflict records at Title & Abstract", "count": stats["ta_pending"]},
        {"framework": labels["framework_name"], "stage": "Eligibility", "metric": "reports_sought", "label": labels["reports_sought"], "count": stats["reports_sought"]},
        {"framework": labels["framework_name"], "stage": "Eligibility", "metric": "reports_not_retrieved", "label": labels["reports_not_retrieved"], "count": stats["reports_not_retrieved"]},
        {"framework": labels["framework_name"], "stage": "Eligibility", "metric": "reports_assessed", "label": labels["reports_assessed"], "count": stats["reports_assessed"]},
        {"framework": labels["framework_name"], "stage": "Eligibility", "metric": "reports_excluded_ft", "label": labels["reports_excluded_ft"], "count": stats["reports_excluded_ft"]},
        {"framework": labels["framework_name"], "stage": "Eligibility", "metric": "ft_pending", "label": "Full-text reports pending assessment", "count": stats["ft_pending"]},
    ]
    for code, cnt in stats["ft_exclusion_reasons"].items():
        prisma_rows.append(
            {
                "framework": labels["framework_name"],
                "stage": "Eligibility_Exclusion_Reason",
                "metric": f"ft_reason_{code}",
                "label": f"Excluded: {code}",
                "count": cnt,
            }
        )
    prisma_rows.extend(
        [
            {"framework": labels["framework_name"], "stage": "Included", "metric": "studies_included", "label": labels["studies_included"], "count": stats["studies_included"]},
            {"framework": labels["framework_name"], "stage": "Registers", "metric": "nct_cross_links", "label": "ClinicalTrials.gov NCT cross-links to journal articles", "count": stats["nct_cross_links"]},
        ]
    )
    p06 = _write_csv(
        out_dir / "06_prisma2020_ready.csv",
        ["framework", "stage", "metric", "label", "count"],
        prisma_rows,
    )

    result: dict[str, Path] = {
        "00_pilot_kappa_report.csv": p00,
        "01_dedup_removed.csv": p01,
        "01b_dedup_manual_check.csv": p01b,
        "02_ta_irrelevant_excluded.csv": p02,
        "03_ta_included_and_maybe.csv": p03,
        "04_fulltext_audit.csv": p04,
        "05_master_screening_ledger.csv": p05,
        "06_prisma2020_ready.csv": p06,
    }
    if include_flow_diagram:
        from meddraft_ai.screening.prisma_plot import render_prisma_flow_diagram

        rendered = render_prisma_flow_diagram(
            stats,
            out_dir / "prisma_flow_diagram.png",
            framework=fw_key,
            formats=("png", "svg"),
            strict=strict,
        )
        for path in rendered:
            result[path.name] = path
    return result
