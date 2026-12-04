"""Local Streamlit UI for Stage 0 Mini-Covidence Screening & Conflict Adjudication.

Launch via CLI:
    python -m meddraft_ai screen ui --db ./projects/<study>/screening.db
or directly:
    streamlit run meddraft_ai/screening/ui_app.py -- --db ./projects/<study>/screening.db
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from meddraft_ai.screening.active_screener import (
    ActiveLearningPrioritizer,
    evaluate_pilot_kappa,
    select_pilot_sample,
)
from meddraft_ai.screening.db import ScreeningDB, utc_now
from meddraft_ai.screening.prisma_exporter import (
    PrismaBalanceError,
    compute_prisma_stats,
    export_audit_pack,
)

KEYBOARD_SHORTCUT_HTML = """
<script>
(function() {
  const doc = window.parent.document;
  if (doc.__clinsynth_keys_bound) return;
  doc.__clinsynth_keys_bound = true;
  doc.addEventListener('keydown', function(e) {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    const key = (e.key || '').toLowerCase();
    let label = null;
    if (key === 'i') label = '[I] Include';
    else if (key === 'e') label = '[E] Exclude';
    else if (key === 'm') label = '[M] Maybe';
    if (!label) return;
    const buttons = Array.from(doc.querySelectorAll('button'));
    const target = buttons.find(b => b.innerText && b.innerText.includes(label));
    if (target) {
      e.preventDefault();
      target.click();
    }
  });
})();
</script>
"""


def get_screening_snapshot(db: ScreeningDB) -> dict[str, Any]:
    """Pure-Python snapshot for UI status cards and tests."""
    all_recs = db.get_all_records(active_only=False)
    active = [r for r in all_recs if r.get("dedup_status") != "DUPLICATE_DROPPED"]
    conflicts = [r for r in active if r.get("ta_conflict")]
    gray_open = db.get_gray_pairs(unresolved_only=True)
    unscreened_r1 = db.get_unscreened_ta_records(
        reviewer="r1", order_by_active_learning=True
    )
    streak = ActiveLearningPrioritizer.consecutive_irrelevant_count(db)
    try:
        prisma_stats = compute_prisma_stats(db, strict=False)
    except PrismaBalanceError as exc:
        prisma_stats = {"balance_error": str(exc)}
    return {
        "total_imported": len(all_recs),
        "active_records": len(active),
        "duplicates_removed": len(all_recs) - len(active),
        "unscreened_r1": len(unscreened_r1),
        "open_conflicts": len(conflicts),
        "open_gray_pairs": len(gray_open),
        "consecutive_irrelevant": streak,
        "prisma_stats": prisma_stats,
    }


def apply_ui_ta_decision(
    db: ScreeningDB,
    record_id: int,
    reviewer: str,
    decision: str,
    reason: str = "",
) -> str:
    """Persist a single T/A screening choice from the UI."""
    return db.record_ta_decision(
        record_id,
        reviewer=reviewer,
        decision=decision,
        reason=reason,
        source="streamlit_ui",
    )


def apply_ui_conflict_resolution(
    db: ScreeningDB,
    record_id: int,
    decision: str,
    reason: str = "",
) -> str:
    """Resolve a Reviewer 1 vs Reviewer 2 conflict from the UI Conflicts tab."""
    return db.resolve_ta_conflict(
        record_id,
        decision=decision,
        reason=reason,
        resolved_by="streamlit_adjudicator",
        verified=True,
    )


def apply_ui_gray_pair_resolution(
    db: ScreeningDB,
    pair_id: int,
    record_a_id: int,
    record_b_id: int,
    choice: str,
) -> None:
    """Resolve a Pass 4 dedup gray-zone pair inside the UI."""
    now = utc_now()
    norm = choice.strip().upper()
    with db.connect() as conn:
        conn.execute(
            "UPDATE dedup_gray_pairs SET human_override = ?, human_verified = 1, resolved_at = ? WHERE pair_id = ?",
            (norm, now, pair_id),
        )
    if norm in {"MERGE_KEEP_A", "MERGE_KEEP_B"}:
        keep_id = record_a_id if norm == "MERGE_KEEP_A" else record_b_id
        drop_id = record_b_id if norm == "MERGE_KEEP_A" else record_a_id
        db.update_record_fields(keep_id, dedup_status="MASTER", dedup_human_verified=1)
        db.update_record_fields(
            drop_id,
            dedup_status="DUPLICATE_DROPPED",
            dedup_master_id=keep_id,
            dedup_pass=4,
            dedup_reason=f"UI_{norm}",
            dedup_human_override=norm,
            dedup_human_verified=1,
        )


def _parse_cli_db_arg(argv: Optional[list[str]] = None) -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--db", default="projects/default/screening.db")
    args, _ = parser.parse_known_args(argv)
    return str(args.db)


def render_app(default_db_path: Optional[str] = None) -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="ClinSynth-Suite | Stage 0 Screener",
        layout="wide",
    )
    st.title("ClinSynth-Suite — Stage 0 Mini-Covidence Screener")

    with st.sidebar:
        db_input = st.text_input(
            "SQLite DB path",
            value=default_db_path or _parse_cli_db_arg(),
        )
        reviewer = st.selectbox("Active Reviewer", options=["r1", "r2"], index=0)
        audit_dir_input = st.text_input(
            "Audit Exports Directory",
            value=str(Path(db_input).parent / "audit_exports"),
        )
        framework = st.selectbox(
            "Flowchart Framework",
            options=["prisma2020", "prisma_scr", "prior"],
            index=0,
        )
        st.markdown("**Keyboard shortcuts:** `I` Include · `E` Exclude · `M` Maybe")

    db = ScreeningDB(db_input)
    snap = get_screening_snapshot(db)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Records", snap["active_records"])
    c2.metric("Unscreened (R1)", snap["unscreened_r1"])
    c3.metric("T/A Conflicts", snap["open_conflicts"])
    c4.metric("Dedup Gray Zone", snap["open_gray_pairs"])
    c5.metric("Consecutive Excludes", snap["consecutive_irrelevant"])

    tab_screen, tab_conflicts, tab_gray, tab_prisma = st.tabs(
        [
            "Title & Abstract Screening",
            f"Conflicts Resolution ({snap['open_conflicts']})",
            f"Dedup Gray Zone ({snap['open_gray_pairs']})",
            "Pilot Kappa & PRISMA Export",
        ]
    )

    with tab_screen:
        components.html(KEYBOARD_SHORTCUT_HTML, height=0)
        queue = db.get_unscreened_ta_records(
            reviewer=reviewer, order_by_active_learning=True
        )
        col_top_a, col_top_b = st.columns([3, 1])
        with col_top_b:
            if st.button("Re-rank via ASReview TF-IDF"):
                ranked = ActiveLearningPrioritizer().prioritize(db)
                st.success(f"Prioritized {len(ranked)} unscreened record(s).")
                st.rerun()
        if not queue:
            st.success("No remaining unscreened records for this reviewer.")
        else:
            rec = queue[0]
            with col_top_a:
                score = rec.get("asreview_score")
                rank = rec.get("asreview_rank")
                badge = f"ASReview Rank #{rank} (score {score:.3f})" if rank else "Unranked"
                st.caption(
                    f"Record #{rec['record_id']} | {rec.get('source_name')} ({rec.get('source_type')}) | "
                    f"Year: {rec.get('year') or 'n.d.'} | {badge}"
                )
            st.subheader(rec.get("title") or "")
            st.write(f"**Journal:** {rec.get('journal') or 'Unknown'} | **DOI:** {rec.get('doi') or 'N/A'}")
            st.text_area(
                "Abstract",
                value=rec.get("abstract") or "[No abstract available]",
                height=220,
                disabled=True,
                key=f"abs_{rec['record_id']}",
            )
            reason = st.text_input(
                "Optional exclusion / decision note",
                key=f"reason_{rec['record_id']}",
            )
            b1, b2, b3 = st.columns(3)
            if b1.button("[I] Include", type="primary", use_container_width=True):
                apply_ui_ta_decision(db, int(rec["record_id"]), reviewer, "INCLUDE", reason)
                st.rerun()
            if b2.button("[E] Exclude", use_container_width=True):
                apply_ui_ta_decision(db, int(rec["record_id"]), reviewer, "EXCLUDE", reason)
                st.rerun()
            if b3.button("[M] Maybe", use_container_width=True):
                apply_ui_ta_decision(db, int(rec["record_id"]), reviewer, "MAYBE", reason)
                st.rerun()

    with tab_conflicts:
        conflicts = [
            r for r in db.get_all_records(active_only=True) if r.get("ta_conflict")
        ]
        if not conflicts:
            st.success("Zero Title/Abstract conflicts pending adjudication.")
        else:
            for rec in conflicts:
                rid = int(rec["record_id"])
                with st.expander(f"#{rid}: {rec.get('title')}", expanded=True):
                    left, right = st.columns(2)
                    left.info(
                        f"**Reviewer 1:** {rec.get('r1_decision')}\n\n{rec.get('r1_reason') or ''}"
                    )
                    right.warning(
                        f"**Reviewer 2 ({rec.get('r2_source') or 'r2'}):** "
                        f"{rec.get('r2_decision')}\n\n{rec.get('r2_reason') or ''}"
                    )
                    if rec.get("ai_decision"):
                        st.caption(
                            f"AI Extraction Model: {rec.get('ai_decision')} "
                            f"(conf={rec.get('ai_confidence')}) | Quote: {rec.get('ai_verbatim_quote') or ''}"
                        )
                    st.write(rec.get("abstract") or "")
                    res_reason = st.text_input("Adjudication rationale", key=f"c_reason_{rid}")
                    cb1, cb2, cb3 = st.columns(3)
                    if cb1.button("Resolve INCLUDE", key=f"c_inc_{rid}"):
                        apply_ui_conflict_resolution(db, rid, "INCLUDE", res_reason)
                        st.rerun()
                    if cb2.button("Resolve EXCLUDE", key=f"c_exc_{rid}"):
                        apply_ui_conflict_resolution(db, rid, "EXCLUDE", res_reason)
                        st.rerun()
                    if cb3.button("Resolve MAYBE", key=f"c_may_{rid}"):
                        apply_ui_conflict_resolution(db, rid, "MAYBE", res_reason)
                        st.rerun()

    with tab_gray:
        gray_pairs = db.get_gray_pairs(unresolved_only=True)
        if not gray_pairs:
            st.success("All Pass 4 deduplication gray-zone pairs are resolved.")
        else:
            for gp in gray_pairs:
                ra = db.get_record(int(gp["record_a_id"])) or {}
                rb = db.get_record(int(gp["record_b_id"])) or {}
                pid = int(gp["pair_id"])
                with st.expander(
                    f"Pair #{pid} — {gp.get('flag_reason')} (title sim={gp.get('title_similarity')}%)",
                    expanded=True,
                ):
                    col_a, col_b = st.columns(2)
                    col_a.write(
                        f"**A (#{gp['record_a_id']} — {ra.get('source_name')}):** {ra.get('title')}\n\n"
                        f"Year: {ra.get('year')} | DOI: {ra.get('doi')}"
                    )
                    col_b.write(
                        f"**B (#{gp['record_b_id']} — {rb.get('source_name')}):** {rb.get('title')}\n\n"
                        f"Year: {rb.get('year')} | DOI: {rb.get('doi')}"
                    )
                    ga, gb, gc = st.columns(3)
                    if ga.button("Merge (Keep A)", key=f"g_a_{pid}"):
                        apply_ui_gray_pair_resolution(
                            db, pid, int(gp["record_a_id"]), int(gp["record_b_id"]), "MERGE_KEEP_A"
                        )
                        st.rerun()
                    if gb.button("Merge (Keep B)", key=f"g_b_{pid}"):
                        apply_ui_gray_pair_resolution(
                            db, pid, int(gp["record_a_id"]), int(gp["record_b_id"]), "MERGE_KEEP_B"
                        )
                        st.rerun()
                    if gc.button("Keep Separate", key=f"g_s_{pid}"):
                        apply_ui_gray_pair_resolution(
                            db, pid, int(gp["record_a_id"]), int(gp["record_b_id"]), "KEEP_SEPARATE"
                        )
                        st.rerun()

    with tab_prisma:
        p1, p2 = st.columns(2)
        if p1.button("Select 50-Paper CADIMA Pilot"):
            chosen = select_pilot_sample(db, n=50)
            st.info(f"Marked {len(chosen)} pilot records.")
        if p2.button("Compute Pilot Cohen's Kappa"):
            k_rep = evaluate_pilot_kappa(db)
            st.json(k_rep)

        st.subheader("PRISMA / PRIOR Balance Snapshot")
        st.json(snap["prisma_stats"])

        if st.button("Export 8-File Human-Audit CSV Pack"):
            exported = export_audit_pack(db, audit_dir_input, framework=framework)
            st.success(f"Exported {len(exported)} CSV files to {audit_dir_input}")


if __name__ == "__main__":
    render_app()
