"""Active learning prioritization, CADIMA dual-screening gates, and AI batch screening.

Deterministic Python owns all Cohen's Kappa math, pilot sampling, stopping-rule
counters, blind Reviewer 2 CSV generation, and quote-grounding verification.
``asreview`` CPU TF-IDF active learning (with ``scikit-learn`` fallback) runs at
$0 API cost. High-recall LLM batch screening routes exclusively through
``EXTRACTION_MODEL`` and enforces verbatim abstract quote grounding before any
exclusion is accepted.
"""

from __future__ import annotations

import csv
import inspect
import random
import re
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from meddraft_ai.core.async_runner import (
    resolve_max_concurrency,
    run_bounded_async,
    run_coro_sync,
)
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.screening.db import (
    DEFAULT_EXCLUSION_HIERARCHY,
    ScreeningDB,
    normalize_ta_decision,
    utc_now,
)


# ---------------------------------------------------------------------------
# Deterministic Cohen's Kappa & CADIMA Pilot Gate
# ---------------------------------------------------------------------------

def _kappa_interpretation(kappa: float) -> str:
    if kappa < 0.0:
        return "Poor"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def compute_cohens_kappa(
    pairs: Sequence[tuple[str, str]],
    threshold: float = 0.75,
) -> dict[str, Any]:
    """Compute exact unweighted Cohen's Kappa deterministically in Python."""
    normalized_pairs: list[tuple[str, str]] = []
    for a, b in pairs:
        na = normalize_ta_decision(a)
        nb = normalize_ta_decision(b)
        if na and nb:
            normalized_pairs.append((na, nb))

    n = len(normalized_pairs)
    if n == 0:
        return {
            "n": 0,
            "observed_agreement": 0.0,
            "expected_agreement": 0.0,
            "kappa": 0.0,
            "interpretation": "Insufficient Data",
            "threshold": threshold,
            "passed": False,
            "confusion_matrix": {},
        }

    labels = sorted({lbl for pair in normalized_pairs for lbl in pair})
    matrix: dict[str, dict[str, int]] = {
        r_lbl: {c_lbl: 0 for c_lbl in labels} for r_lbl in labels
    }
    agree = 0
    for r1_lbl, r2_lbl in normalized_pairs:
        matrix[r1_lbl][r2_lbl] += 1
        if r1_lbl == r2_lbl:
            agree += 1

    p_o = agree / n
    p_e = 0.0
    for lbl in labels:
        r1_marg = sum(matrix[lbl][c] for c in labels) / n
        r2_marg = sum(matrix[r][lbl] for r in labels) / n
        p_e += r1_marg * r2_marg

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    kappa_rounded = round(float(kappa), 4)
    return {
        "n": n,
        "observed_agreement": round(float(p_o), 4),
        "expected_agreement": round(float(p_e), 4),
        "kappa": kappa_rounded,
        "interpretation": _kappa_interpretation(kappa_rounded),
        "threshold": float(threshold),
        "passed": kappa_rounded >= threshold,
        "confusion_matrix": matrix,
    }


def select_pilot_sample(
    db: ScreeningDB,
    n: int = 50,
    seed: int = 42,
) -> list[int]:
    """Deterministically mark a 50-100 record CADIMA pilot sample in ``screening.db``."""
    active = db.get_all_records(active_only=True)
    if not active:
        return []
    already_pilot = [int(r["record_id"]) for r in active if r.get("is_pilot")]
    if len(already_pilot) >= n:
        return already_pilot[:n]

    pool = [int(r["record_id"]) for r in active if not r.get("is_pilot")]
    needed = max(0, min(n - len(already_pilot), len(pool)))
    rng = random.Random(seed)
    chosen = sorted(rng.sample(pool, needed)) if needed > 0 else []

    if chosen:
        now = utc_now()
        with db.connect() as conn:
            conn.executemany(
                "UPDATE records SET is_pilot = 1, updated_at = ? WHERE record_id = ?",
                [(now, rid) for rid in chosen],
            )
    return sorted(already_pilot + chosen)


def evaluate_pilot_kappa(
    db: ScreeningDB,
    threshold: float = 0.75,
    log_run: bool = True,
) -> dict[str, Any]:
    """Evaluate Reviewer 1 vs Reviewer 2 Cohen's Kappa on CADIMA pilot records."""
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT record_id, r1_decision, r2_decision
            FROM records
            WHERE dedup_status != 'DUPLICATE_DROPPED'
              AND is_pilot = 1
              AND r1_decision IS NOT NULL AND r1_decision != ''
              AND r2_decision IS NOT NULL AND r2_decision != ''
            ORDER BY record_id ASC
            """
        ).fetchall()

    pairs = [(row["r1_decision"], row["r2_decision"]) for row in rows]
    report = compute_cohens_kappa(pairs, threshold=threshold)
    report["pilot_record_ids"] = [int(row["record_id"]) for row in rows]

    if log_run and report["n"] > 0:
        db.log_pilot_run(
            sample_size=report["n"],
            kappa=report["kappa"],
            observed_agreement=report["observed_agreement"],
            passed=report["passed"],
            threshold=threshold,
            details=report["confusion_matrix"],
        )
    return report


# ---------------------------------------------------------------------------
# Blind Reviewer 2 Export / Import & Conflicts Export
# ---------------------------------------------------------------------------

BLIND_R2_COLUMNS: tuple[str, ...] = (
    "record_id",
    "source_name",
    "source_type",
    "title",
    "abstract",
    "authors",
    "year",
    "journal",
    "doi",
    "pmid",
    "nct_id",
    "is_pilot",
    "r2_decision",
    "r2_reason",
)


def export_reviewer2_blind_csv(
    db: ScreeningDB,
    output_path: Path | str,
    pilot_only: bool = False,
) -> Path:
    """Export a strictly blind CSV for Reviewer 2 (zero ``r1_*``, ``ai_*``, or ``asreview_*`` columns)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = db.get_all_records(active_only=True)
    if pilot_only:
        records = [r for r in records if r.get("is_pilot")]

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(BLIND_R2_COLUMNS))
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "record_id": rec["record_id"],
                    "source_name": rec.get("source_name") or "",
                    "source_type": rec.get("source_type") or "",
                    "title": rec.get("title") or "",
                    "abstract": rec.get("abstract") or "",
                    "authors": "; ".join(rec.get("authors") or []),
                    "year": rec.get("year") or "",
                    "journal": rec.get("journal") or "",
                    "doi": rec.get("doi") or "",
                    "pmid": rec.get("pmid") or "",
                    "nct_id": rec.get("nct_id") or "",
                    "is_pilot": int(rec.get("is_pilot") or 0),
                    "r2_decision": rec.get("r2_decision") or "",
                    "r2_reason": rec.get("r2_reason") or "",
                }
            )
    return out


def import_reviewer2_blind_csv(
    db: ScreeningDB,
    csv_path: Path | str,
    source_label: str = "human_r2_csv",
) -> dict[str, int]:
    """Ingest blind Reviewer 2 decisions from CSV into ``screening.db``."""
    p = Path(csv_path)
    content = p.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(content.splitlines())
    processed = 0
    updated = 0
    conflicts = 0

    for row in reader:
        processed += 1
        raw_id = (row.get("record_id") or "").strip()
        raw_dec = (row.get("r2_decision") or "").strip()
        if not raw_id or not raw_dec:
            continue
        rid = int(raw_id)
        reason = (row.get("r2_reason") or "").strip()
        status = db.record_ta_decision(
            rid,
            reviewer="r2",
            decision=raw_dec,
            reason=reason,
            source=source_label,
        )
        updated += 1
        if status == "TA_CONFLICT":
            conflicts += 1

    db.log_audit_sync(p.name, processed, updated, notes=f"conflicts={conflicts}")
    return {"processed": processed, "updated": updated, "conflicts_detected": conflicts}


def export_conflicts_csv(db: ScreeningDB, output_path: Path | str) -> Path:
    """Export only T/A conflicts (``ta_conflict = 1``) for human adjudication."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = [r for r in db.get_all_records(active_only=True) if r.get("ta_conflict")]

    fieldnames = [
        "record_id",
        "source_name",
        "title",
        "abstract",
        "year",
        "doi",
        "r1_decision",
        "r1_reason",
        "r2_decision",
        "r2_reason",
        "r2_source",
        "ai_decision",
        "ai_confidence",
        "ai_verbatim_quote",
        "human_override",
        "resolution_reason",
        "human_verified",
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "record_id": rec["record_id"],
                    "source_name": rec.get("source_name") or "",
                    "title": rec.get("title") or "",
                    "abstract": rec.get("abstract") or "",
                    "year": rec.get("year") or "",
                    "doi": rec.get("doi") or "",
                    "r1_decision": rec.get("r1_decision") or "",
                    "r1_reason": rec.get("r1_reason") or "",
                    "r2_decision": rec.get("r2_decision") or "",
                    "r2_reason": rec.get("r2_reason") or "",
                    "r2_source": rec.get("r2_source") or "",
                    "ai_decision": rec.get("ai_decision") or "",
                    "ai_confidence": rec.get("ai_confidence") or "",
                    "ai_verbatim_quote": rec.get("ai_verbatim_quote") or "",
                    "human_override": rec.get("ta_consensus_decision") or "",
                    "resolution_reason": rec.get("ta_consensus_reason") or "",
                    "human_verified": int(rec.get("ta_human_verified") or 0),
                }
            )
    return out


# ---------------------------------------------------------------------------
# ASReview CPU TF-IDF Active Learning Prioritizer ($0 cost)
# ---------------------------------------------------------------------------

class ActiveLearningPrioritizer:
    """Prioritize unscreened abstracts using ``asreview`` CPU TF-IDF ($0 cost)."""

    def __init__(self, model_config: str = "elas_u3") -> None:
        self.model_config = model_config

    @staticmethod
    def _effective_label(rec: dict[str, Any]) -> Optional[int]:
        dec = (
            normalize_ta_decision(rec.get("ta_human_override"))
            or normalize_ta_decision(rec.get("ta_consensus_decision"))
            or normalize_ta_decision(rec.get("r1_decision"))
        )
        if dec == "INCLUDE":
            return 1
        if dec == "EXCLUDE":
            return 0
        return None

    def _score_with_asreview(
        self,
        all_records: list[dict[str, Any]],
        labeled_indices: list[int],
        y_train: list[int],
        unlabeled_indices: list[int],
    ) -> list[tuple[int, float]]:
        import numpy as np
        import pandas as pd
        from asreview import ActiveLearningCycle
        from asreview.models import get_ai_config

        df = pd.DataFrame(
            {
                "title": [str(r.get("title") or "") for r in all_records],
                "abstract": [str(r.get("abstract") or "") for r in all_records],
            }
        )
        cfg = get_ai_config(self.model_config)["value"]
        cycle = ActiveLearningCycle.from_meta(cfg)
        X = cycle.transform(df)
        cycle.fit(X[labeled_indices], np.array(y_train, dtype=int))
        X_unlab = X[unlabeled_indices]
        try:
            probs = cycle.classifier.predict_proba(X_unlab)[:, 1]
        except AttributeError:
            raw_scores = cycle.classifier.decision_function(X_unlab)
            probs = 1.0 / (1.0 + np.exp(-raw_scores))
        return [
            (int(all_records[idx]["record_id"]), float(prob))
            for idx, prob in zip(unlabeled_indices, probs)
        ]

    @staticmethod
    def _score_with_sklearn_fallback(
        all_records: list[dict[str, Any]],
        pos_indices: list[int],
        neg_indices: list[int],
        unlabeled_indices: list[int],
    ) -> list[tuple[int, float]]:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        texts = [
            f"{r.get('title') or ''} {r.get('abstract') or ''}".strip()
            for r in all_records
        ]
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        X = vec.fit_transform(texts)
        pos_vec = X[pos_indices].mean(axis=0)
        pos_sim = cosine_similarity(X[unlabeled_indices], pos_vec.A).ravel()
        if neg_indices:
            neg_vec = X[neg_indices].mean(axis=0)
            neg_sim = cosine_similarity(X[unlabeled_indices], neg_vec.A).ravel()
            scores = 0.5 + 0.5 * (pos_sim - neg_sim)
        else:
            scores = pos_sim
        return [
            (int(all_records[idx]["record_id"]), float(max(0.0, min(1.0, sc))))
            for idx, sc in zip(unlabeled_indices, scores)
        ]

    def prioritize(self, db: ScreeningDB) -> list[dict[str, Any]]:
        """Score unscreened active records and update ``asreview_rank`` / ``asreview_score``."""
        active = db.get_all_records(active_only=True)
        labeled_indices: list[int] = []
        y_train: list[int] = []
        pos_indices: list[int] = []
        neg_indices: list[int] = []
        unlabeled_indices: list[int] = []

        for idx, rec in enumerate(active):
            lbl = self._effective_label(rec)
            if lbl is None:
                unlabeled_indices.append(idx)
            else:
                labeled_indices.append(idx)
                y_train.append(lbl)
                if lbl == 1:
                    pos_indices.append(idx)
                else:
                    neg_indices.append(idx)

        if not unlabeled_indices:
            return []

        scored: list[tuple[int, float]]
        engine_used = "neutral"
        if pos_indices and neg_indices:
            try:
                scored = self._score_with_asreview(
                    active, labeled_indices, y_train, unlabeled_indices
                )
                engine_used = "asreview"
            except Exception:
                scored = self._score_with_sklearn_fallback(
                    active, pos_indices, neg_indices, unlabeled_indices
                )
                engine_used = "sklearn"
        elif pos_indices:
            scored = self._score_with_sklearn_fallback(
                active, pos_indices, neg_indices, unlabeled_indices
            )
            engine_used = "sklearn_positive_seed"
        else:
            scored = [
                (int(active[idx]["record_id"]), 0.5)
                for idx in unlabeled_indices
            ]

        scored.sort(key=lambda item: (-item[1], item[0]))
        now = utc_now()
        ranked_summary: list[dict[str, Any]] = []
        with db.connect() as conn:
            for rank, (rid, score) in enumerate(scored, start=1):
                conn.execute(
                    "UPDATE records SET asreview_rank = ?, asreview_score = ?, updated_at = ? WHERE record_id = ?",
                    (rank, round(score, 6), now, rid),
                )
                ranked_summary.append(
                    {
                        "record_id": rid,
                        "asreview_rank": rank,
                        "asreview_score": round(score, 6),
                        "engine": engine_used,
                    }
                )
        return ranked_summary

    @staticmethod
    def consecutive_irrelevant_count(db: ScreeningDB) -> int:
        """Return trailing streak of ``EXCLUDE`` decisions in active-learning order."""
        with db.connect() as conn:
            rows = conn.execute(
                """
                SELECT r1_decision, ta_consensus_decision, ta_human_override
                FROM records
                WHERE dedup_status != 'DUPLICATE_DROPPED'
                  AND r1_decision IS NOT NULL AND r1_decision != ''
                ORDER BY
                  CASE WHEN asreview_rank IS NULL THEN 1 ELSE 0 END,
                  asreview_rank DESC,
                  COALESCE(r1_timestamp, updated_at) DESC,
                  record_id DESC
                """
            ).fetchall()

        streak = 0
        for row in rows:
            eff = (
                normalize_ta_decision(row["ta_human_override"])
                or normalize_ta_decision(row["ta_consensus_decision"])
                or normalize_ta_decision(row["r1_decision"])
            )
            if eff == "EXCLUDE":
                streak += 1
            else:
                break
        return streak


# ---------------------------------------------------------------------------
# High-Recall EXTRACTION_MODEL Batch Screener
# ---------------------------------------------------------------------------

class AIScreeningResponse(BaseModel):
    """Strict JSON contract returned by ``EXTRACTION_MODEL`` during batch screening."""

    decision: Literal["INCLUDE", "EXCLUDE", "MAYBE"]
    exclusion_code: str = Field(default="")
    ai_confidence: float = Field(ge=0.0, le=1.0)
    verbatim_abstract_quote: str = Field(default="")


def _verify_quote_in_source(quote: str, title: str, abstract: str) -> bool:
    clean_q = re.sub(r"\s+", " ", (quote or "").strip()).lower()
    if len(clean_q) < 12:
        return False
    source = re.sub(r"\s+", " ", f"{title or ''} {abstract or ''}").strip().lower()
    if not source:
        return False
    if clean_q in source:
        return True
    return fuzz.partial_ratio(clean_q, source) >= 90.0


class AIBatchScreener:
    """High-recall batch Title/Abstract screener routed to ``EXTRACTION_MODEL``."""

    def __init__(
        self,
        pico_criteria: str,
        llm_client: Optional[LLMClient] = None,
        exclusion_codes: Sequence[str] = DEFAULT_EXCLUSION_HIERARCHY,
    ) -> None:
        self.pico_criteria = pico_criteria
        self.llm = llm_client or LLMClient(default_stage="screening")
        self.exclusion_codes = list(exclusion_codes)

    def _system_prompt(self) -> str:
        codes = ", ".join(self.exclusion_codes)
        return (
            "You are a high-recall systematic review screener.\n"
            "Evaluate the study Title and Abstract strictly against the PICO eligibility criteria.\n"
            "RULES:\n"
            "1. High-recall bias: if ANY inclusion uncertainty exists or abstract details are missing, return 'INCLUDE' or 'MAYBE'.\n"
            "2. Return 'EXCLUDE' ONLY when the title/abstract explicitly violates eligibility criteria.\n"
            f"3. For 'EXCLUDE', pick one primary exclusion_code from: [{codes}] and supply an EXACT verbatim quote copied from the Title/Abstract.\n"
            "4. Output ONLY valid JSON matching the schema: {decision, exclusion_code, ai_confidence, verbatim_abstract_quote}."
        )

    def _user_prompt(self, rec: dict[str, Any]) -> str:
        return (
            f"=== PICO ELIGIBILITY CRITERIA ===\n{self.pico_criteria}\n\n"
            f"=== RECORD #{rec.get('record_id')} ===\n"
            f"Title: {rec.get('title') or ''}\n"
            f"Year: {rec.get('year') or 'Unknown'}\n"
            f"Journal: {rec.get('journal') or 'Unknown'}\n"
            f"Abstract: {rec.get('abstract') or '[No abstract provided]'}\n"
        )

    @staticmethod
    def _apply_grounding_guard(
        resp: AIScreeningResponse, rec: dict[str, Any]
    ) -> AIScreeningResponse:
        # Grounding guard: reject unverified EXCLUDE by downgrading to MAYBE
        if resp.decision == "EXCLUDE" and not _verify_quote_in_source(
            resp.verbatim_abstract_quote,
            str(rec.get("title") or ""),
            str(rec.get("abstract") or ""),
        ):
            return AIScreeningResponse(
                decision="MAYBE",
                exclusion_code="",
                ai_confidence=min(resp.ai_confidence, 0.5),
                verbatim_abstract_quote=resp.verbatim_abstract_quote,
            )
        return resp

    def screen_record(self, rec: dict[str, Any]) -> AIScreeningResponse:
        resp = self.llm.query_structured(
            self._system_prompt(),
            self._user_prompt(rec),
            AIScreeningResponse,
            temperature=0.0,
            stage="screening",
        )
        return self._apply_grounding_guard(resp, rec)

    async def ascreen_record(self, rec: dict[str, Any]) -> AIScreeningResponse:
        """Async variant of ``screen_record`` supporting real or stubbed ``LLMClient``."""
        aquery_fn = getattr(self.llm, "aquery_structured", None)
        if inspect.iscoroutinefunction(aquery_fn):
            resp = await aquery_fn(
                self._system_prompt(),
                self._user_prompt(rec),
                AIScreeningResponse,
                temperature=0.0,
                stage="screening",
            )
        else:
            import asyncio

            resp = await asyncio.to_thread(
                self.llm.query_structured,
                self._system_prompt(),
                self._user_prompt(rec),
                AIScreeningResponse,
                temperature=0.0,
                stage="screening",
            )
        return self._apply_grounding_guard(resp, rec)

    async def ascreen_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[tuple[dict[str, Any], AIScreeningResponse]]:
        """Screen a batch of records concurrently under a bounded semaphore."""
        limit = resolve_max_concurrency(max_concurrency)

        async def _worker(rec: dict[str, Any]) -> tuple[dict[str, Any], AIScreeningResponse]:
            res = await self.ascreen_record(rec)
            return rec, res

        return await run_bounded_async(list(records), _worker, max_concurrency=limit)

    def screen_db(
        self,
        db: ScreeningDB,
        *,
        mode: Literal["ai_reviewer_2", "tail_screen"] = "ai_reviewer_2",
        limit: Optional[int] = None,
        max_concurrency: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Run high-recall AI screening on pending active records in ``screening.db``."""
        reviewer_col = "r2" if mode == "ai_reviewer_2" else "r1"
        pending = db.get_unscreened_ta_records(
            reviewer=reviewer_col, order_by_active_learning=True
        )
        if limit is not None:
            pending = pending[:limit]
        if not pending:
            return []

        screened_pairs = run_coro_sync(
            self.ascreen_records(pending, max_concurrency=max_concurrency)
        )

        outputs: list[dict[str, Any]] = []
        for rec, res in screened_pairs:
            rid = int(rec["record_id"])
            db.update_record_fields(
                rid,
                ai_decision=res.decision,
                ai_exclusion_code=res.exclusion_code or None,
                ai_confidence=round(float(res.ai_confidence), 4),
                ai_verbatim_quote=res.verbatim_abstract_quote or None,
            )
            reason = (
                f"[{res.exclusion_code}] {res.verbatim_abstract_quote}".strip()
                if res.exclusion_code
                else res.verbatim_abstract_quote
            )
            if mode == "ai_reviewer_2":
                final_st = db.record_ta_decision(
                    rid,
                    reviewer="r2",
                    decision=res.decision,
                    reason=reason,
                    source="ai_extraction_model",
                )
            else:
                final_st = db.record_ta_decision(
                    rid,
                    reviewer="r1",
                    decision=res.decision,
                    reason=reason,
                    source="ai_extraction_model",
                )
            outputs.append(
                {
                    "record_id": rid,
                    "decision": res.decision,
                    "exclusion_code": res.exclusion_code,
                    "ai_confidence": res.ai_confidence,
                    "verbatim_abstract_quote": res.verbatim_abstract_quote,
                    "final_status": final_st,
                }
            )
        return outputs
