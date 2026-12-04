"""Shared deterministic grounding, prompt loading, normalization, and audit CSV helpers for Stage 2 appraisal."""

from __future__ import annotations

import asyncio
import csv
import inspect
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path
from meddraft_ai.extraction.grounding_verifier import GroundingVerifier
from meddraft_ai.extraction.parse_cache import CachedPDFParse, render_imrad_chunk


CochraneAnswer = Literal["Y", "PY", "PN", "N", "NI"]
RoB2Answer = Literal["Y", "PY", "PN", "N", "NI", "NA"]
RobinsIV2Answer = Literal["Y", "PY", "PN", "N", "NI", "NA", "WN", "SN", "WY", "SY"]
BinaryCheckAnswer = Literal["YES", "NO", "UNCLEAR", "NA"]
AmstarAnswer = Literal["YES", "PARTIAL_YES", "NO", "NA"]

CONFLICT_HIGHLIGHT_HEX = "FF9696"


class SignalingAnswer(BaseModel):
    """Single quote-anchored signaling question answer returned by ``EXTRACTION_MODEL``."""

    question_id: str
    domain: str = ""
    answer: str
    verbatim_quote: str = ""
    page: Optional[int] = None
    rationale: str = ""
    quote_verified: bool = True


class SignalingBatchResponse(BaseModel):
    """Structured LLM batch response containing only individual signaling answers."""

    answers: list[SignalingAnswer] = Field(default_factory=list)


APPRAISAL_REVIEW_COLUMNS: tuple[str, ...] = (
    "study_id",
    "outcome",
    "tool",
    "domain_or_item",
    "ai_rating",
    "overall_rating",
    "signaling_summary",
    "verbatim_quote",
    "page",
    "human_verified",
    "human_override",
    "reviewer_notes",
)

ROB_EXTENDED_REVIEW_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "study_id",
    "outcome",
    "tool",
    "effect_or_variant",
    "weight",
    "domain_or_item",
    "ai_rating",
    "algorithm_rating",
    "assessor_override",
    "overall_rating",
    "predicted_direction",
    "signaling_summary",
    "verbatim_quote",
    "page",
    "human_verified",
    "human_override",
    "override_justification",
    "reviewer_notes",
)

APPRAISAL_CONFLICT_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "study_id",
    "outcome",
    "tool",
    "field_type",
    "field_name",
    "reviewer_1_value",
    "reviewer_2_value",
    "consensus_value",
    "resolved_by",
    "resolution_notes",
)


def normalize_cochrane_answer(raw: Any, *, allow_na: bool = False) -> str:
    """Normalize signaling responses to ``Y``, ``PY``, ``PN``, ``N``, ``NI`` (or ``NA``)."""
    tok = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())
    if allow_na and tok in {"na", "notapplicable"}:
        return "NA"
    if tok in {"y", "yes"}:
        return "Y"
    if tok in {"py", "probablyyes", "probyes"}:
        return "PY"
    if tok in {"pn", "probablyno", "probno"}:
        return "PN"
    if tok in {"n", "no"}:
        return "N"
    return "NI"


_ROBINS_V2_WNSN_ALWAYS = frozenset({"1.2", "3.1", "4.6", "4.9", "4.10"})
_ROBINS_V2_SYWY_QUESTIONS = frozenset({"2.3", "2.4", "5.3"})


def normalize_robins_v2_answer(
    raw: Any,
    *,
    question_id: str = "",
    variant: str = "A",
) -> RobinsIV2Answer:
    """Normalize ROBINS-I V2 signaling answers including graded ``WN/SN`` and ``WY/SY`` options."""
    qid = str(question_id or "").strip().lstrip("qQ").replace("_", ".")
    var = str(variant or "A").strip().upper()
    tok = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())

    if tok in {"na", "notapplicable"}:
        return "NA"
    if tok in {"ni", "noinfo", "noinformation", "unclear", ""}:
        return "NI"

    # Explicit graded options
    if tok in {"wn", "weakno"}:
        base: RobinsIV2Answer = "WN"
    elif tok in {"sn", "strongno"}:
        base = "SN"
    elif tok in {"wy", "weakyes"}:
        base = "WY"
    elif tok in {"sy", "strongyes"}:
        base = "SY"
    elif tok in {"y", "yes"}:
        base = "Y"
    elif tok in {"py", "probablyyes", "probyes"}:
        base = "PY"
    elif tok in {"pn", "probablyno", "probno"}:
        base = "PN"
    elif tok in {"n", "no"}:
        base = "N"
    else:
        return "NI"

    # Question 3.1: canonical response options are Y / PY / WN / SN / NI
    # (the Nov 2025 cribsheet flowchart labels the lower red branch 'SY', normalize SY -> SN).
    if qid == "3.1":
        if base in {"SY", "SN", "N"}:
            return "SN"
        if base == "PN":
            return "WN"
        return base

    is_wn_sn = (
        qid in _ROBINS_V2_WNSN_ALWAYS
        or (qid == "1.1" and var == "A")
        or (qid == "1.3" and var == "B")
    )
    if is_wn_sn:
        if base == "N":
            return "SN"
        if base == "PN":
            return "WN"
        return base

    if qid in _ROBINS_V2_SYWY_QUESTIONS:
        if base == "Y":
            return "SY"
        if base == "PY":
            return "WY"
        return base

    return base


def normalize_binary_answer(raw: Any) -> BinaryCheckAnswer:
    """Normalize JBI / NOS / ROBINS / ROBIS signaling responses."""
    tok = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())
    if tok in {"y", "yes", "met", "present", "star"}:
        return "YES"
    if tok in {"n", "no", "unmet", "absent"}:
        return "NO"
    if tok in {"na", "notapplicable"}:
        return "NA"
    return "UNCLEAR"


def normalize_amstar_answer(raw: Any) -> AmstarAnswer:
    """Normalize AMSTAR 2 item responses to ``YES``, ``PARTIAL_YES``, ``NO``, or ``NA``."""
    tok = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())
    if tok in {"y", "yes"}:
        return "YES"
    if tok in {"py", "partialyes", "partial", "partiallyyes"}:
        return "PARTIAL_YES"
    if tok in {"na", "notapplicable", "nometaanalysis"}:
        return "NA"
    return "NO"


def verify_quote_in_parsed_pdf(
    quote: str,
    page: Optional[int],
    parsed: Optional[CachedPDFParse],
) -> bool:
    """Deterministic quote-grounding verifier against cached page text."""
    if parsed is None:
        return bool(quote and len(quote.strip()) >= 8)
    clean_q = GroundingVerifier.normalize_text(quote or "")
    if len(clean_q) < 6:
        return False

    candidates: list[str] = []
    if page is not None and page in parsed.page_texts:
        candidates.append(parsed.page_texts[page])
    candidates.append(parsed.full_text())

    for cand in candidates:
        norm_cand = GroundingVerifier.normalize_text(cand)
        if not norm_cand:
            continue
        if clean_q in norm_cand or fuzz.partial_ratio(clean_q, norm_cand) >= 85.0:
            return True
    return False


def verify_signaling_answers(
    answers: list[SignalingAnswer],
    parsed: Optional[CachedPDFParse],
) -> list[SignalingAnswer]:
    """Attach deterministic ``quote_verified`` flags to each LLM signaling answer."""
    verified: list[SignalingAnswer] = []
    for ans in answers:
        ok = verify_quote_in_parsed_pdf(ans.verbatim_quote, ans.page, parsed)
        verified.append(
            ans.model_copy(update={"quote_verified": ok})
        )
    return verified


def build_appraisal_context(
    parsed: CachedPDFParse,
    *,
    extra_sections: Optional[list[tuple[str, str]]] = None,
    priority_chunks: tuple[str, ...] = (
        "abstract_intro",
        "methods",
        "results",
        "tables",
        "discussion",
    ),
) -> str:
    """Construct clean text context from cached IMRaD chunks and page-indexed text."""
    blocks: list[str] = []
    if extra_sections:
        for heading, content in extra_sections:
            if content and content.strip():
                blocks.append(f"=== {heading} ===\n{content.strip()}")

    chunks = parsed.imrad_chunks or {}
    for key in priority_chunks:
        text = render_imrad_chunk(chunks.get(key))
        if text:
            blocks.append(f"### IMRaD CHUNK: {key.upper()}\n{text}")

    if parsed.page_texts:
        page_text = "\n\n".join(
            f"[Page {pnum}]\n{txt}" for pnum, txt in sorted(parsed.page_texts.items())
        )
        blocks.append(f"### PAGE-INDEXED SOURCE TEXT\n{page_text}")
    elif parsed.markdown:
        blocks.append(parsed.markdown)
    return "\n\n".join(blocks)


def load_appraisal_prompt(skill_name: str, fallback: str) -> str:
    """Load tool-specific system prompt from ``meddraft_ai/prompts/<skill_name>/SKILL.md``."""
    p = resolve_prompt_path(skill_name, "SKILL.md")
    if p and p.is_file():
        return p.read_text(encoding="utf-8-sig")
    return fallback


async def aquery_structured_compat(
    llm: LLMClient,
    system_prompt: str,
    user_prompt: str,
    response_model: type[Any],
    *,
    stage: str = "appraisal",
) -> Any:
    """Call coroutine ``llm.aquery_structured`` when available, else run sync ``query_structured`` in thread."""
    aquery_fn = getattr(llm, "aquery_structured", None)
    if inspect.iscoroutinefunction(aquery_fn):
        return await aquery_fn(
            system_prompt,
            user_prompt,
            response_model,
            temperature=0.0,
            stage=stage,
        )
    return await asyncio.to_thread(
        llm.query_structured,
        system_prompt,
        user_prompt,
        response_model,
        temperature=0.0,
        stage=stage,
    )


def export_appraisal_review_csv(
    rows: list[dict[str, Any]],
    csv_path: Path | str,
    *,
    fieldnames: Optional[Sequence[str]] = None,
) -> Path:
    """Write Stage 2 appraisal review CSV with ``human_verified`` and ``human_override``."""
    cols = list(fieldnames) if fieldnames is not None else list(APPRAISAL_REVIEW_COLUMNS)
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            clean_row = {col: row.get(col, "") for col in cols}
            if "human_verified" in clean_row and not clean_row["human_verified"]:
                clean_row["human_verified"] = "false"
            writer.writerow(clean_row)
    return out


def save_appraisal_meta(
    payload: dict[str, Any],
    meta_path: Path | str,
) -> Path:
    """Persist structured Stage 2 appraisal JSON under ``projects/<study>/meta/``."""
    out = Path(meta_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


class AppraisalConflictItem(BaseModel):
    """Single domain, overall, or signalling-item disagreement between two reviewers."""

    unique_id: str
    study_id: str
    outcome: str
    tool: str
    field_type: Literal["domain", "overall", "signaling"]
    field_name: str
    reviewer_1_value: str
    reviewer_2_value: str
    consensus_value: str = ""
    resolved_by: str = ""
    resolution_notes: str = ""


class AppraisalComparisonReport(BaseModel):
    """Summary of dual-reviewer comparison matching Cochrane RoB 2 Double_Check semantics."""

    tool: str
    matched_records: int = 0
    conflict_count: int = 0
    only_in_r1: list[str] = Field(default_factory=list)
    only_in_r2: list[str] = Field(default_factory=list)
    conflicts: list[AppraisalConflictItem] = Field(default_factory=list)
    csv_path: Optional[str] = None


def _as_dict_record(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Unsupported appraisal record type: {type(obj).__name__}")


def _extract_comparable_record(raw: dict[str, Any]) -> dict[str, Any]:
    study_id = str(raw.get("study_id") or "").strip()
    outcome = str(raw.get("outcome") or "Primary Outcome").strip()
    uid = str(raw.get("unique_id") or "").strip() or f"{study_id}::{outcome}"

    overall = str(
        raw.get("assessor_overall")
        or raw.get("overall_judgement")
        or raw.get("overall_rating")
        or ""
    ).strip()

    domain_ratings: dict[str, str] = {}
    answers: dict[str, str] = {}

    if isinstance(raw.get("answers"), dict):
        for k, v in raw["answers"].items():
            answers[str(k).strip()] = str(v or "").strip().upper()

    for dom_key, dom_val in (raw.get("domains") or {}).items():
        if not isinstance(dom_val, dict):
            continue
        eff = (
            dom_val.get("assessor_judgement")
            or dom_val.get("rating")
            or dom_val.get("algorithm_judgement")
            or ""
        )
        domain_ratings[str(dom_key)] = str(eff).strip()
        for sa in dom_val.get("signaling_answers") or []:
            if isinstance(sa, dict) and sa.get("question_id"):
                answers[str(sa["question_id"]).strip()] = str(sa.get("answer") or "").strip().upper()

    return {
        "unique_id": uid,
        "norm_id": uid.lower(),
        "study_id": study_id,
        "outcome": outcome,
        "overall_rating": overall,
        "domain_ratings": domain_ratings,
        "answers": answers,
    }


def compare_appraisal_reviewers(
    reviewer_1: Sequence[Any],
    reviewer_2: Sequence[Any],
    *,
    tool: str = "rob2",
    out_csv: Optional[Path | str] = None,
) -> AppraisalComparisonReport:
    """Compare two independent reviewer assessments by case-insensitive ``unique_id``.

    Detects every domain judgement, overall rating, and signalling-question disagreement
    (paralleling ``ROB2_IRPG_beta_v9.xlsm`` ``Module14.Double_Check``). Optionally writes
    ``audit_exports/<tool>_conflicts.csv`` for consensus resolution.
    """
    r1_map: dict[str, dict[str, Any]] = {}
    for obj in reviewer_1:
        parsed = _extract_comparable_record(_as_dict_record(obj))
        r1_map[parsed["norm_id"]] = parsed

    r2_map: dict[str, dict[str, Any]] = {}
    for obj in reviewer_2:
        parsed = _extract_comparable_record(_as_dict_record(obj))
        r2_map[parsed["norm_id"]] = parsed

    only_r1 = [r1_map[k]["unique_id"] for k in r1_map if k not in r2_map]
    only_r2 = [r2_map[k]["unique_id"] for k in r2_map if k not in r1_map]

    conflicts: list[AppraisalConflictItem] = []
    matched = 0

    for norm_id, rec1 in r1_map.items():
        rec2 = r2_map.get(norm_id)
        if rec2 is None:
            continue
        matched += 1
        uid = rec1["unique_id"]
        sid = rec1["study_id"] or rec2["study_id"]
        outcome = rec1["outcome"] or rec2["outcome"]

        all_doms = list(dict.fromkeys([*rec1["domain_ratings"].keys(), *rec2["domain_ratings"].keys()]))
        for dom in all_doms:
            v1 = rec1["domain_ratings"].get(dom, "")
            v2 = rec2["domain_ratings"].get(dom, "")
            if v1 != v2:
                conflicts.append(
                    AppraisalConflictItem(
                        unique_id=uid,
                        study_id=sid,
                        outcome=outcome,
                        tool=tool,
                        field_type="domain",
                        field_name=dom,
                        reviewer_1_value=v1,
                        reviewer_2_value=v2,
                    )
                )

        if rec1["overall_rating"] != rec2["overall_rating"]:
            conflicts.append(
                AppraisalConflictItem(
                    unique_id=uid,
                    study_id=sid,
                    outcome=outcome,
                    tool=tool,
                    field_type="overall",
                    field_name="overall_rating",
                    reviewer_1_value=rec1["overall_rating"],
                    reviewer_2_value=rec2["overall_rating"],
                )
            )

        all_qs = sorted(set(rec1["answers"]) | set(rec2["answers"]))
        for qid in all_qs:
            a1 = rec1["answers"].get(qid, "")
            a2 = rec2["answers"].get(qid, "")
            if a1 != a2:
                conflicts.append(
                    AppraisalConflictItem(
                        unique_id=uid,
                        study_id=sid,
                        outcome=outcome,
                        tool=tool,
                        field_type="signaling",
                        field_name=qid,
                        reviewer_1_value=a1,
                        reviewer_2_value=a2,
                    )
                )

    saved_csv: Optional[str] = None
    if out_csv is not None:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(APPRAISAL_CONFLICT_COLUMNS))
            writer.writeheader()
            for item in conflicts:
                writer.writerow(item.model_dump(mode="json"))
        saved_csv = str(out_p)

    return AppraisalComparisonReport(
        tool=tool,
        matched_records=matched,
        conflict_count=len(conflicts),
        only_in_r1=only_r1,
        only_in_r2=only_r2,
        conflicts=conflicts,
        csv_path=saved_csv,
    )
