"""Shared deterministic grounding, prompt loading, normalization, and audit CSV helpers for Stage 2 appraisal."""

from __future__ import annotations

import asyncio
import csv
import inspect
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path
from meddraft_ai.extraction.grounding_verifier import GroundingVerifier
from meddraft_ai.extraction.parse_cache import CachedPDFParse, render_imrad_chunk


CochraneAnswer = Literal["Y", "PY", "PN", "N", "NI"]
BinaryCheckAnswer = Literal["YES", "NO", "UNCLEAR", "NA"]
AmstarAnswer = Literal["YES", "PARTIAL_YES", "NO", "NA"]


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


def normalize_cochrane_answer(raw: Any) -> CochraneAnswer:
    """Normalize signaling responses to ``Y``, ``PY``, ``PN``, ``N``, or ``NI``."""
    tok = re.sub(r"[^a-z]+", "", str(raw or "").strip().lower())
    if tok in {"y", "yes"}:
        return "Y"
    if tok in {"py", "probablyyes", "probyes"}:
        return "PY"
    if tok in {"pn", "probablyno", "probno"}:
        return "PN"
    if tok in {"n", "no"}:
        return "N"
    return "NI"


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
) -> Path:
    """Write Stage 2 appraisal review CSV with ``human_verified`` and ``human_override``."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(APPRAISAL_REVIEW_COLUMNS))
        writer.writeheader()
        for row in rows:
            clean_row = {col: row.get(col, "") for col in APPRAISAL_REVIEW_COLUMNS}
            if not clean_row["human_verified"]:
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
