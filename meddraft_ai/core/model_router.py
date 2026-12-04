"""Stage-aware two-tier model routing for ClinSynth-Suite.

Supports Gemini Tier 1 API keys (and any OpenAI-compatible ``LLM_PROVIDER=simple``
backend) with two distinct capability tiers:

- ``EXTRACTION_MODEL`` (default ``gemini-3.8-flash``, optional ``gemini-4-hydrogen``):
  screening, PDF extraction, appraisal signaling questions, and retry loops.
- ``WRITING_MODEL`` (default ``gemini-4-neon``):
  IMRaD drafting, Discussion, rebuttals, proofreading, humanization, and final audits.

Retains ``SIMPLE_MODEL`` as the fallback whenever a stage is unspecified or a
tier-specific model setting is empty.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from meddraft_ai.core.config import Config, get_config

ModelTier = Literal["extraction", "writing", "default"]

DEFAULT_EXTRACTION_MODEL = "gemini-3.8-flash"
OPTIONAL_HIGH_RECALL_EXTRACTION_MODEL = "gemini-4-hydrogen"
DEFAULT_WRITING_MODEL = "gemini-4-neon"

EXTRACTION_STAGES: frozenset[str] = frozenset(
    {
        "extraction",
        "extract",
        "pdf_extraction",
        "parse_pdf",
        "screening",
        "abstract_screening",
        "ta_screening",
        "fulltext_screening",
        "ft_screening",
        "appraisal",
        "rob",
        "signaling",
        "signaling_questions",
        "retry",
        "verification",
        "grounding",
    }
)

WRITING_STAGES: frozenset[str] = frozenset(
    {
        "writing",
        "write",
        "drafting",
        "draft",
        "imrad",
        "title",
        "abstract",
        "introduction",
        "literature_review",
        "methods",
        "methodology",
        "results",
        "discussion",
        "conclusion",
        "rebuttal",
        "rebuttals",
        "audit",
        "final_audit",
        "proofreading",
        "proofread",
        "humanize",
        "humanization",
        "synthesis",
        "stats_narrative",
    }
)


class ModelRouter:
    """Resolve the model name and endpoint details for a given pipeline stage."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or get_config()

    @staticmethod
    def classify_stage(stage: Optional[str], *, strict: bool = False) -> ModelTier:
        """Map a pipeline stage name to ``extraction``, ``writing``, or ``default``."""
        if stage is None or not str(stage).strip():
            return "default"

        norm = str(stage).strip().lower().replace("-", "_").replace(" ", "_")
        if norm in EXTRACTION_STAGES:
            return "extraction"
        if norm in WRITING_STAGES:
            return "writing"
        if strict:
            raise ValueError(
                f"Unknown pipeline stage {stage!r}. Expected one of "
                f"{sorted(EXTRACTION_STAGES | WRITING_STAGES)}."
            )
        return "default"

    def select_model(
        self,
        stage: Optional[str] = None,
        override_model: Optional[str] = None,
        *,
        strict: bool = False,
    ) -> str:
        """Return the model identifier for ``stage``, honoring overrides and fallbacks."""
        if override_model and str(override_model).strip():
            return str(override_model).strip()

        tier = self.classify_stage(stage, strict=strict)
        simple_fallback = (getattr(self.config, "SIMPLE_MODEL", "") or "").strip()

        if tier == "extraction":
            extraction_model = (getattr(self.config, "EXTRACTION_MODEL", "") or "").strip()
            return extraction_model or simple_fallback or DEFAULT_EXTRACTION_MODEL

        if tier == "writing":
            writing_model = (getattr(self.config, "WRITING_MODEL", "") or "").strip()
            return writing_model or simple_fallback or DEFAULT_WRITING_MODEL

        return simple_fallback or (getattr(self.config, "WRITING_MODEL", "") or "").strip() or DEFAULT_WRITING_MODEL

    def resolve_route(
        self,
        stage: Optional[str] = None,
        override_model: Optional[str] = None,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Return a complete routing descriptor for ``LLMClient`` / ``ProviderRouter``."""
        tier = self.classify_stage(stage, strict=strict)
        model = self.select_model(stage=stage, override_model=override_model, strict=strict)
        return {
            "stage": stage,
            "tier": tier,
            "model": model,
            "provider": "openai_compatible",
            "base_url": self.config.SIMPLE_BASE_URL,
            "api_key": self.config.SIMPLE_API_KEY,
        }
