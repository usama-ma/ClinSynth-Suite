"""Study-type routing, positive/negative skill firewall, and section-level search lock.

Supports all 6 ClinSynth-Suite study formats:
    ``systematic``, ``umbrella``, ``scoping``, ``narrative``,
    ``cross-sectional``, ``thesis``.

Key guarantees:
1. **Positive + negative skill routing**:
   - Hardcoded Cairo Dentistry ``Thesis_guide.md`` / ``thesis-master-guide`` is
     blocked by default across ALL study types unless explicitly enabled via
     ``enable_cairo_thesis_guide=True`` or ``enabled_skills``.
   - ``systematic-review-discussion`` and ``grade`` are blocked in ``scoping``,
     ``cross-sectional``, and ``narrative`` studies.
   - ``--humanize`` defaults to neutral ``humanizer_general.md`` rather than
     ``humanizer_noora`` unless overridden via ``humanizer_profile="noora"``
     or ``enabled_skills``.
2. **Section-Level Search Lock**:
   - In structured designs (``systematic``, ``umbrella``, ``scoping``,
     ``cross-sectional``, ``thesis``), Phase 1 web search is hard-locked OFF
     for ``methods``, ``results``, ``abstract``, and ``references``, remaining
     allowed ONLY for ``introduction`` and ``discussion``.
   - In ``narrative`` reviews, web search remains allowed across sections.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

SUPPORTED_STUDY_TYPES: tuple[str, ...] = (
    "systematic",
    "umbrella",
    "scoping",
    "narrative",
    "cross-sectional",
    "thesis",
)

STRUCTURED_STUDY_TYPES: frozenset[str] = frozenset(
    {
        "systematic",
        "umbrella",
        "scoping",
        "cross-sectional",
        "thesis",
    }
)

_STUDY_TYPE_ALIASES: dict[str, str] = {
    "systematic": "systematic",
    "systematic-review": "systematic",
    "systematic_review": "systematic",
    "meta-analysis": "systematic",
    "meta_analysis": "systematic",
    "sr": "systematic",
    "sr-ma": "systematic",
    "umbrella": "umbrella",
    "umbrella-review": "umbrella",
    "umbrella_review": "umbrella",
    "overview": "umbrella",
    "overview-of-reviews": "umbrella",
    "scoping": "scoping",
    "scoping-review": "scoping",
    "scoping_review": "scoping",
    "narrative": "narrative",
    "narrative-review": "narrative",
    "narrative_review": "narrative",
    "cross-sectional": "cross-sectional",
    "cross_sectional": "cross-sectional",
    "crosssectional": "cross-sectional",
    "manuscript": "cross-sectional",
    "clinical-report": "cross-sectional",
    "observational": "cross-sectional",
    "thesis": "thesis",
    "dissertation": "thesis",
    "phd-thesis": "thesis",
    "masters-thesis": "thesis",
}

DEFAULT_REPORTING_GUIDELINES: dict[str, str] = {
    "systematic": "PRISMA 2020",
    "umbrella": "PRIOR",
    "scoping": "PRISMA-ScR",
    "narrative": "SANRA",
    "cross-sectional": "STROBE",
    "thesis": "INSTITUTIONAL_THESIS",
}

CAIRO_THESIS_SKILL_IDS: frozenset[str] = frozenset(
    {
        "thesis_guide",
        "thesis-master-guide",
    }
)

DEFAULT_GLOBAL_BLOCKED_SKILLS: frozenset[str] = frozenset(
    {
        "thesis_guide",
        "thesis-master-guide",
        "humanizer_noora",
        "humanizer-noora",
    }
)

POSITIVE_SKILLS_BY_TYPE: dict[str, tuple[str, ...]] = {
    "systematic": (
        "systematic-review-discussion",
        "grade",
        "claim-source-verification",
        "stats-reporting-audit",
        "citation-integrity",
        "scientific-prose-style",
        "prisma-p-auditor",
    ),
    "umbrella": (
        "prior-umbrella",
        "systematic-review-discussion",
        "grade",
        "claim-source-verification",
        "stats-reporting-audit",
        "citation-integrity",
        "scientific-prose-style",
        "prisma-p-auditor",
    ),
    "scoping": (
        "prisma-scr-gap-map",
        "review-article-architecture",
        "citation-integrity",
        "claim-source-verification",
        "scientific-prose-style",
        "prisma-p-auditor",
    ),
    "narrative": (
        "sanra-narrative",
        "review-article-architecture",
        "citation-integrity",
        "academic-search-agent",
        "scientific-prose-style",
    ),
    "cross-sectional": (
        "observational-stats-writer",
        "stats-reporting-audit",
        "results-analysis",
        "claim-source-verification",
        "citation-integrity",
        "scientific-prose-style",
        "strobe-cherries-auditor",
        "causal-language-linter",
    ),
    "thesis": (
        "university-thesis-profiles",
        "thesis-consistency-keeper",
        "thesis-discussion-writer",
        "citation-integrity",
        "stats-reporting-audit",
        "claim-source-verification",
        "scientific-prose-style",
        "viva-examiner",
    ),
}

# Thesis-only packs: blocked in every non-thesis design unless explicitly enabled.
_THESIS_ONLY_PACKS: frozenset[str] = frozenset(
    {"university-thesis-profiles", "thesis-consistency-keeper", "viva-examiner"}
)

NEGATIVE_SKILLS_BY_TYPE: dict[str, frozenset[str]] = {
    "systematic": frozenset(
        {
            "thesis_guide",
            "thesis-master-guide",
            "thesis-discussion-writer",
            "prisma-scr-gap-map",
            "sanra-narrative",
        }
    )
    | _THESIS_ONLY_PACKS,
    "umbrella": frozenset(
        {
            "thesis_guide",
            "thesis-master-guide",
            "thesis-discussion-writer",
            "prisma-scr-gap-map",
            "sanra-narrative",
        }
    )
    | _THESIS_ONLY_PACKS,
    "scoping": frozenset(
        {
            "systematic-review-discussion",
            "grade",
            "thesis_guide",
            "thesis-master-guide",
            "thesis-discussion-writer",
            "prior-umbrella",
            "sanra-narrative",
        }
    )
    | _THESIS_ONLY_PACKS,
    "narrative": frozenset(
        {
            "systematic-review-discussion",
            "grade",
            "thesis_guide",
            "thesis-master-guide",
            "thesis-discussion-writer",
            "prior-umbrella",
            "prisma-scr-gap-map",
        }
    )
    | _THESIS_ONLY_PACKS,
    "cross-sectional": frozenset(
        {
            "systematic-review-discussion",
            "grade",
            "thesis_guide",
            "thesis-master-guide",
            "thesis-discussion-writer",
            "prior-umbrella",
            "prisma-scr-gap-map",
            "sanra-narrative",
        }
    )
    | _THESIS_ONLY_PACKS,
    "thesis": frozenset(
        {
            "thesis_guide",
            "thesis-master-guide",
            "systematic-review-discussion",
        }
    ),
}

# Stage 4 primary drafting pack(s) per design, in load-priority order.
DESIGN_DRAFTING_PACKS: dict[str, tuple[str, ...]] = {
    "systematic": ("systematic-review-discussion",),
    "umbrella": ("prior-umbrella",),
    "scoping": ("prisma-scr-gap-map",),
    "narrative": ("sanra-narrative",),
    "cross-sectional": ("observational-stats-writer",),
    "thesis": ("university-thesis-profiles", "thesis-consistency-keeper"),
}

# Stage 4/5 reporting-guideline auditors per design.
DESIGN_AUDITOR_PACKS: dict[str, tuple[str, ...]] = {
    "systematic": ("prisma-p-auditor",),
    "umbrella": ("prisma-p-auditor",),
    "scoping": ("prisma-p-auditor",),
    "narrative": ("sanra-narrative",),
    "cross-sectional": ("strobe-cherries-auditor",),
    "thesis": ("viva-examiner",),
}

# ``study_spec.json`` ``design`` values (thesis or other types) that make a
# project observational, so the causal-language linter must run.
OBSERVATIONAL_DESIGN_HINTS: frozenset[str] = frozenset(
    {
        "cross-sectional",
        "cross_sectional",
        "observational",
        "cohort",
        "case-control",
        "case_control",
        "survey",
        "kap",
        "ecological",
        "registry",
    }
)

_SEARCH_ALLOWED_SECTIONS_STRUCTURED: frozenset[str] = frozenset({"introduction", "discussion"})
_SEARCH_LOCKED_SECTIONS_STRUCTURED: frozenset[str] = frozenset(
    {"methods", "results", "abstract", "references"}
)


def _normalize_skill_id(skill_name_or_path: str) -> str:
    """Normalize a skill identifier, stem, or relative path for comparison."""
    text = str(skill_name_or_path or "").strip().replace("\\", "/").lower()
    if not text:
        return ""
    parts = [p for p in text.split("/") if p]
    if len(parts) >= 2 and parts[-1] in {"skill.md", "skill.txt"}:
        token = parts[-2]
    else:
        token = parts[-1]
    for suffix in (".md", ".txt"):
        if token.endswith(suffix):
            token = token[: -len(suffix)]
    return token


def normalize_study_type(raw: str) -> str:
    """Normalize a CLI or ``study_spec.json`` study type to one of the 6 core formats."""
    key = str(raw or "").strip().lower().replace("_", "-")
    if key in _STUDY_TYPE_ALIASES:
        return _STUDY_TYPE_ALIASES[key]
    raise ValueError(
        f"Unsupported study_type {raw!r}. Supported formats: {', '.join(SUPPORTED_STUDY_TYPES)}."
    )


def normalize_section_name(section: str) -> str:
    """Map manuscript/thesis section headings to canonical search-lock buckets."""
    cleaned = re.sub(r"[^a-z0-9\s&]+", " ", (section or "").lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "other"

    if any(tok in cleaned for tok in ("method", "methodology", "material", "protocol", "search strategy")):
        return "methods"
    if any(tok in cleaned for tok in ("result", "finding", "outcome")):
        return "results"
    if any(tok in cleaned for tok in ("reference", "bibliography")):
        return "references"
    if "abstract" in cleaned or cleaned == "title and abstract":
        return "abstract"
    if any(tok in cleaned for tok in ("discussion", "conclusion", "limitation", "recommendation", "summary")):
        return "discussion"
    if any(tok in cleaned for tok in ("intro", "background", "rationale", "literature review", "aim", "objective")):
        return "introduction"
    return cleaned


@dataclass
class StudySpec:
    """Validated representation of ``study_spec.json``."""

    study_type: str = "narrative"
    title: str = ""
    reporting_guideline: str = ""
    enabled_skills: list[str] = field(default_factory=list)
    blocked_skills: list[str] = field(default_factory=list)
    humanizer_profile: str = "general"
    enable_cairo_thesis_guide: bool = False
    extraction_model: Optional[str] = None
    writing_model: Optional[str] = None
    citation_style: str = "Harvard"
    pico: dict[str, Any] = field(default_factory=dict)
    pre_specified_confounders: list[str] = field(default_factory=list)
    co_interventions: list[str] = field(default_factory=list)
    analysis_sets: dict[str, list[str]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.study_type = normalize_study_type(self.study_type)
        if not self.reporting_guideline:
            self.reporting_guideline = DEFAULT_REPORTING_GUIDELINES[self.study_type]
        profile = (self.humanizer_profile or "general").strip().lower()
        self.humanizer_profile = profile if profile in {"general", "noora"} else "general"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "StudySpec":
        raw_type = data.get("study_type") or data.get("type") or "narrative"
        known_keys = {
            "study_type",
            "type",
            "title",
            "reporting_guideline",
            "enabled_skills",
            "blocked_skills",
            "humanizer_profile",
            "enable_cairo_thesis_guide",
            "extraction_model",
            "writing_model",
            "citation_style",
            "pico",
            "pre_specified_confounders",
            "co_interventions",
            "analysis_sets",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}
        raw_sets = data.get("analysis_sets") or {}
        analysis_sets = {
            str(k): [str(item).strip() for item in (v or []) if str(item).strip()]
            for k, v in raw_sets.items()
            if isinstance(v, (list, tuple, set))
        }
        return cls(
            study_type=str(raw_type),
            title=str(data.get("title") or ""),
            reporting_guideline=str(data.get("reporting_guideline") or ""),
            enabled_skills=list(data.get("enabled_skills") or []),
            blocked_skills=list(data.get("blocked_skills") or []),
            humanizer_profile=str(data.get("humanizer_profile") or "general"),
            enable_cairo_thesis_guide=bool(data.get("enable_cairo_thesis_guide", False)),
            extraction_model=data.get("extraction_model"),
            writing_model=data.get("writing_model"),
            citation_style=str(data.get("citation_style") or "Harvard"),
            pico=dict(data.get("pico") or {}),
            pre_specified_confounders=[
                str(x).strip()
                for x in (data.get("pre_specified_confounders") or [])
                if str(x).strip()
            ],
            co_interventions=[
                str(x).strip()
                for x in (data.get("co_interventions") or [])
                if str(x).strip()
            ],
            analysis_sets=analysis_sets,
            extra=extra,
        )


class StudyRouter:
    """Enforces positive/negative skill routing and section-level web-search locks."""

    def __init__(self, spec: StudySpec) -> None:
        self.spec = spec
        self._explicit_enabled = {_normalize_skill_id(s) for s in spec.enabled_skills if s}
        self._explicit_blocked = {_normalize_skill_id(s) for s in spec.blocked_skills if s}

    @classmethod
    def from_spec_dict(cls, data: Mapping[str, Any]) -> "StudyRouter":
        return cls(StudySpec.from_mapping(data))

    @classmethod
    def from_project_dir(
        cls,
        project_dir: Path | str | None,
        fallback_type: str = "narrative",
    ) -> "StudyRouter":
        """Load ``study_spec.json`` from ``project_dir`` if present, else construct defaults."""
        if project_dir is not None:
            p = Path(project_dir)
            spec_path = p if p.is_file() else p / "study_spec.json"
            if spec_path.is_file():
                data = json.loads(spec_path.read_text(encoding="utf-8-sig"))
                if "study_type" not in data and "type" not in data:
                    data["study_type"] = fallback_type
                return cls.from_spec_dict(data)
        return cls(StudySpec(study_type=fallback_type))

    def get_blocked_skills(self) -> set[str]:
        """Compute the effective set of normalized blocked skill IDs."""
        blocked = set(DEFAULT_GLOBAL_BLOCKED_SKILLS)
        blocked.update(NEGATIVE_SKILLS_BY_TYPE.get(self.spec.study_type, frozenset()))
        blocked.update(self._explicit_blocked)

        # Explicit opt-in switches
        if self.spec.enable_cairo_thesis_guide or (self._explicit_enabled & CAIRO_THESIS_SKILL_IDS):
            blocked.difference_update(CAIRO_THESIS_SKILL_IDS)

        if self.spec.humanizer_profile == "noora" or "humanizer_noora" in self._explicit_enabled:
            blocked.discard("humanizer_noora")
            blocked.discard("humanizer-noora")

        # Any remaining explicit enabled_skills override default type blocks,
        # except explicit blocked_skills always win.
        blocked.difference_update(self._explicit_enabled - self._explicit_blocked)
        return blocked

    def get_positive_skills(self) -> list[str]:
        """Return positively enabled skills for this study format, preserving priority order."""
        blocked = self.get_blocked_skills()
        ordered: list[str] = []
        for candidate in list(POSITIVE_SKILLS_BY_TYPE.get(self.spec.study_type, ())) + list(
            self.spec.enabled_skills
        ):
            norm = _normalize_skill_id(candidate)
            if norm and norm not in blocked and candidate not in ordered:
                ordered.append(candidate)
        if self.spec.enable_cairo_thesis_guide and "thesis-master-guide" not in ordered:
            ordered.append("thesis-master-guide")
        return ordered

    def is_skill_blocked(self, skill_name_or_path: str) -> bool:
        """Return True when ``skill_name_or_path`` is blocked for this study."""
        norm = _normalize_skill_id(skill_name_or_path)
        if not norm:
            return False
        blocked = self.get_blocked_skills()
        if norm in blocked:
            return True
        # Also match directory segment in relative/absolute paths
        parts = [
            _normalize_skill_id(seg)
            for seg in str(skill_name_or_path).replace("\\", "/").split("/")
            if seg
        ]
        return any(seg in blocked for seg in parts)

    def is_skill_allowed(self, skill_name_or_path: str) -> bool:
        """Inverse of :meth:`is_skill_blocked`."""
        return not self.is_skill_blocked(skill_name_or_path)

    def filter_skills(self, skill_items: Iterable[str]) -> list[str]:
        """Filter an iterable of skill names or paths using positive/negative policy."""
        return [item for item in skill_items if self.is_skill_allowed(item)]

    def allows_grade(self) -> bool:
        """True only when GRADE certainty language/scoring is valid and unblocked."""
        if self.spec.study_type in ("scoping", "cross-sectional", "narrative"):
            return "grade" in self._explicit_enabled and not self.is_skill_blocked("grade")
        return self.is_skill_allowed("grade")

    def resolve_humanizer_keywords(self) -> list[str]:
        """Return folder keywords for ``HumanizerSpecialist``.

        Defaults to neutral ``humanizer_general`` unless ``humanizer_profile='noora'``
        or ``humanizer_noora`` is explicitly enabled in ``study_spec.json``.
        """
        if (
            self.spec.humanizer_profile == "noora"
            or "humanizer_noora" in self._explicit_enabled
            or "humanizer-noora" in self._explicit_enabled
        ) and not self.is_skill_blocked("humanizer_noora"):
            return ["humanizer_noora", "humanizer_general", "humanizer-main"]
        return ["humanizer_general"]

    def is_web_search_allowed(self, section: str) -> bool:
        """Section-Level Search Lock.

        - ``narrative``: live web search allowed across sections.
        - Structured designs (``systematic``, ``umbrella``, ``scoping``,
          ``cross-sectional``, ``thesis``): hard-locked OFF for ``methods``,
          ``results``, ``abstract``, and ``references``; allowed ONLY for
          ``introduction`` and ``discussion``.
        """
        if self.spec.study_type == "narrative":
            return True
        bucket = normalize_section_name(section)
        if bucket in _SEARCH_LOCKED_SECTIONS_STRUCTURED:
            return False
        if bucket in _SEARCH_ALLOWED_SECTIONS_STRUCTURED:
            return True
        return False

    def partition_sections_for_search(
        self, sections: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        """Split ``sections`` into ``(search_allowed_sections, search_locked_sections)``."""
        allowed: list[str] = []
        locked: list[str] = []
        for sec in sections:
            if self.is_web_search_allowed(sec):
                allowed.append(sec)
            else:
                locked.append(sec)
        return allowed, locked

    def get_design_drafting_packs(self) -> list[str]:
        """Return Stage 4 primary drafting prompt pack IDs allowed for this study type."""
        candidates = DESIGN_DRAFTING_PACKS.get(self.spec.study_type, ())
        return [pack for pack in candidates if self.is_skill_allowed(pack)]

    def get_design_auditor_packs(self) -> list[str]:
        """Return Stage 4/5 reporting-guideline auditor pack IDs allowed for this study type."""
        candidates = DESIGN_AUDITOR_PACKS.get(self.spec.study_type, ())
        return [pack for pack in candidates if self.is_skill_allowed(pack)]

    def requires_causal_lint(self) -> bool:
        """Return True when the deterministic causal-language linter must enforce associational prose."""
        if "causal-language-linter" in self._explicit_blocked:
            return False
        if self.spec.study_type == "cross-sectional":
            return True
        design_hint = str(
            self.spec.extra.get("design")
            or self.spec.extra.get("study_design")
            or ""
        ).strip().lower()
        return design_hint in OBSERVATIONAL_DESIGN_HINTS

