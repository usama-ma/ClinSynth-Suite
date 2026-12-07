import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any

from meddraft_ai.core.config import get_config
from meddraft_ai.core.nature_integration import NATURE_TRIGGER_KEYWORDS as _NATURE_TRIGGERS

logger = logging.getLogger(__name__)

# Prompt sub-directories recognised as skill packs. load() indexes every
# .md/.txt file under prompts/ (including nested references), so this list is
# the registration contract — not a scan filter: add a new pack here so the
# registration tests and docs catch it, otherwise it still loads silently.
REGISTERED_PROMPT_SUBDIRS: List[str] = [
    "academic-writing",
    "academic_research_skills",
    "claude_scientific_writer",
    "doi_reference_validator",
    "humanizer-main",       # Phase 2: newly registered
    "humanizer_noora",
    "language-refinement",
    "med_paper_assistant",
    "medical_research_skills",
    "research_surfer",
    "sciwrite",
    "pdf",                  # Phase 2: newly registered
    "docx",                 # Phase 2: newly registered
    "pptx",                 # Deck builder + sourced figures (Noora PPT design language)
    "thesis-discussion-writer",
    "systematic-review-discussion",  # SR/MA Discussion architect (zero-omission + GRADE)
    "secondary-citation-extractor",  # Nested/secondary citation tracing + dual attribution
    "medical-clinicaltrials",  # Filtered ClinicalTrials.gov search + NCT lookup
    "citation-integrity",  # Numbered-citation discipline for lit reviews & methods
    "academic-search-agent",  # 3-phase Scholar search playbook (breadth → deep-read → iterate)
    "surgical-word-reduction",  # 3-pass surgical word-count reduction (structure → syntax → micro-polish)
    # Nature Paper Skills layer (20 vendored skills + manifest; see
    # meddraft_ai/core/nature_integration.py and prompts/nature-paper-skills/).
    "claim-source-verification",
    "citation-verifier",
    "stats-reporting-audit",
    "submission-audit",
    "rebuttal-response",
    "paper-reviewer",
    "manuscript-optimizer",
    "results-section-revision",
    "figure-planner",
    "figure-style",
    "scientific-prose-style",
    "anti-defensive-writing",
    "write-scientific-manuscript",
    "data-availability",
    "draft-marker-discipline",
    "paper-bootstrap",
    "review-article-architecture",
    "paper-analyzer",
    "results-analysis",
    "nature-portfolio-playbook",
    "nature-paper-skills",  # manifest + section-contract references
    # Stage 1–3 ClinSynth-Suite extraction, appraisal, and synthesis prompts
    "template-extractor",
    "inspect-sr-appraisal",
    "rob2-appraisal",
    "robins-i-appraisal",
    "jbi-nos-appraisal",
    "amstar2-robis-appraisal",
    "discordance-writer",
    "grade-sof-writer",
    # Stage 4 design-specific drafting packs (IDs referenced in study_router.py)
    "observational-stats-writer",
    "prisma-scr-gap-map",
    "prior-umbrella",
    "sanra-narrative",
    "university-thesis-profiles",
    "thesis-consistency-keeper",
    "strobe-cherries-auditor",
    "prisma-p-auditor",
    "viva-examiner",
    "journal-venue-profiles",
    # Stage 5 quality gates
    "causal-language-linter",
]

# Skill name → trigger phrases used by match_skill_for_task() for automatic
# routing. The secondary-citation-extractor entry delegates scoring to its
# code layer (SecondaryCitationExtractor.match_score) via lazy import so the
# registry stays dependency-light and import-cycle free. The clinical-trials
# entry likewise delegates to clinicaltrials.should_include_trials. The
# arabic-mixed-rtl entry is primarily script-detected (see
# core/language_routing.py); these phrases cover English-only task descriptions.
AUTO_ROUTE_KEYWORDS: Dict[str, List[str]] = {
    "arabic-mixed-rtl": [
        "arabic",
        "rtl",
        "right-to-left",
        "bilingual",
        "mixed-direction",
    ],
    "systematic-review-discussion": [
        "systematic review discussion",
        "meta-analysis discussion",
        "discussion architect",
        "publication-grade discussion",
        "discussion section of the systematic review",
        "grade certainty",
        "pooled effect",
        "forest plot interpretation",
        "zero-omission",
    ],
    "secondary-citation-extractor": [
        "as cited in",
        "secondary citation",
        "secondary source",
        "nested citation",
        "dual bibliography",
        "trace citation",
        "root author",
        "container author",
        "resolve reference",
    ],
    "medical-clinicaltrials": [
        "clinical trial",
        "clinical trials",
        "nct id",
        "recruiting trial",
        "trial phase",
        "trial status",
    ],
    "citation-integrity": [
        "literature review",
        "methodology section",
        "numbered citation",
        "citation integrity",
        "verifiable reference",
        "prohibited source",
    ],
    "academic-search-agent": [
        "background literature",
        "timeline of key papers",
        "seminal paper",
        "cited reference list",
        "research log",
        "breadth search",
    ],
    "surgical-word-reduction": [
        "reduce word count",
        "word limit",
        "over word limit",
        "shorten manuscript",
        "tighten prose",
        "concise revision",
    ],
    "pdf": [
        "pdf",
        "parse pdf",
        "parsing pdf",
        "parse this pdf",
        "pdf parsing",
        "extract text",
        "extract table",
        "extract data",
        "read pdf",
        "read this pdf",
        "pdf form",
        "fillable",
        "scanned pdf",
        "ocr",
        "merge pdf",
        "split pdf",
        "split pages",
        "rotate pdf",
        "pdf metadata",
        "annotate pdf",
        "watermark",
        "pdf document",
    ],
    "pptx": [
        "powerpoint",
        "pptx",
        "slide",
        "slides",
        "deck",
        "slide deck",
        "presentation deck",
        "lecture slides",
        "seminar slides",
        "defense slides",
        "thesis defense",
        "journal club slides",
        "make slides",
        "build slides",
        "create slides",
        "presentation slides",
        "conference slides",
    ],
    # Stage 4 / Stage 5 design-specific packs (distinctive, design-specific
    # phrases, so the >= 2-signal threshold is met only by on-topic tasks).
    "viva-examiner": [
        "viva",
        "viva voce",
        "defense questions",
        "defence questions",
        "mock examiner",
        "examiner questions",
    ],
    "strobe-cherries-auditor": [
        "strobe",
        "cherries",
        "web-based survey",
        "online survey",
        "kap survey",
        "cronbach",
    ],
    "prisma-p-auditor": [
        "prisma-p",
        "review protocol",
        "prospero",
        "protocol registration",
    ],
    "prisma-scr-gap-map": [
        "prisma-scr",
        "scoping review",
        "evidence gap map",
        "evidence-gap matrix",
        "population concept context",
    ],
    "prior-umbrella": [
        "umbrella review",
        "overview of reviews",
        "prior statement",
        "corrected covered area",
    ],
    "sanra-narrative": [
        "sanra",
        "narrative review",
        "thematic synthesis",
    ],
    "causal-language-linter": [
        "causal language",
        "causal claims",
        "associational language",
    ],
    # Nature Paper Skills triggers (single source of truth in nature_integration).
    **_NATURE_TRIGGERS,
}


class SkillRegistry:
    """
    Discovers, indexes, and loads prompt/skill files dynamically from
    meddraft_ai/prompts and all registered sub-directories.
    """

    def __init__(self) -> None:
        self.config = get_config()
        self.prompts_dir = self.config.PROMPTS_DIR
        self.skills: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> "SkillRegistry":
        """Walk the prompts directory tree and index every .md / .txt file."""
        self.skills = []
        if not self.prompts_dir.exists():
            logger.warning("Prompts directory not found: %s", self.prompts_dir)
            return self

        for root, dirs, files in os.walk(self.prompts_dir):
            dirs.sort(key=str.lower)
            files.sort(key=str.lower)
            for file in files:
                if not (file.endswith(".md") or file.endswith(".txt")):
                    continue
                abs_path = Path(root) / file
                try:
                    # Strict UTF-8: no silent corruption of medical Unicode symbols.
                    content = abs_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    # Last-resort fallback with replacement — still log it.
                    logger.debug("UTF-8 decode failed for %s; retrying with replacement.", abs_path)
                    try:
                        content = abs_path.read_text(encoding="utf-8", errors="replace")
                    except OSError as io_err:
                        logger.error("Cannot read skill file %s: %s", abs_path, io_err)
                        continue
                except OSError as io_err:
                    logger.error("Cannot read skill file %s: %s", abs_path, io_err)
                    continue

                keywords = set(re.findall(r"\b[a-zA-Z]{3,15}\b", content.lower()))
                try:
                    rel_path = abs_path.relative_to(self.prompts_dir)
                except ValueError:
                    rel_path = abs_path

                self.skills.append({
                    "name": file.replace(".md", "").replace(".txt", ""),
                    "abs_path": str(abs_path),
                    "rel_path": str(rel_path),
                    "keywords": list(keywords),
                })

        logger.debug("SkillRegistry loaded %d skill files.", len(self.skills))
        return self

    def _read_skill_file(self, abs_path: str) -> str:
        try:
            return Path(abs_path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return Path(abs_path).read_text(encoding="utf-8", errors="replace")
        except OSError as io_err:
            raise ValueError(
                f"Skill file found in index but cannot be read: {abs_path}"
            ) from io_err

    def _resolve_skill_dir(self, name: str) -> str | None:
        """Resolve a pack name (e.g. ``pdf``) to its ``SKILL.md``.

        The index is keyed by file stem, so a pack whose entry point is
        ``<pack>/SKILL.md`` would otherwise only be reachable as ``"SKILL"``.
        Directory names are matched only when they are a single safe path
        segment, which prevents traversal outside the prompts tree.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name or ""):
            return None
        candidate = self.prompts_dir / name / "SKILL.md"
        return str(candidate) if candidate.is_file() else None

    def get_skill(self, name: str) -> str:
        """
        Return the content of the named skill file.

        Resolution order: indexed file stem, then pack directory name whose
        entry point is ``SKILL.md``. Raises ValueError if the skill is not
        found so callers know the registry was not loaded or the name is wrong
        — rather than silently sending an empty prompt to the LLM.
        """
        for skill in self.skills:
            if skill["name"].lower() == name.lower():
                return self._read_skill_file(skill["abs_path"])

        dir_skill = self._resolve_skill_dir(name)
        if dir_skill:
            return self._read_skill_file(dir_skill)

        raise ValueError(
            f"Skill '{name}' not found in registry. "
            f"Available: {[s['name'] for s in self.skills]}"
        )

    @staticmethod
    def _is_blocked(skill_name: str, blocked_skills: set[str] | None) -> bool:
        if not blocked_skills:
            return False
        norm = skill_name.strip().lower().removesuffix(".md").removesuffix(".txt")
        blocked_norm = {
            b.strip().lower().removesuffix(".md").removesuffix(".txt")
            for b in blocked_skills
            if b
        }
        return norm in blocked_norm

    def match_skill_for_task(
        self,
        task_text: str,
        blocked_skills: set[str] | None = None,
    ) -> str | None:
        """Automatically route a task description to the most relevant skill.

        Dedicated code-layer scorers run first (systematic-review Discussion,
        secondary-citation-extractor, medical-clinicaltrials, mixed Arabic/Latin
        script detection), then the Nature Paper Skills chain hook; remaining
        packs fall back to keyword overlap.

        Returns the skill/pack name (e.g. ``"secondary-citation-extractor"``)
        or ``None`` when nothing matches confidently.
        """
        if not task_text:
            return None
        # Dedicated scorers — lazy imports, no cycles.
        try:
            from meddraft_ai.core.sr_discussion import should_trigger as _sr_trigger
            if not self._is_blocked("systematic-review-discussion", blocked_skills) and _sr_trigger(task_text):
                return "systematic-review-discussion"
        except ImportError:
            pass
        try:
            from meddraft_ai.extraction.secondary_citation import (
                SecondaryCitationExtractor,
            )
            if (
                not self._is_blocked(SecondaryCitationExtractor.skill_name, blocked_skills)
                and SecondaryCitationExtractor.should_trigger(task_text)
            ):
                return SecondaryCitationExtractor.skill_name
        except ImportError:
            pass
        try:
            from meddraft_ai.search.clinicaltrials import should_include_trials
            if not self._is_blocked("medical-clinicaltrials", blocked_skills) and should_include_trials(task_text):
                return "medical-clinicaltrials"
        except ImportError:
            pass
        # Mixed Arabic/Latin text is a mixed-direction document task whatever
        # the topic; English-only descriptions are caught by the Arabic/RTL cues.
        try:
            from meddraft_ai.core.language_routing import (
                ARABIC_MIXED_RTL_SKILL,
                matches_mixed_arabic_document_task,
            )
            if (
                not self._is_blocked(ARABIC_MIXED_RTL_SKILL, blocked_skills)
                and matches_mixed_arabic_document_task(task_text)
            ):
                return ARABIC_MIXED_RTL_SKILL
        except ImportError:
            pass
        # Nature Paper Skills chain hook — specific compound patterns
        # (submission preflight, rebuttal, Results repair, figure planning,
        # review articles, claim-source checks) route to the chain's primary
        # skill. Runs after the dedicated scorers so existing routing wins.
        try:
            from meddraft_ai.core.nature_integration import get_nature_chain
            _chain, _specialist, _skills = get_nature_chain(task_text)
            for candidate in _skills:
                if not self._is_blocked(candidate, blocked_skills):
                    return candidate
        except ImportError:
            pass

        lowered = task_text.lower()
        best_name: str | None = None
        best_score = 0
        for skill_name, keywords in AUTO_ROUTE_KEYWORDS.items():
            if skill_name in ("secondary-citation-extractor", "medical-clinicaltrials"):
                continue  # already handled above
            if self._is_blocked(skill_name, blocked_skills):
                continue
            score = sum(1 for kw in keywords if kw in lowered)
            if score > best_score:
                best_score = score
                best_name = skill_name
        if best_score >= 2:
            return best_name

        # Generic fallback: keyword overlap against indexed skill contents.
        if self.skills:
            scored: list[tuple[int, str]] = []
            task_words = set(re.findall(r"\b[a-z]{3,15}\b", lowered))
            for skill in self.skills:
                if self._is_blocked(skill["name"], blocked_skills) or self._is_blocked(
                    skill.get("rel_path", "").split("/")[0], blocked_skills
                ):
                    continue
                overlap = len(task_words & set(skill.get("keywords", [])))
                if overlap:
                    scored.append((overlap, skill["name"]))
            if scored:
                scored.sort(reverse=True)
                if scored[0][0] >= 3:
                    return scored[0][1]
        return None

    def get_skill_with_auto_routing(
        self,
        name_or_task: str,
        blocked_skills: set[str] | None = None,
    ) -> str:
        """Get a skill by exact name, falling back to automatic routing."""
        if self._is_blocked(name_or_task, blocked_skills):
            raise ValueError(f"Skill '{name_or_task}' is blocked by study routing policy.")
        try:
            return self.get_skill(name_or_task)
        except ValueError:
            routed = self.match_skill_for_task(name_or_task, blocked_skills=blocked_skills)
            if routed:
                return self.get_skill(routed)
            raise


def resolve_prompt_path(pack_name: str, filename: str = "SKILL.md") -> Path | None:
    """Resolve a single-segment prompt pack file under ``PROMPTS_DIR`` if present."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", pack_name or ""):
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", filename or ""):
        return None
    candidate = get_config().PROMPTS_DIR / pack_name / filename
    return candidate if candidate.is_file() else None

