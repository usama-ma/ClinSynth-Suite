import sys
import re
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from meddraft_ai.core.config import get_config
from meddraft_ai.core.skill_registry import SkillRegistry
from meddraft_ai.core.llm_client import LLMClient

logger = logging.getLogger(__name__)

class BaseSpecialist:
    def __init__(
        self,
        name: str,
        folder_keywords: list,
        priority_keywords: list | None = None,
        study_router=None,
        default_stage: str = "writing",
    ):
        self.name = name
        self.folder_keywords = folder_keywords
        self.priority_keywords = priority_keywords or []
        self.study_router = study_router
        self.config = get_config()
        self.registry = SkillRegistry().load()
        self.llm = LLMClient(default_stage=default_stage)

    def _is_skill_blocked(self, rel_or_abs_path: str, skill_name: str = "") -> bool:
        if self.study_router is None:
            return False
        if self.study_router.is_skill_blocked(rel_or_abs_path):
            return True
        if skill_name and self.study_router.is_skill_blocked(skill_name):
            return True
        return False

    def _read_prompt_file(self, file_path: str) -> str:
        try:
            return Path(file_path).read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            return Path(file_path).read_text(encoding="utf-8", errors="replace").strip()
        except FileNotFoundError:
            logger.warning("Prompt file not found: %s", file_path)
            return ""
        except OSError as err:
            logger.error("Cannot read prompt file %s: %s", file_path, err)
            return ""

    def get_preamble(self) -> str:
        preamble_path = self.config.PROMPTS_DIR / "agent_instructions.md"
        if preamble_path.exists():
            try:
                content = preamble_path.read_text(encoding="utf-8")
                rules_end = content.find("## Task 1:")
                if rules_end != -1:
                    return content[:rules_end].strip()
                return content[:5000].strip()
            except OSError as err:
                logger.error("Cannot read preamble file %s: %s", preamble_path, err)
        return "Core Persona: ClinSynth-Suite Medical Research Assistant (Zero-Hallucination Policy enabled)."

    def load_context(self, task_hint: str = None) -> str:
        MAX_CONTEXT_CHARS = 60000
        # Budget reserved for query-relevant Nature skills (phase 1 below).
        # Existing packs keep first claim on the remainder, so non-Nature
        # queries produce byte-identical context to before this integration.
        NATURE_FIRST_PASS_CHARS = 30000
        context_parts = []
        total_chars = 0
        loaded_paths = set()

        def _append(abs_path: str, name: str, content: str) -> bool:
            nonlocal total_chars
            entry = f"### SKILL: {name}\n{content}\n"
            if total_chars + len(entry) > MAX_CONTEXT_CHARS:
                return False
            context_parts.append(entry)
            total_chars += len(entry)
            loaded_paths.add(abs_path)
            return True

        # Phase 0: a specialist's own core pack must survive the 60k budget.
        # Without this, walk order can let large supporting packs exhaust the
        # budget before the primary skill is reached. Empty for every existing
        # specialist, so their byte-for-byte context is unchanged.
        for frag in self.priority_keywords:
            for reg_skill in self.registry.skills:
                norm = reg_skill["abs_path"].replace("\\", "/")
                if frag not in norm or norm in loaded_paths:
                    continue
                if self._is_skill_blocked(reg_skill.get("rel_path", norm), reg_skill.get("name", "")):
                    continue
                content = self._read_prompt_file(reg_skill["abs_path"])
                if not content:
                    continue
                entry_len = len(f"### SKILL: {reg_skill['name']}\n{content}\n")
                if total_chars + entry_len > MAX_CONTEXT_CHARS:
                    logger.warning(
                        "Priority skill %s exceeds the context budget; loading it would evict supporting packs.",
                        reg_skill["abs_path"],
                    )
                    continue
                _append(reg_skill["abs_path"], reg_skill["name"], content)
                break

        # Phase 1: preload only the Nature skills this query actually needs
        # (and only those assigned to this specialist). Empty for queries
        # without Nature signals — existing behavior untouched.
        try:
            from meddraft_ai.core.nature_integration import (
                get_nature_chain,
                nature_keywords_for,
            )
            from meddraft_ai.core.skill_registry import AUTO_ROUTE_KEYWORDS
            own_frags = nature_keywords_for(self.name)
            if task_hint and own_frags:
                _, _, chain_skills = get_nature_chain(task_hint)
                # Chain skills first (priority order), then keyword-overlap
                # matches at the registry's >= 2-signal threshold.
                lowered = task_hint.lower()
                wanted = list(chain_skills)
                for skill_name, phrases in AUTO_ROUTE_KEYWORDS.items():
                    if skill_name in wanted:
                        continue
                    if sum(1 for kw in phrases if kw in lowered) >= 2:
                        wanted.append(skill_name)
                budgeted = 0
                for skill in wanted:
                    if self._is_skill_blocked(skill, skill):
                        continue
                    frag = next((f for f in own_frags if skill in f), None)
                    if frag is None:
                        continue
                    for reg_skill in self.registry.skills:
                        norm = reg_skill["abs_path"].replace("\\", "/")
                        if frag in norm and norm not in loaded_paths:
                            if self._is_skill_blocked(reg_skill.get("rel_path", norm), reg_skill.get("name", "")):
                                continue
                            content = self._read_prompt_file(reg_skill["abs_path"])
                            if not content:
                                continue
                            entry_len = len(f"### SKILL: {reg_skill['name']}\n{content}\n")
                            if budgeted + entry_len > NATURE_FIRST_PASS_CHARS:
                                break
                            if _append(reg_skill["abs_path"], reg_skill["name"], content):
                                budgeted += entry_len
                            break
        except ImportError:
            pass

        # Phase 2: legacy walk-order loading of the remaining packs.
        for skill in self.registry.skills:
            path_str = skill["abs_path"].replace("\\", "/")
            if not any(kw in path_str for kw in self.folder_keywords):
                continue
            if skill["abs_path"] in loaded_paths:
                continue
            if self._is_skill_blocked(skill.get("rel_path", path_str), skill.get("name", "")):
                continue
            skill_path = Path(skill["abs_path"])
            folder = skill_path.parent
            if (folder / "SKILL.md").exists() and skill_path.name != "SKILL.md":
                continue
            content = self._read_prompt_file(skill["abs_path"])
            if not content:
                continue
            entry = f"### SKILL: {skill['name']}\n{content}\n"
            if total_chars + len(entry) > MAX_CONTEXT_CHARS:
                if total_chars == 0:
                    # A single oversized file (e.g. agent_instructions.md at
                    # ~100KB) must not abort loading entirely — skip it so
                    # smaller packs still load. Once anything has loaded, keep
                    # the original stop-at-budget behavior, so specialists
                    # that already load context are byte-for-byte unaffected.
                    logger.debug("Skipping oversized skill file %s (%d chars).",
                                 skill["abs_path"], len(entry))
                    continue
                break
            context_parts.append(entry)
            total_chars += len(entry)
        return "\n".join(context_parts)

    def format_prompt(self, user_query: str) -> dict:
        preamble = self.get_preamble()
        context = self.load_context(user_query)
        system_prompt = (
            f"ROLE AND CORE POLICIES:\n{preamble}\n\n"
            f"SPECIALIST CONTEXT & REFERENCE SKILLS:\n{context}\n\n"
            f"You are now acting as the {self.name} specialist. Adhere strictly to core policies and guidelines."
        )
        return {"system_prompt": system_prompt, "user_prompt": user_query}

    def execute(self, user_query: str) -> str:
        prompts = self.format_prompt(user_query)
        try:
            return self.llm.query(prompts["system_prompt"], prompts["user_prompt"])
        except ValueError as err:
            # Missing API key — surface clearly so the user can act on it
            logger.error("%s specialist failed — configuration error: %s", self.name, err)
            raise
        except Exception as err:
            logger.error("%s specialist LLM call failed: %s", self.name, err)
            raise RuntimeError(f"{self.name} specialist failed: {err}") from err


class CoreWriterSpecialist(BaseSpecialist):
    def __init__(self, study_router=None):
        folder_keywords = [
            "agent_instructions",
            "sciwrite",
            "academic_research_skills",
            "medical_research_skills",
            "claude_scientific_writer",
            "citation-integrity",
            "surgical-word-reduction",
            # Nature layer: structural revision + figure logic + review articles.
            "manuscript-optimizer/SKILL.md",
            "results-section-revision/SKILL.md",
            "figure-planner/SKILL.md",
            "review-article-architecture/SKILL.md",
            "paper-bootstrap/SKILL.md",
            "draft-marker-discipline/SKILL.md",
        ]
        priority_keywords: list[str] = []
        if study_router is not None and hasattr(study_router, "get_design_drafting_packs"):
            for pack in study_router.get_design_drafting_packs():
                frag = f"{pack}/SKILL.md"
                if frag not in folder_keywords:
                    folder_keywords.insert(0, frag)
                if frag not in priority_keywords:
                    priority_keywords.append(frag)
        super().__init__(
            "CORE_WRITER",
            folder_keywords,
            priority_keywords=priority_keywords,
            study_router=study_router,
            default_stage="writing",
        )


class HumanizerSpecialist(BaseSpecialist):
    """
    Applied as an on-demand post-processing pass over full manuscript drafts.
    Defaults to neutral ``humanizer_general.md`` unless overridden to ``noora``
    in ``study_spec.json`` (or ``humanizer_profile='noora'``).
    """
    def __init__(self, study_router=None, humanizer_profile: str | None = None):
        if study_router is not None:
            keywords = study_router.resolve_humanizer_keywords()
        elif (humanizer_profile or "").strip().lower() == "noora":
            keywords = ["humanizer_noora", "humanizer_general", "humanizer-main"]
        else:
            keywords = ["humanizer_general"]
        super().__init__("HUMANIZER", keywords, study_router=study_router, default_stage="humanize")

    def humanize(self, full_manuscript_text: str) -> str:
        # Presentation (console output) belongs to the CLI layer; this method
        # only performs the LLM transformation and returns the result.
        user_prompt = (
            f"Please humanize the following completed academic manuscript draft while strictly preserving "
            f"all scientific facts, numbers, citations, and evidence integrity.\n\n"
            f"MANUSCRIPT DRAFT:\n\n{full_manuscript_text}"
        )
        return self.execute(user_prompt)


class VerifierAndStatsSpecialist(BaseSpecialist):
    def __init__(self, study_router=None):
        super().__init__("VERIFIER_AND_STATS", [
            "doi_reference_validator",
            "apa_reporting",
            "academic_research_skills/academic-pipeline",
            # Nature layer: semantic claim checks, reporting audit, preflight.
            "claim-source-verification/SKILL.md",
            "stats-reporting-audit/SKILL.md",
            "submission-audit/SKILL.md",
            "citation-verifier/SKILL.md",
            "data-availability/SKILL.md",
            # SR/MA Discussion gate: GRADE calibration, outcome coverage, prose bans.
            "systematic-review-discussion/SKILL.md",
        ], study_router=study_router, default_stage="audit")


class ProofReaderSpecialist(BaseSpecialist):
    def __init__(self, study_router=None):
        super().__init__("PROOF_READER", [
            "proofreading",
            "sciwrite",
            "academic_research_skills/academic-paper-reviewer",
            "citation-integrity",
            "surgical-word-reduction",
            # Nature layer: sentence lint, de-auditing, clarity/logic diagnosis.
            "scientific-prose-style/SKILL.md",
            "anti-defensive-writing/SKILL.md",
            "write-scientific-manuscript/SKILL.md",
        ], study_router=study_router, default_stage="proofreading")


class ReferencesSpecialist(BaseSpecialist):
    def __init__(self):
        super().__init__("REFERENCES", ["doi_reference_validator", "research_surfer", "medical-clinicaltrials"])


class TrialsSpecialist(BaseSpecialist):
    """Filtered ClinicalTrials.gov search + NCT-ID deep dives.

    Loaded automatically whenever the task text carries clinical-trial
    signals (see SkillRegistry auto-routing for medical-clinicaltrials).
    """
    def __init__(self):
        super().__init__("TRIALS", ["medical-clinicaltrials"])


class DeepResearchSpecialist(BaseSpecialist):
    def __init__(self):
        super().__init__("DEEP_RESEARCH", [
            "academic_research_skills/deep-research",
            "research_surfer",
            "academic-search-agent",
            # PDF toolkit: text/table extraction, OCR fallback, forms.
            "pdf/SKILL.md",
            # Nature layer: single-paper deep notes.
            "paper-analyzer/SKILL.md",
        ])


class AcademicPaperSpecialist(BaseSpecialist):
    def __init__(self):
        super().__init__("ACADEMIC_PAPER", [
            "academic_research_skills/academic-paper",
            "claude_scientific_writer",
            # Nature layer: venue fit, figure craft, findings bridge.
            "nature-portfolio-playbook/SKILL.md",
            "figure-style/SKILL.md",
            "figure-planner/SKILL.md",
            "results-analysis/SKILL.md",
        ])


class RebuttalSpecialist(BaseSpecialist):
    """Author-side reviewer-response workflow: inventory every ask, draft
    calibrated point-by-point replies, and grade coverage.

    Loaded automatically whenever the task text carries rebuttal signals
    (see SkillRegistry auto-routing for rebuttal-response / paper-reviewer).
    """
    def __init__(self, study_router=None):
        super().__init__("REBUTTAL", [
            "rebuttal-response/SKILL.md",
            "paper-reviewer/SKILL.md",
        ], study_router=study_router, default_stage="rebuttal")


class MedPaperAssistantSpecialist(BaseSpecialist):
    def __init__(self, study_router=None):
        super().__init__("MED_PAPER_ASSISTANT", ["med_paper_assistant", "medical_research_skills"], study_router=study_router, default_stage="writing")


class SystematicReviewDiscussionSpecialist(BaseSpecialist):
    """Publication-grade Discussion writer for systematic reviews and
    meta-analyses.

    Carries the SR/MA Discussion architect pack plus the supporting integrity,
    statistics, and prose skills it delegates to. Loaded by ``main.py`` whenever
    ``--type`` is ``systematic-review`` or ``meta-analysis``, and available for
    direct use by tooling and tests.
    """

    def __init__(self, study_router=None):
        super().__init__(
            "SYSTEMATIC_REVIEW_DISCUSSION",
            [
                "systematic-review-discussion/SKILL.md",
                "claim-source-verification/SKILL.md",
                "stats-reporting-audit/SKILL.md",
                "scientific-prose-style/SKILL.md",
            ],
            # The core pack is the contract; load it before any supporting pack
            # so walk order and the 60k budget cannot evict it.
            priority_keywords=["systematic-review-discussion/SKILL.md"],
            study_router=study_router,
            default_stage="discussion",
        )

    def draft(self, study_brief: str) -> str:
        """Draft a Discussion from an already-assembled study brief.

        The brief must contain the inventory, the Master Evidence Summary, the
        PICO, and the target output. No numerical result is supplied by this
        method: everything comes from the caller's verified evidence.
        """
        return self.execute(
            "Apply the systematic-review-discussion skill workflow. First confirm the "
            "workspace inventory and the Master Evidence Summary Table, then write the "
            "Discussion in the required block order. Discuss every pooled outcome, "
            "including null and safety findings. Calibrate every certainty verb to its "
            "GRADE rating, split limitations into study-level and review-level with "
            "State-Impact-Mitigate, and make the future-research agenda specific. "
            "No em dashes, no banned AI vocabulary, no invented or rounded numbers.\n\n"
            f"{study_brief}"
        )


class SecondaryCitationSpecialist(BaseSpecialist):
    """Traces nested/secondary citations to their root study and emits dual
    ``as cited in`` attribution. Loaded automatically whenever the task text
    matches the secondary-citation-extractor skill (see SkillRegistry).
    """
    def __init__(self):
        super().__init__("SECONDARY_CITATION", ["secondary-citation-extractor"])

    def trace(self, excerpt_or_pdf_text: str) -> str:
        from meddraft_ai.extraction.secondary_citation import (
            SecondaryCitationExtractor,
        )
        markdown = SecondaryCitationExtractor.extract_to_markdown(excerpt_or_pdf_text)
        return self.execute(
            "Apply the secondary-citation-extractor skill workflow to the text below. "
            "Distinguish the container author from the root author, trace each "
            "in-text key to the bibliography, and emit the dual-attribution output "
            "template (do not invent metadata).\n\n"
            f"PRE-EXTRACTED DUAL CITATIONS:\n{markdown}\n\n"
            f"SOURCE TEXT:\n{excerpt_or_pdf_text[:6000]}"
        )


class ObservationalStatsWriterSpecialist(BaseSpecialist):
    """APA 7th Results writer for cross-sectional/observational Table 1 & regression JSON.

    Validates stats and renders Markdown tables deterministically in Python first;
    aborts without calling the LLM if blocking validation errors are detected, and
    checks finished prose for reciprocal reference-category flips.
    """

    def __init__(self, study_router=None):
        super().__init__(
            "OBSERVATIONAL_STATS_WRITER",
            [
                "observational-stats-writer/SKILL.md",
                "apa_reporting",
                "stats-reporting-audit/SKILL.md",
            ],
            priority_keywords=["observational-stats-writer/SKILL.md"],
            study_router=study_router,
            default_stage="results",
        )

    def draft_results(
        self,
        stats: Mapping[str, Any],
        study_description: str = "",
        meta_dir: Path | str | None = None,
        check_flips: bool = True,
    ) -> dict[str, Any]:
        from meddraft_ai.synthesis.observational_stats import (
            detect_reference_flips,
            export_observational_tables,
            render_stats_markdown,
            validate_observational_stats,
        )

        report = validate_observational_stats(stats)
        tables_md = render_stats_markdown(stats) if report.passed or stats.get("table1") or stats.get("regressions") else ""
        if meta_dir is not None:
            export_observational_tables(stats, meta_dir)

        if not report.passed:
            return {
                "passed": False,
                "validation": report.to_dict(),
                "tables_markdown": tables_md,
                "narrative": "",
                "reference_flips": [],
            }

        warnings_block = (
            "\n".join(f"- [{w.code}] {w.location}: {w.message}" for w in report.warnings)
            or "None."
        )
        prompt = (
            "Apply the observational-stats-writer skill workflow.\n"
            f"Study description: {study_description or 'Cross-sectional / observational study'}\n\n"
            f"PRE-VALIDATED MARKDOWN TABLES (copy values verbatim; never invert or recalculate):\n"
            f"{tables_md}\n\n"
            f"VALIDATION WARNINGS:\n{warnings_block}\n\n"
            "Draft the APA 7th Results narrative (Participant characteristics, Univariable associations, "
            "Multivariable model) preserving every reference category and numeric token."
        )
        narrative = self.execute(prompt)
        flips = detect_reference_flips(narrative, stats) if check_flips else []
        return {
            "passed": len(flips) == 0,
            "validation": report.to_dict(),
            "tables_markdown": tables_md,
            "narrative": narrative,
            "reference_flips": flips,
        }


class ThesisConsistencyKeeperSpecialist(BaseSpecialist):
    """Cross-chapter thesis continuity specialist wired to ``ThesisStateManager`` and YAML profiles."""

    def __init__(
        self,
        project_dir: Path | str,
        profile_name: str | None = None,
        study_router=None,
        thesis_title: str = "",
    ):
        from meddraft_ai.core.thesis_state import ThesisStateManager, load_university_profile

        self.project_dir = Path(project_dir)
        self.state_manager = ThesisStateManager(self.project_dir, thesis_title=thesis_title)
        self.profile = load_university_profile(profile_name, project_dir=self.project_dir)

        folder_keywords = [
            "thesis-consistency-keeper/SKILL.md",
            "university-thesis-profiles/SKILL.md",
            "thesis-discussion-writer/SKILL.md",
        ]
        if self.profile.requires_arabic_rtl():
            folder_keywords.append("arabic-mixed-rtl")

        super().__init__(
            "THESIS_CONSISTENCY_KEEPER",
            folder_keywords,
            priority_keywords=[
                "thesis-consistency-keeper/SKILL.md",
                "university-thesis-profiles/SKILL.md",
            ],
            study_router=study_router,
            default_stage="writing",
        )

    def build_chapter_context(self, chapter_name: str) -> str:
        return (
            f"{self.profile.render_prompt_context(chapter_name)}\n\n"
            f"{self.state_manager.to_prompt_context()}"
        )

    def check_and_checkpoint(
        self,
        chapter_name: str,
        text: str,
        file_path: Path | str | None = None,
        status: str = "drafted",
    ) -> dict[str, Any]:
        warnings = self.state_manager.check_consistency(chapter_name, text)
        checkpoint = self.state_manager.checkpoint_chapter(
            chapter_name,
            text,
            file_path=file_path,
            status=status,
        )
        return {
            "chapter": chapter_name,
            "warnings": warnings,
            "checkpoint": checkpoint,
            "state_path": str(self.state_manager.state_path),
        }

    def draft_chapter(
        self,
        chapter_name: str,
        prompt_body: str,
        file_path: Path | str | None = None,
    ) -> dict[str, Any]:
        context_block = self.build_chapter_context(chapter_name)
        full_prompt = (
            f"Draft thesis chapter '{chapter_name}' while preserving all locked thesis state "
            f"and institutional profile rules.\n\n{context_block}\n\nTASK:\n{prompt_body}"
        )
        text = self.execute(full_prompt)
        res = self.check_and_checkpoint(chapter_name, text, file_path=file_path)
        return {
            "chapter": chapter_name,
            "text": text,
            "warnings": res["warnings"],
            "checkpoint": res["checkpoint"],
            "state_path": res["state_path"],
        }


class DesignAuditorSpecialist(BaseSpecialist):
    """Reporting-guideline auditor specialist (e.g. ``strobe-cherries-auditor``, ``prisma-p-auditor``)."""

    def __init__(self, auditor_pack: str, study_router=None):
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "", (auditor_pack or "").strip())
        if not cleaned:
            raise ValueError("auditor_pack must be a non-empty prompt pack identifier.")
        self.auditor_pack = cleaned
        frag = f"{cleaned}/SKILL.md"
        tag = cleaned.upper().replace("-", "_")
        super().__init__(
            f"DESIGN_AUDITOR_{tag}",
            [frag, "claim-source-verification/SKILL.md", "stats-reporting-audit/SKILL.md"],
            priority_keywords=[frag],
            study_router=study_router,
            default_stage="audit",
        )

    def audit_draft(self, draft_text: str, study_context: str = "") -> str:
        prompt = (
            f"Apply the {self.auditor_pack} checklist rigorously to the manuscript/protocol below.\n"
            + (f"\nSTUDY CONTEXT:\n{study_context}\n" if study_context else "")
            + f"\nDRAFT:\n\n{draft_text}"
        )
        return self.execute(prompt)


class VivaExaminerSpecialist(BaseSpecialist):
    """Thesis defense examiner combining referee critique and grounded rebuttal answers."""

    def __init__(self, study_router=None):
        super().__init__(
            "VIVA_EXAMINER",
            [
                "viva-examiner/SKILL.md",
                "paper-reviewer/SKILL.md",
                "rebuttal-response/SKILL.md",
            ],
            priority_keywords=["viva-examiner/SKILL.md"],
            study_router=study_router,
            default_stage="audit",
        )

    def build_dossier(
        self,
        project_dir: Path | str,
        chapter_files: Sequence[Path | str] | None = None,
    ) -> dict[str, Any]:
        from meddraft_ai.core.thesis_state import ThesisStateManager, load_university_profile

        proj = Path(project_dir)
        mgr = ThesisStateManager(proj)
        profile = load_university_profile(project_dir=proj)

        discovered: list[tuple[str, Path]] = []
        if chapter_files:
            for item in chapter_files:
                p = Path(item)
                if p.is_file():
                    discovered.append((p.stem, p))
        else:
            seen_paths: set[Path] = set()
            for cname, meta in mgr.state.chapters.items():
                fp = meta.get("file_path")
                if fp:
                    p = Path(fp)
                    if p.is_file() and p.resolve() not in seen_paths:
                        discovered.append((cname, p))
                        seen_paths.add(p.resolve())
            if proj.is_dir():
                for p in sorted(proj.rglob("*.md")):
                    if "audit_exports" in p.parts or p.name.lower() == "readme.md":
                        continue
                    if p.resolve() not in seen_paths:
                        discovered.append((p.stem, p))
                        seen_paths.add(p.resolve())

        chapters_info: list[dict[str, Any]] = []
        consistency_warnings: list[str] = []
        for label, path in discovered:
            text = path.read_text(encoding="utf-8", errors="replace")
            warnings = mgr.check_consistency(label, text)
            consistency_warnings.extend(warnings)
            chapters_info.append(
                {
                    "label": label,
                    "path": str(path),
                    "word_count": len(re.findall(r"\b\w+\b", text)),
                    "excerpt": text[:4000],
                    "warnings": warnings,
                }
            )

        structural_gaps: list[str] = []
        if not mgr.state.locked_objectives:
            structural_gaps.append("No locked_objectives recorded in thesis_state.json.")
        if not mgr.state.operational_definitions:
            structural_gaps.append("No operational_definitions recorded in thesis_state.json.")
        if not mgr.state.sample_counts:
            structural_gaps.append("No sample_counts recorded in thesis_state.json.")

        present_keys = {
            re.sub(r"[^a-z0-9]+", "", str(k).lower())
            for k in list(mgr.state.chapters.keys()) + [c["label"] for c in chapters_info]
        }
        for spec in profile.chapters:
            cid = re.sub(r"[^a-z0-9]+", "", str(spec.get("id") or "").lower())
            ctitle = re.sub(r"[^a-z0-9]+", "", str(spec.get("title") or "").lower())
            matched = any(
                (cid and (cid in pk or pk in cid)) or (ctitle and (ctitle in pk or pk in ctitle))
                for pk in present_keys
                if pk
            )
            if not matched:
                structural_gaps.append(
                    f"Missing or uncheckpointed chapter: {spec.get('id')} ({spec.get('title')})."
                )

        return {
            "project_dir": str(proj),
            "thesis_title": mgr.state.thesis_title,
            "profile_id": profile.profile_id,
            "chapter_count": len(chapters_info),
            "chapters": chapters_info,
            "consistency_warnings": consistency_warnings,
            "structural_gaps": structural_gaps,
            "state_snapshot": mgr.state.to_dict(),
            "state_prompt_context": mgr.to_prompt_context(),
        }

    def examine(
        self,
        project_dir: Path | str,
        chapter_files: Sequence[Path | str] | None = None,
        num_questions: int = 15,
        invoke_llm: bool = True,
    ) -> dict[str, Any]:
        dossier = self.build_dossier(project_dir, chapter_files=chapter_files)
        if not invoke_llm:
            return {**dossier, "examiner_report": ""}

        warnings_txt = "\n".join(f"- {w}" for w in dossier["consistency_warnings"]) or "None."
        gaps_txt = "\n".join(f"- {g}" for g in dossier["structural_gaps"]) or "None."

        excerpt_blocks: list[str] = []
        budget = 28000
        for ch in dossier["chapters"]:
            if budget <= 0:
                break
            chunk = str(ch.get("excerpt") or "")[: min(3500, budget)]
            excerpt_blocks.append(f"### CHAPTER: {ch['label']} ({ch['word_count']} words)\n{chunk}")
            budget -= len(chunk)

        prompt = (
            f"Conduct a rigorous viva voce examination and generate {num_questions} likely defense questions "
            f"(including at least 3 Hostile questions) with grounded model answers.\n\n"
            f"{dossier['state_prompt_context']}\n\n"
            f"DETERMINISTIC CONSISTENCY WARNINGS:\n{warnings_txt}\n\n"
            f"STRUCTURAL GAPS:\n{gaps_txt}\n\n"
            f"CHAPTER EXCERPTS:\n" + ("\n\n".join(excerpt_blocks) or "No chapter files supplied.")
        )
        examiner_report = self.execute(prompt)
        return {**dossier, "examiner_report": examiner_report}
