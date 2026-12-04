"""Multi-chapter thesis state checkpointing backed by ``thesis_state.json``.

Maintains continuity across independent ``--chapter`` invocations for Master's
and PhD theses:
- locked objectives
- operational definitions
- sample counts
- abbreviations (term -> acronym + first-seen chapter)
- table and figure registries
- per-chapter completion metadata (path, word count, SHA-256, status)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from meddraft_ai.core.config import get_config


_ABBREV_PATTERN = re.compile(r"\b([A-Za-z][A-Za-z0-9\-\s]{3,60}?)\s*\(([A-Z][A-Z0-9\-]{1,12})\)")
_TABLE_PATTERN = re.compile(r"(?im)^\s*(?:\*\*)?(Table\s+\d+)\b[:.\-\s]*([^\n*]{0,160})")
_FIGURE_PATTERN = re.compile(r"(?im)^\s*(?:\*\*)?(Figure\s+\d+|Fig\.\s*\d+)\b[:.\-\s]*([^\n*]{0,160})")

_OBJECTIVE_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "among",
        "assess",
        "between",
        "clinical",
        "compare",
        "determine",
        "during",
        "effect",
        "evaluate",
        "examine",
        "groups",
        "investigate",
        "levels",
        "measure",
        "patients",
        "study",
        "their",
        "these",
        "those",
        "through",
        "using",
        "which",
        "within",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_chapter_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _normalize_caption(caption: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", (caption or "").lower())).strip()


def _extract_leading_int(label: str) -> Optional[int]:
    m = re.search(r"(\d+)", label or "")
    return int(m.group(1)) if m else None


@dataclass
class UniversityProfile:
    """Swappable university thesis profile loaded from YAML."""

    profile_id: str = "default_academic"
    institution: str = "Generic University"
    degree_levels: list[str] = field(default_factory=lambda: ["Master's", "PhD"])
    citation_style: str = "APA"
    body_language: str = "en"
    abstracts: list[str] = field(default_factory=lambda: ["en"])
    rtl_abstract_skill: Optional[str] = None
    front_matter: list[str] = field(default_factory=list)
    chapters: list[dict[str, Any]] = field(default_factory=list)
    back_matter: list[str] = field(default_factory=list)
    formatting: dict[str, Any] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    source_path: str = ""

    def requires_arabic_rtl(self) -> bool:
        """Return True when an Arabic abstract or explicit RTL skill is configured."""
        if any(str(a).strip().lower() == "ar" for a in self.abstracts):
            return True
        return bool(self.rtl_abstract_skill)

    def get_chapter_spec(self, chapter_name: str) -> Optional[dict[str, Any]]:
        """Match a chapter entry by ``id`` or ``title`` case-insensitively."""
        target = _normalize_chapter_key(chapter_name)
        if not target:
            return None
        for entry in self.chapters:
            if _normalize_chapter_key(str(entry.get("id") or "")) == target:
                return entry
            if _normalize_chapter_key(str(entry.get("title") or "")) == target:
                return entry
        for entry in self.chapters:
            cid = _normalize_chapter_key(str(entry.get("id") or ""))
            ctitle = _normalize_chapter_key(str(entry.get("title") or ""))
            if (cid and cid in target) or (ctitle and (ctitle in target or target in ctitle)):
                return entry
        return None

    def render_prompt_context(self, chapter_name: Optional[str] = None) -> str:
        """Render profile structure, tense, word target, and RTL routing directives."""
        lines = [
            f"=== UNIVERSITY THESIS PROFILE ({self.profile_id}) ===",
            f"Institution: {self.institution}",
            f"Citation Style: {self.citation_style}",
            f"Body Language: {self.body_language} | Abstracts: {', '.join(self.abstracts)}",
        ]
        if self.requires_arabic_rtl():
            rtl_skill = self.rtl_abstract_skill or "arabic-mixed-rtl"
            lines.append(
                f"Arabic/RTL Abstract Routing: enabled -> load {rtl_skill}.md for Arabic/mixed-RTL summary."
            )
        if self.chapters:
            lines.append("Chapter Plan:")
            for ch in self.chapters:
                lines.append(
                    f"  - {ch.get('id')}: {ch.get('title')} "
                    f"(tense: {ch.get('tense', 'standard')}; target words: {ch.get('word_target', 'unspecified')})"
                )
        if chapter_name:
            active = self.get_chapter_spec(chapter_name)
            if active:
                lines.append(
                    f"Active Chapter Spec ({chapter_name}): "
                    f"title='{active.get('title')}', tense='{active.get('tense', 'standard')}', "
                    f"word_target={active.get('word_target', 'unspecified')}"
                )
        if self.formatting:
            fmt_parts = [f"{k}={v}" for k, v in self.formatting.items()]
            lines.append("Formatting: " + ", ".join(fmt_parts))
        if self.rules:
            lines.append("Institutional Rules:")
            for rule in self.rules:
                lines.append(f"  - {rule}")
        return "\n".join(lines)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], source_path: str = "") -> "UniversityProfile":
        lang = dict(data.get("language") or {})
        raw_abstracts = lang.get("abstracts") or ["en"]
        if isinstance(raw_abstracts, str):
            raw_abstracts = [raw_abstracts]
        return cls(
            profile_id=str(data.get("profile_id") or "default_academic"),
            institution=str(data.get("institution") or "Generic University"),
            degree_levels=[str(x) for x in (data.get("degree_levels") or ["Master's", "PhD"])],
            citation_style=str(data.get("citation_style") or "APA"),
            body_language=str(lang.get("body") or "en"),
            abstracts=[str(a) for a in raw_abstracts],
            rtl_abstract_skill=lang.get("rtl_abstract_skill"),
            front_matter=[str(x) for x in (data.get("front_matter") or [])],
            chapters=[dict(c) for c in (data.get("chapters") or []) if isinstance(c, Mapping)],
            back_matter=[str(x) for x in (data.get("back_matter") or [])],
            formatting=dict(data.get("formatting") or {}),
            rules=[str(x) for x in (data.get("rules") or [])],
            source_path=source_path,
        )


def _shipped_profiles_dir() -> Path:
    return get_config().PROMPTS_DIR / "university-thesis-profiles" / "profiles"


def list_shipped_university_profiles() -> list[str]:
    """List profile IDs shipped under ``prompts/university-thesis-profiles/profiles``."""
    pdir = _shipped_profiles_dir()
    if not pdir.is_dir():
        return []
    return sorted(p.stem for p in pdir.glob("*.yaml"))


def resolve_university_profile_path(
    name_or_path: Optional[str | Path] = None,
    project_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve an explicit YAML path, a project's ``university_profile.yaml``, or a shipped profile."""
    if name_or_path is not None:
        explicit = Path(name_or_path)
        if explicit.is_file():
            return explicit
        stem = explicit.stem if explicit.suffix.lower() in {".yaml", ".yml"} else str(name_or_path).strip()
        if project_dir is not None:
            proj_named = Path(project_dir) / f"{stem}.yaml"
            if proj_named.is_file():
                return proj_named
        shipped = _shipped_profiles_dir() / f"{stem}.yaml"
        if shipped.is_file():
            return shipped
        raise FileNotFoundError(
            f"University profile {name_or_path!r} not found. Available shipped profiles: "
            f"{', '.join(list_shipped_university_profiles()) or 'none'}."
        )

    if project_dir is not None:
        proj_profile = Path(project_dir) / "university_profile.yaml"
        if proj_profile.is_file():
            return proj_profile

    default_profile = _shipped_profiles_dir() / "default_academic.yaml"
    if default_profile.is_file():
        return default_profile
    raise FileNotFoundError(f"Default university profile not found at {default_profile}.")


def load_university_profile(
    name_or_path: Optional[str | Path] = None,
    project_dir: Optional[str | Path] = None,
) -> UniversityProfile:
    """Load and parse a swappable university thesis YAML profile."""
    profile_path = resolve_university_profile_path(name_or_path=name_or_path, project_dir=project_dir)
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"University profile {profile_path} must deserialize to a mapping.")
    return UniversityProfile.from_mapping(raw, source_path=str(profile_path))


@dataclass
class ThesisState:
    """Serializable state for a multi-chapter thesis project."""

    thesis_title: str = ""
    degree_level: str = "Master's / PhD"
    locked_objectives: list[str] = field(default_factory=list)
    operational_definitions: dict[str, str] = field(default_factory=dict)
    sample_counts: dict[str, int | float | str] = field(default_factory=dict)
    abbreviations: dict[str, str] = field(default_factory=dict)
    abbreviation_first_chapter: dict[str, str] = field(default_factory=dict)
    table_registry: list[dict[str, Any]] = field(default_factory=list)
    figure_registry: list[dict[str, Any]] = field(default_factory=list)
    chapters: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThesisState":
        return cls(
            thesis_title=str(data.get("thesis_title") or ""),
            degree_level=str(data.get("degree_level") or "Master's / PhD"),
            locked_objectives=list(data.get("locked_objectives") or []),
            operational_definitions=dict(data.get("operational_definitions") or {}),
            sample_counts=dict(data.get("sample_counts") or {}),
            abbreviations=dict(data.get("abbreviations") or {}),
            abbreviation_first_chapter=dict(data.get("abbreviation_first_chapter") or {}),
            table_registry=list(data.get("table_registry") or []),
            figure_registry=list(data.get("figure_registry") or []),
            chapters=dict(data.get("chapters") or {}),
            updated_at=str(data.get("updated_at") or _utc_now()),
        )


class ThesisStateManager:
    """Reads, updates, checks, and atomically checkpoints ``thesis_state.json``."""

    FILENAME = "thesis_state.json"

    def __init__(self, project_dir: Path | str, thesis_title: str = "") -> None:
        self.project_dir = Path(project_dir)
        self.state_path = self.project_dir / self.FILENAME
        self.state = self.load()
        if thesis_title and not self.state.thesis_title:
            self.state.thesis_title = thesis_title

    def load(self) -> ThesisState:
        """Load ``thesis_state.json`` if present, else initialize an empty state."""
        if self.state_path.is_file():
            raw = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            return ThesisState.from_dict(raw)
        return ThesisState()

    def save(self) -> Path:
        """Persist ``thesis_state.json`` atomically."""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.state.updated_at = _utc_now()
        tmp_path = self.state_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(self.state.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.state_path)
        return self.state_path

    def sync_from_study_spec(self, spec_data: Mapping[str, Any]) -> None:
        """Seed locked fields from ``study_spec.json`` without overwriting existing state."""
        title = str(spec_data.get("title") or "").strip()
        if title and not self.state.thesis_title:
            self.state.thesis_title = title
        for obj in spec_data.get("objectives") or spec_data.get("locked_objectives") or []:
            self.lock_objective(str(obj))
        defs = spec_data.get("operational_definitions") or {}
        if isinstance(defs, Mapping):
            for term, definition in defs.items():
                if term not in self.state.operational_definitions:
                    self.set_operational_definition(str(term), str(definition))
        counts = spec_data.get("sample_counts") or {}
        if isinstance(counts, Mapping):
            for label, count in counts.items():
                if label not in self.state.sample_counts:
                    self.set_sample_count(str(label), count)

    def lock_objective(self, objective: str) -> None:
        cleaned = (objective or "").strip()
        if cleaned and cleaned not in self.state.locked_objectives:
            self.state.locked_objectives.append(cleaned)

    def set_operational_definition(self, term: str, definition: str) -> None:
        key = (term or "").strip()
        if key:
            self.state.operational_definitions[key] = (definition or "").strip()

    def set_sample_count(self, label: str, count: int | float | str) -> None:
        key = (label or "").strip()
        if key:
            self.state.sample_counts[key] = count

    def register_abbreviation(
        self,
        abbr: str,
        expansion: str,
        chapter_name: str = "",
    ) -> None:
        code = (abbr or "").strip()
        if not code:
            return
        if code not in self.state.abbreviations:
            self.state.abbreviations[code] = (expansion or "").strip()
            if chapter_name:
                self.state.abbreviation_first_chapter[code] = chapter_name

    def register_table(
        self,
        table_id: str,
        caption: str = "",
        chapter_name: str = "",
    ) -> None:
        tid = (table_id or "").strip()
        if not tid:
            return
        for entry in self.state.table_registry:
            if entry.get("id", "").lower() == tid.lower():
                return
        self.state.table_registry.append(
            {"id": tid, "caption": caption.strip(), "chapter": chapter_name}
        )

    def register_figure(
        self,
        figure_id: str,
        caption: str = "",
        chapter_name: str = "",
    ) -> None:
        fid = (figure_id or "").strip()
        if not fid:
            return
        for entry in self.state.figure_registry:
            if entry.get("id", "").lower() == fid.lower():
                return
        self.state.figure_registry.append(
            {"id": fid, "caption": caption.strip(), "chapter": chapter_name}
        )

    def next_table_number(self) -> int:
        nums = [
            n
            for entry in self.state.table_registry
            if (n := _extract_leading_int(str(entry.get("id") or ""))) is not None
        ]
        return (max(nums) + 1) if nums else 1

    def next_figure_number(self) -> int:
        nums = [
            n
            for entry in self.state.figure_registry
            if (n := _extract_leading_int(str(entry.get("id") or ""))) is not None
        ]
        return (max(nums) + 1) if nums else 1

    def _extract_entities_from_text(self, chapter_name: str, text: str) -> None:
        for match in _ABBREV_PATTERN.finditer(text):
            expansion = " ".join(match.group(1).split())
            abbr = match.group(2).strip()
            self.register_abbreviation(abbr, expansion, chapter_name=chapter_name)

        for match in _TABLE_PATTERN.finditer(text):
            self.register_table(
                match.group(1).strip(),
                caption=match.group(2).strip(),
                chapter_name=chapter_name,
            )

        for match in _FIGURE_PATTERN.finditer(text):
            self.register_figure(
                match.group(1).strip(),
                caption=match.group(2).strip(),
                chapter_name=chapter_name,
            )

    def checkpoint_chapter(
        self,
        chapter_name: str,
        text: str,
        file_path: Optional[Path | str] = None,
        status: str = "drafted",
        auto_save: bool = True,
    ) -> dict[str, Any]:
        """Record a drafted/verified chapter and update shared thesis registries."""
        chap = (chapter_name or "").strip()
        if not chap:
            raise ValueError("chapter_name must be non-empty.")

        self._extract_entities_from_text(chap, text or "")
        word_count = len(re.findall(r"\b\w+\b", text or ""))
        sha256 = hashlib.sha256((text or "").encode("utf-8")).hexdigest()

        entry = {
            "chapter": chap,
            "status": status,
            "word_count": word_count,
            "sha256": sha256,
            "file_path": str(file_path) if file_path else "",
            "updated_at": _utc_now(),
        }
        self.state.chapters[chap] = entry
        if auto_save:
            self.save()
        return entry

    def check_consistency(self, chapter_name: str, text: str) -> list[str]:
        """Detect sample-count, abbreviation, table/figure collision, and objective drift."""
        warnings: list[str] = []

        # 1. Sample count consistency: if a locked count key appears near a conflicting N=
        for label, locked_val in self.state.sample_counts.items():
            if not isinstance(locked_val, int):
                continue
            label_pattern = re.escape(label).replace(r"\_", r"[\s_]+")
            pattern = re.compile(
                rf"{label_pattern}[^.\n]{{0,40}}?(?:\bn\s*=\s*|\b)(\d+)\b",
                re.IGNORECASE,
            )
            for match in pattern.finditer(text or ""):
                found = int(match.group(1))
                if found != locked_val:
                    warnings.append(
                        f"[{chapter_name}] Sample count mismatch for '{label}': "
                        f"expected {locked_val}, found {found}."
                    )

        # 2. Abbreviation re-definition drift
        for match in _ABBREV_PATTERN.finditer(text or ""):
            expansion = " ".join(match.group(1).split())
            abbr = match.group(2).strip()
            existing = self.state.abbreviations.get(abbr)
            if existing and existing.lower() != expansion.lower():
                warnings.append(
                    f"[{chapter_name}] Abbreviation '{abbr}' redefined as '{expansion}' "
                    f"(locked as '{existing}')."
                )

        # 3. Table / Figure number reuse with a different caption across chapters
        for label, pattern, registry in (
            ("Table", _TABLE_PATTERN, self.state.table_registry),
            ("Figure", _FIGURE_PATTERN, self.state.figure_registry),
        ):
            existing_map = {
                num: entry
                for entry in registry
                if (num := _extract_leading_int(str(entry.get("id") or ""))) is not None
            }
            for match in pattern.finditer(text or ""):
                tid = match.group(1).strip()
                cap = match.group(2).strip()
                num = _extract_leading_int(tid)
                if num is None or num not in existing_map:
                    continue
                prior = existing_map[num]
                prior_chap = str(prior.get("chapter") or "").strip()
                if prior_chap and prior_chap.lower() == chapter_name.strip().lower():
                    continue
                prior_cap = _normalize_caption(str(prior.get("caption") or ""))
                new_cap = _normalize_caption(cap)
                if prior_cap and new_cap and prior_cap != new_cap:
                    warnings.append(
                        f"[{chapter_name}] {label} {num} number collision: caption '{cap}' "
                        f"conflicts with registered caption from '{prior_chap}' ('{prior.get('caption', '')}')."
                    )

        # 4. Discussion / Chapter 5 objective coverage check
        chap_low = (chapter_name or "").lower()
        if self.state.locked_objectives and any(
            tok in chap_low for tok in ("discussion", "chapter 5", "chapter_5", "conclusion")
        ):
            text_low = (text or "").lower()
            for idx, obj in enumerate(self.state.locked_objectives, start=1):
                keywords = [
                    w
                    for w in re.findall(r"\b[a-z0-9]{5,}\b", obj.lower())
                    if w not in _OBJECTIVE_STOPWORDS
                ]
                if not keywords:
                    keywords = re.findall(r"\b[a-z0-9]{3,}\b", obj.lower())
                if keywords and not any(kw in text_low for kw in keywords):
                    warnings.append(
                        f"[{chapter_name}] Locked Objective {idx} appears unaddressed: '{obj}'."
                    )

        return warnings

    def to_prompt_context(self) -> str:
        """Render locked state into a compact prompt section for chapter drafting."""
        lines = [
            "=== LOCKED THESIS STATE (thesis_state.json) ===",
            f"Next Table Number: Table {self.next_table_number()} | Next Figure Number: Figure {self.next_figure_number()}",
        ]
        if self.state.thesis_title:
            lines.append(f"Title: {self.state.thesis_title}")
        if self.state.locked_objectives:
            lines.append("Locked Objectives:")
            for idx, obj in enumerate(self.state.locked_objectives, start=1):
                lines.append(f"  {idx}. {obj}")
        if self.state.operational_definitions:
            lines.append("Operational Definitions:")
            for k, v in self.state.operational_definitions.items():
                lines.append(f"  - {k}: {v}")
        if self.state.sample_counts:
            lines.append("Locked Sample Counts:")
            for k, v in self.state.sample_counts.items():
                lines.append(f"  - {k}: {v}")
        if self.state.abbreviations:
            lines.append("Registered Abbreviations:")
            for abbr, exp in sorted(self.state.abbreviations.items()):
                lines.append(f"  - {abbr}: {exp}")
        if self.state.table_registry:
            lines.append("Registered Tables:")
            for tbl in self.state.table_registry:
                lines.append(f"  - {tbl.get('id')}: {tbl.get('caption', '')}")
        if self.state.figure_registry:
            lines.append("Registered Figures:")
            for fig in self.state.figure_registry:
                lines.append(f"  - {fig.get('id')}: {fig.get('caption', '')}")
        if self.state.chapters:
            lines.append("Completed / Checkpointed Chapters:")
            for cname, meta in self.state.chapters.items():
                lines.append(
                    f"  - {cname}: {meta.get('status', 'drafted')} "
                    f"({meta.get('word_count', 0)} words)"
                )
        return "\n".join(lines)
