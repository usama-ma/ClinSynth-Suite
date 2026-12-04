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
from typing import Any, Optional


_ABBREV_PATTERN = re.compile(r"\b([A-Za-z][A-Za-z0-9\-\s]{3,60}?)\s*\(([A-Z][A-Z0-9\-]{1,12})\)")
_TABLE_PATTERN = re.compile(r"(?im)^\s*(?:\*\*)?(Table\s+\d+)\b[:.\-\s]*([^\n*]{0,160})")
_FIGURE_PATTERN = re.compile(r"(?im)^\s*(?:\*\*)?(Figure\s+\d+|Fig\.\s*\d+)\b[:.\-\s]*([^\n*]{0,160})")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        """Detect numeric/abbreviation/table drift against locked thesis state."""
        warnings: list[str] = []

        # Sample count consistency: if a locked count key appears near a conflicting N=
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

        # Abbreviation re-definition drift
        for match in _ABBREV_PATTERN.finditer(text or ""):
            expansion = " ".join(match.group(1).split())
            abbr = match.group(2).strip()
            existing = self.state.abbreviations.get(abbr)
            if existing and existing.lower() != expansion.lower():
                warnings.append(
                    f"[{chapter_name}] Abbreviation '{abbr}' redefined as '{expansion}' "
                    f"(locked as '{existing}')."
                )

        return warnings

    def to_prompt_context(self) -> str:
        """Render locked state into a compact prompt section for chapter drafting."""
        lines = ["=== LOCKED THESIS STATE (thesis_state.json) ==="]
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
