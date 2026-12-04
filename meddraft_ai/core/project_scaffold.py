"""Project scaffolding for all 6 ClinSynth-Suite study formats.

Creates standardized project directories and starter configuration files via
``python -m meddraft_ai init-project <dir> --type <study_type>``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from meddraft_ai.core.study_router import (
    DEFAULT_REPORTING_GUIDELINES,
    normalize_study_type,
)
from meddraft_ai.core.thesis_state import (
    ThesisStateManager,
    resolve_university_profile_path,
)

_STARTER_TEMPLATE_FIELDS: dict[str, list[dict[str, Any]]] = {
    "systematic": [
        {
            "field": "study_design",
            "type": "enum",
            "help_text": "Primary study design (e.g., RCT, Cohort, Case-Control).",
            "required_anchor": True,
            "allowed_values": ["RCT", "Cohort", "Case-Control", "Cross-Sectional", "Other"],
            "target_section": "Methods",
        },
        {
            "field": "sample_size_total",
            "type": "number",
            "help_text": "Total enrolled or analysed participants.",
            "required_anchor": True,
            "target_section": "Results",
        },
        {
            "field": "primary_outcome_effect",
            "type": "string",
            "help_text": "Primary outcome estimate, 95% CI, and p-value as reported.",
            "required_anchor": True,
            "target_section": "Results",
        },
    ],
    "umbrella": [
        {
            "field": "review_databases_searched",
            "type": "list",
            "help_text": "Databases searched by the included systematic review.",
            "required_anchor": True,
            "target_section": "Methods",
        },
        {
            "field": "included_primary_studies_count",
            "type": "number",
            "help_text": "Number of underlying primary studies included in the review.",
            "required_anchor": True,
            "target_section": "Results",
        },
        {
            "field": "pooled_conclusion",
            "type": "string",
            "help_text": "Main review conclusion and pooled effect direction.",
            "required_anchor": True,
            "target_section": "Results",
        },
    ],
    "scoping": [
        {
            "field": "pcc_population",
            "type": "string",
            "help_text": "Target population charted in this source.",
            "required_anchor": True,
            "target_section": "Methods",
        },
        {
            "field": "pcc_concept_theme",
            "type": "string",
            "help_text": "Core concept or intervention theme addressed.",
            "required_anchor": True,
            "target_section": "Results",
        },
        {
            "field": "pcc_context_setting",
            "type": "string",
            "help_text": "Geographic, clinical, or care-level context.",
            "required_anchor": True,
            "target_section": "Methods",
        },
    ],
    "narrative": [
        {
            "field": "thematic_domain",
            "type": "string",
            "help_text": "Primary mechanistic or clinical theme supported by the source.",
            "required_anchor": True,
            "target_section": "Introduction",
        },
        {
            "field": "key_quantitative_finding",
            "type": "string",
            "help_text": "Headline empirical finding or mechanism reported.",
            "required_anchor": True,
            "target_section": "Results",
        },
    ],
    "cross-sectional": [
        {
            "field": "sampling_frame_and_n",
            "type": "number",
            "help_text": "Final analytic sample size (N).",
            "required_anchor": True,
            "target_section": "Methods",
        },
        {
            "field": "instrument_reliability_alpha",
            "type": "number",
            "help_text": "Reported Cronbach's alpha or reliability coefficient if survey-based.",
            "required_anchor": True,
            "target_section": "Methods",
        },
        {
            "field": "adjusted_effect_estimate",
            "type": "string",
            "help_text": "Primary adjusted OR/PR/beta with 95% CI and reference group.",
            "required_anchor": True,
            "target_section": "Results",
        },
    ],
    "thesis": [
        {
            "field": "study_population",
            "type": "string",
            "help_text": "Target cohort/population description.",
            "required_anchor": True,
            "target_section": "Methods",
        },
        {
            "field": "sample_size_total",
            "type": "number",
            "help_text": "Final sample size matching thesis_state.json.",
            "required_anchor": True,
            "target_section": "Results",
        },
        {
            "field": "key_outcome_finding",
            "type": "string",
            "help_text": "Primary finding linked to thesis objectives.",
            "required_anchor": True,
            "target_section": "Results",
        },
    ],
}


def _build_study_spec(study_type: str, title: str, profile_name: str) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "study_type": study_type,
        "title": title or f"Untitled {study_type.replace('-', ' ').title()} Study",
        "reporting_guideline": DEFAULT_REPORTING_GUIDELINES[study_type],
        "humanizer_profile": "general",
        "enable_cairo_thesis_guide": False,
        "extraction_model": "gemini-3.8-flash",
        "writing_model": "gemini-4-neon",
        "citation_style": "APA" if study_type in ("cross-sectional", "thesis") else "Harvard",
        "enabled_skills": [],
        "blocked_skills": [],
    }
    if study_type in ("systematic", "umbrella"):
        spec["pico"] = {
            "population": "",
            "intervention": "",
            "comparator": "",
            "outcome": "",
        }
    elif study_type == "scoping":
        spec["pcc"] = {
            "population": "",
            "concept": "",
            "context": "",
        }
    elif study_type == "cross-sectional":
        spec["design"] = "cross-sectional"
    elif study_type == "thesis":
        spec["university_profile"] = f"{Path(profile_name).stem}.yaml"
        spec["objectives"] = []
        spec["sample_counts"] = {}
    return spec


def _write_if_needed(path: Path, content: str, force: bool, created: list[str]) -> None:
    if force or not path.exists():
        path.write_text(content, encoding="utf-8")
        created.append(str(path))


def scaffold_project(
    project_dir: Path | str,
    study_type: str,
    *,
    title: str = "",
    profile_name: str = "default_academic",
    force: bool = False,
) -> dict[str, Any]:
    """Create a complete ClinSynth-Suite project workspace for ``study_type``."""
    norm_type = normalize_study_type(study_type)
    root = Path(project_dir)
    root.mkdir(parents=True, exist_ok=True)

    subdirs = ["protocol", "included studies", "meta", "audit_exports"]
    if norm_type == "thesis":
        subdirs.append("chapters")
    for name in subdirs:
        (root / name).mkdir(parents=True, exist_ok=True)

    created_files: list[str] = []

    spec_payload = _build_study_spec(norm_type, title, profile_name)
    _write_if_needed(
        root / "study_spec.json",
        json.dumps(spec_payload, indent=2, ensure_ascii=False) + "\n",
        force=force,
        created=created_files,
    )

    template_payload = {
        "template_name": f"{norm_type.replace('-', '_')}_starter_template",
        "version": "1.0",
        "fields": _STARTER_TEMPLATE_FIELDS[norm_type],
    }
    _write_if_needed(
        root / "extraction_template.yaml",
        yaml.safe_dump(template_payload, sort_keys=False, allow_unicode=True),
        force=force,
        created=created_files,
    )

    extra_paths: dict[str, str] = {}
    if norm_type == "thesis":
        profile_src = resolve_university_profile_path(name_or_path=profile_name)
        profile_dst = root / "university_profile.yaml"
        if force or not profile_dst.exists():
            shutil.copyfile(profile_src, profile_dst)
            created_files.append(str(profile_dst))
        extra_paths["university_profile"] = str(profile_dst)

        state_existed = (root / ThesisStateManager.FILENAME).exists()
        mgr = ThesisStateManager(root, thesis_title=spec_payload["title"])
        mgr.sync_from_study_spec(spec_payload)
        if force or not state_existed:
            mgr.save()
            created_files.append(str(mgr.state_path))
        extra_paths["thesis_state"] = str(mgr.state_path)

    return {
        "success": True,
        "project_dir": str(root),
        "study_type": norm_type,
        "reporting_guideline": spec_payload["reporting_guideline"],
        "directories": [str(root / d) for d in subdirs],
        "study_spec": str(root / "study_spec.json"),
        "extraction_template": str(root / "extraction_template.yaml"),
        "created_files": created_files,
        **extra_paths,
    }
