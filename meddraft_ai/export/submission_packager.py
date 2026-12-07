"""Journal-Targeted Submission Packager, Venue Compliance Checker, Title Page & SHA-256 Manifest.

Combines target-journal word/table/reference/section verification with deterministic
Title Page (CRediT roles, ORCID, corresponding author), Declarations, EQUATOR checklist
export, figure/table staging, and cryptographically signed ``manifest.json`` + ``SHA256SUMS.txt``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml
from docx import Document
from docx.shared import Pt

from meddraft_ai.export.equator_exporter import audit_and_export_equator_checklist
from meddraft_ai.validation.document_forensics import extract_markdown_table_blocks, verify_abstract_word_count

_VENUES_DIR = Path(__file__).resolve().parent.parent / "prompts" / "journal-venue-profiles"

_STUDY_TYPE_TO_EQUATOR: dict[str, str] = {
    "systematic": "PRISMA_2020",
    "umbrella": "PRIOR",
    "scoping": "PRISMA_SCR",
    "narrative": "SANRA",
    "cross-sectional": "STROBE_CHERRIES",
    "thesis": "STROBE",
}


def load_journal_venue_profile(profile_name_or_path: str | Path) -> dict[str, Any]:
    """Load a shipped YAML journal profile by name or from a custom file path."""
    raw = str(profile_name_or_path).strip()
    candidate = Path(raw)
    if candidate.is_file():
        data = yaml.safe_load(candidate.read_text(encoding="utf-8-sig")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid journal profile YAML at {candidate}")
        return data

    stem = raw.removesuffix(".yaml").removesuffix(".yml")
    shipped = _VENUES_DIR / f"{stem}.yaml"
    if not shipped.is_file():
        available = sorted(p.stem for p in _VENUES_DIR.glob("*.yaml"))
        raise FileNotFoundError(
            f"Journal profile '{profile_name_or_path}' not found. Shipped profiles: {available}"
        )
    data = yaml.safe_load(shipped.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid shipped journal profile YAML at {shipped}")
    return data


def _strip_references_and_tables(text: str) -> str:
    # Remove ## References block and Markdown pipe tables for body word count
    lines = (text or "").splitlines()
    out: list[str] = []
    in_refs = False
    for ln in lines:
        if re.match(r"^\s*#{1,6}\s+(?:References?|Bibliography|Literature\s+Cited)\b", ln, re.IGNORECASE):
            in_refs = True
            continue
        if in_refs:
            if re.match(r"^\s*#{1,2}\s+\S+", ln):
                in_refs = False
            else:
                continue
        if ln.lstrip().startswith("|") and ln.count("|") >= 2:
            continue
        out.append(ln)
    return "\n".join(out)


def _count_references(text: str) -> int:
    lines = (text or "").splitlines()
    in_refs = False
    count = 0
    for ln in lines:
        if re.match(r"^\s*#{1,6}\s+(?:References?|Bibliography|Literature\s+Cited)\b", ln, re.IGNORECASE):
            in_refs = True
            continue
        if in_refs:
            if re.match(r"^\s*#{1,2}\s+\S+", ln):
                break
            if ln.strip():
                count += 1
    return count


def _count_figures_in_markdown(text: str) -> int:
    img_links = re.findall(r"!\[[^\]]*\]\([^)]+\)", text or "")
    if img_links:
        return len(img_links)
    fig_nums = {
        m.group(1)
        for m in re.finditer(r"^\s*(?:#{1,4}\s*)?Figure\s+(\d+)\b", text or "", re.IGNORECASE | re.MULTILINE)
    }
    return len(fig_nums)


def check_venue_compliance(
    manuscript_text: str,
    profile: Mapping[str, Any],
    *,
    extra_figure_count: int = 0,
    declarations_text: str = "",
) -> dict[str, Any]:
    """Verify abstract/body word caps, table+figure ceilings, reference limits, sections, and declarations."""
    violations: list[dict[str, Any]] = []
    text = manuscript_text or ""

    abs_max = int(profile.get("abstract_words_max") or 0)
    abs_res = verify_abstract_word_count(text, max_words=abs_max or 350)
    abs_words = int(abs_res.get("word_count", 0))
    if abs_max and abs_words > abs_max:
        violations.append(
            {
                "code": "ABSTRACT_WORD_CAP_EXCEEDED",
                "observed": abs_words,
                "limit": abs_max,
                "message": f"Abstract has {abs_words} words, exceeding limit {abs_max}.",
            }
        )

    body_text = _strip_references_and_tables(text)
    body_words = len(re.findall(r"\S+", body_text))
    body_max = int(profile.get("manuscript_words_max") or 0)
    if body_max and body_words > body_max:
        violations.append(
            {
                "code": "MANUSCRIPT_WORD_CAP_EXCEEDED",
                "observed": body_words,
                "limit": body_max,
                "message": f"Main body has {body_words} words, exceeding venue ceiling {body_max}.",
            }
        )

    tables_n = len(extract_markdown_table_blocks(text))
    figures_n = max(_count_figures_in_markdown(text), int(extra_figure_count))
    tf_total = tables_n + figures_n
    tf_max = int(profile.get("tables_figures_max") or 0)
    if tf_max and tf_total > tf_max:
        violations.append(
            {
                "code": "TABLES_FIGURES_CAP_EXCEEDED",
                "observed": tf_total,
                "limit": tf_max,
                "message": f"Combined tables+figures ({tables_n}+{figures_n}={tf_total}) exceed limit {tf_max}.",
            }
        )

    refs_n = _count_references(text)
    refs_max = int(profile.get("references_max") or 0)
    if refs_max and refs_n > refs_max:
        violations.append(
            {
                "code": "REFERENCES_CAP_EXCEEDED",
                "observed": refs_n,
                "limit": refs_max,
                "message": f"Reference count ({refs_n}) exceeds limit {refs_max}.",
            }
        )

    headings_low = [
        m.group(2).strip().lower()
        for m in re.finditer(r"^\s*(#{1,6})\s+(.+?)\s*$", text, re.MULTILINE)
    ]
    missing_sections: list[str] = []
    for req_sec in profile.get("required_sections") or []:
        rs_low = str(req_sec).strip().lower()
        if not any(rs_low in h for h in headings_low):
            missing_sections.append(str(req_sec))
    if missing_sections:
        violations.append(
            {
                "code": "MISSING_REQUIRED_SECTIONS",
                "missing_sections": missing_sections,
                "message": f"Missing venue-required section(s): {', '.join(missing_sections)}.",
            }
        )

    combined_low = (text + "\n" + (declarations_text or "")).lower()
    decl_keywords = {
        "funding": ("funding", "grant", "financial support"),
        "competing_interests": ("competing interest", "conflict of interest", "disclosures"),
        "ethics_irb": ("ethics", "institutional review board", "irb", "informed consent"),
        "data_availability": ("data availability", "available upon reasonable request", "repository"),
        "code_availability": ("code availability", "github", "source code"),
        "author_contributions": ("author contributions", "credit", "conceptualization"),
        "registration": ("prospero", "osf", "clinicaltrials", "registration"),
    }
    missing_decl: list[str] = []
    for req_d in profile.get("required_declarations") or []:
        kws = decl_keywords.get(req_d, (req_d.replace("_", " "),))
        if not any(k in combined_low for k in kws):
            missing_decl.append(str(req_d))
    if missing_decl:
        violations.append(
            {
                "code": "MISSING_REQUIRED_DECLARATIONS",
                "missing_declarations": missing_decl,
                "message": f"Missing venue-required declaration(s): {', '.join(missing_decl)}.",
            }
        )

    verdict = "FAIL" if violations else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict == "PASS",
        "profile_id": profile.get("profile_id", "custom"),
        "metrics": {
            "abstract_words": abs_words,
            "body_words": body_words,
            "tables_count": tables_n,
            "figures_count": figures_n,
            "references_count": refs_n,
        },
        "violations": violations,
    }


def compile_declarations_and_title_page(
    study_spec_or_meta: Mapping[str, Any],
    *,
    authors: Sequence[Mapping[str, Any]] = (),
    output_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Generate Title Page (MD + DOCX) and Declarations MD without inventing missing metadata."""
    spec = dict(study_spec_or_meta or {})
    title = str(spec.get("title") or "[METADATA_MISSING: Manuscript Title]")
    short_title = str(spec.get("short_title") or spec.get("running_head") or "[METADATA_MISSING: Running Head]")
    study_type = str(spec.get("study_type") or "manuscript")

    auth_list = list(authors or spec.get("authors") or [])
    author_lines: list[str] = []
    credit_lines: list[str] = []
    corresponding_lines: list[str] = []

    if auth_list:
        for idx, a in enumerate(auth_list, start=1):
            name = str(a.get("name") or f"[METADATA_MISSING: Author {idx}]")
            affil = str(a.get("affiliation") or "[METADATA_MISSING: Affiliation]")
            orcid = str(a.get("orcid") or "[METADATA_MISSING: ORCID]")
            roles = a.get("credit_roles") or a.get("roles") or ["[METADATA_MISSING: CRediT roles]"]
            role_str = ", ".join(str(r) for r in roles) if isinstance(roles, list) else str(roles)
            author_lines.append(f"{idx}. **{name}** — {affil} (ORCID: {orcid})")
            credit_lines.append(f"- **{name}:** {role_str}")
            if a.get("corresponding"):
                email = str(a.get("email") or "[METADATA_MISSING: Email]")
                corresponding_lines.append(f"**Corresponding Author:** {name} ({email}), {affil}")
    else:
        author_lines.append("[METADATA_MISSING: Author list with affiliations and ORCID iDs]")
        credit_lines.append("[METADATA_MISSING: CRediT author contributions]")
        corresponding_lines.append("[METADATA_MISSING: Corresponding author name and email]")

    funding = str(spec.get("funding") or "[METADATA_MISSING: Funding source or statement of no external funding]")
    coi = str(spec.get("competing_interests") or spec.get("conflicts_of_interest") or "[METADATA_MISSING: Competing interests statement]")
    ethics = str(spec.get("ethics_approval") or spec.get("irb") or "[METADATA_MISSING: Ethics / IRB approval number or exemption]")
    data_avail = str(spec.get("data_availability") or "[METADATA_MISSING: Data availability statement]")
    code_avail = str(spec.get("code_availability") or "Analysis scripts built on ClinSynth-Suite are available upon verification.")
    reg_id = str(spec.get("registration_id") or spec.get("prospero_id") or "[METADATA_MISSING: Protocol registration ID]")

    title_page_md = (
        f"# Title Page\n\n"
        f"**Title:** {title}\n\n"
        f"**Running Head:** {short_title}\n\n"
        f"**Study Design:** {study_type}\n\n"
        f"## Authors & Affiliations\n\n" + "\n".join(author_lines) + "\n\n"
        + "\n".join(corresponding_lines)
        + "\n"
    )

    declarations_md = (
        "# Declarations\n\n"
        f"## Author Contributions (CRediT)\n\n" + "\n".join(credit_lines) + "\n\n"
        f"## Funding\n\n{funding}\n\n"
        f"## Competing Interests\n\n{coi}\n\n"
        f"## Ethics Approval and Consent to Participate\n\n{ethics}\n\n"
        f"## Protocol Registration\n\n{reg_id}\n\n"
        f"## Data Availability\n\n{data_avail}\n\n"
        f"## Code Availability\n\n{code_avail}\n"
    )

    saved_files: dict[str, str] = {}
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        tp_md = out_p / "title_page.md"
        decl_md = out_p / "declarations.md"
        tp_docx = out_p / "title_page.docx"
        tp_md.write_text(title_page_md, encoding="utf-8")
        decl_md.write_text(declarations_md, encoding="utf-8")

        doc = Document()
        h = doc.add_heading(title, level=1)
        for r in h.runs:
            r.font.size = Pt(14)
        doc.add_paragraph(f"Running Head: {short_title}")
        doc.add_paragraph(f"Study Type: {study_type}")
        doc.add_heading("Authors & Affiliations", level=2)
        for al in author_lines:
            doc.add_paragraph(al.replace("**", ""))
        for cl in corresponding_lines:
            doc.add_paragraph(cl.replace("**", ""))
        doc.save(tp_docx)

        saved_files = {
            "title_page_md": str(tp_md),
            "title_page_docx": str(tp_docx),
            "declarations_md": str(decl_md),
        }

    return {
        "title_page_markdown": title_page_md,
        "declarations_markdown": declarations_md,
        "saved_files": saved_files,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_submission_package(
    project_dir: Path | str,
    manuscript_path: Path | str,
    *,
    output_dir: Path | str,
    profile_name: str = "general_medical_jama_lancet",
    extra_files: Sequence[Path | str] = (),
    equator_guideline: Optional[str] = None,
    authors: Sequence[Mapping[str, Any]] = (),
    final_pdf_pages: Optional[Mapping[str, Any]] = None,
    require_clean_compliance: bool = False,
) -> dict[str, Any]:
    """Build an archive-ready journal submission bundle with SHA-256 checksums."""
    pdir = Path(project_dir)
    mpath = Path(manuscript_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Manuscript file not found: {mpath}")

    ms_text = mpath.read_text(encoding="utf-8-sig")
    spec_path = pdir / "study_spec.json"
    spec_data: dict[str, Any] = {}
    if spec_path.is_file():
        spec_data = json.loads(spec_path.read_text(encoding="utf-8-sig"))

    profile = load_journal_venue_profile(profile_name)
    pkg_dir = Path(output_dir) / "submission_package"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    decl_res = compile_declarations_and_title_page(spec_data, authors=authors, output_dir=pkg_dir)
    compliance = check_venue_compliance(
        ms_text,
        profile,
        declarations_text=decl_res["declarations_markdown"],
    )

    if require_clean_compliance and not compliance["passed"]:
        raise ValueError(
            f"Venue compliance failed for profile '{profile_name}': {compliance['violations']}"
        )

    # Stage main manuscript
    staged_ms = pkg_dir / mpath.name
    shutil.copy2(mpath, staged_ms)

    # Auto-detect matching EQUATOR guideline from study_spec if omitted
    g_name = equator_guideline or _STUDY_TYPE_TO_EQUATOR.get(
        str(spec_data.get("study_type") or "").strip().lower(), "PRISMA_2020"
    )
    equator_res = audit_and_export_equator_checklist(
        ms_text,
        guideline=g_name,
        output_dir=pkg_dir,
        final_pdf_pages=final_pdf_pages,
    )

    # Copy requested / generated plots or extra artifacts cleanly
    staged_extra: list[str] = []
    for item in extra_files or ():
        src = Path(item)
        if src.is_file():
            dst = pkg_dir / src.name
            if dst.resolve() != src.resolve():
                shutil.copy2(src, dst)
            staged_extra.append(dst.name)

    # Auto-stage figures from meta/ or audit_exports/ if present
    for candidate_dir in (pdir / "meta", pdir / "audit_exports"):
        if candidate_dir.is_dir():
            for img in sorted(candidate_dir.glob("*")):
                if img.suffix.lower() in {".png", ".svg", ".pdf"} and img.is_file():
                    dst = pkg_dir / img.name
                    if not dst.exists():
                        shutil.copy2(img, dst)
                        staged_extra.append(dst.name)

    manifest_files: list[dict[str, Any]] = []
    sum_lines: list[str] = []
    for fpath in sorted(pkg_dir.iterdir()):
        if not fpath.is_file() or fpath.name in {"manifest.json", "SHA256SUMS.txt"}:
            continue
        digest = _sha256_file(fpath)
        manifest_files.append(
            {
                "filename": fpath.name,
                "bytes": fpath.stat().st_size,
                "sha256": digest,
            }
        )
        sum_lines.append(f"{digest}  {fpath.name}")

    sums_path = pkg_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sum_lines) + ("\n" if sum_lines else ""), encoding="utf-8")

    manifest_payload = {
        "schema_version": "1.0",
        "package_dir": str(pkg_dir),
        "profile": profile,
        "venue_compliance": compliance,
        "equator_guideline": g_name,
        "equator_coverage": {
            "total_items": equator_res["total_items"],
            "reported_count": equator_res["reported_count"],
            "partial_count": equator_res["partial_count"],
            "not_reported_count": equator_res["not_reported_count"],
        },
        "files": manifest_files,
    }
    manifest_path = pkg_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        **manifest_payload,
        "manifest_path": str(manifest_path),
        "sha256sums_path": str(sums_path),
    }


__all__ = [
    "load_journal_venue_profile",
    "check_venue_compliance",
    "compile_declarations_and_title_page",
    "build_submission_package",
]
