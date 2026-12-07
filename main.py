#!/usr/bin/env python3
"""
MedDraft_AI - Standalone Medical Research Writing Platform
CLI Entry Point & Pipeline Orchestrator
"""

import sys
import re
import json
import logging
from pathlib import Path
from typing import Any
import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add package root to sys.path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from meddraft_ai.core.config import get_config
from meddraft_ai.core.frozen_rewrite import safe_polish_markdown
from meddraft_ai.core.pipeline_conveyor import assemble_deterministic_review_sections
from meddraft_ai.core.study_router import StudyRouter
from meddraft_ai.core.thesis_state import ThesisStateManager, load_university_profile
from meddraft_ai.search.research_orchestrator import ResearchOrchestrator
from meddraft_ai.extraction.pdf_reader import PDFReader
from meddraft_ai.agents.specialists import (
    CoreWriterSpecialist,
    HumanizerSpecialist,
    ObservationalStatsWriterSpecialist,
    ProofReaderSpecialist,
    SystematicReviewDiscussionSpecialist,
)
from meddraft_ai.agents.medical_writer_agent import MedicalWriterAgent
from meddraft_ai.core.sr_discussion import (
    audit_discussion,
    check_numeric_fidelity,
    inventory_project,
    read_source_texts,
)
from meddraft_ai.validation.causal_linter import (
    export_causal_lint_report,
    lint_causal_language,
)
from meddraft_ai.validation.claim_ledger import audit_single_manuscript_cross_section_drift
from meddraft_ai.validation.claim_linter import (
    export_claim_lint_report,
    lint_claims,
)
from meddraft_ai.validation.document_forensics import (
    audit_inline_ranges_and_fractions,
    lint_provenance_and_timeline,
    scan_generic_placeholders,
)
from meddraft_ai.validation.manuscript_integrity import audit_manuscript_integrity
from meddraft_ai.validation.reference_validator import validate_references
from meddraft_ai.validation.universal_fidelity import (
    export_fidelity_report,
    verify_universal_fidelity,
)
from meddraft_ai.export.pandoc_converter import convert_markdown_to_docx

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Injected into the Discussion prompt for systematic reviews and meta-analyses.
# The full contract lives in meddraft_ai/prompts/systematic-review-discussion/;
# this directive names the non-negotiable gates so the draft is auditable.
SR_DISCUSSION_DIRECTIVE = (
    "\n\nApply the systematic-review-discussion skill to this Discussion.\n"
    "- Start by restating the complete workspace inventory and the Master Evidence Summary Table "
    "(included studies and every pooled outcome with estimate, 95% CI, p value, I2).\n"
    "- Discuss every primary outcome, secondary outcome, subgroup, sensitivity analysis, and safety "
    "or laboratory outcome. Group by domain if useful. Never omit a null or unfavourable result. "
    "Mark any outcome that was not pooled as NOT_POOLED or NOT_REPORTED.\n"
    "- Block order: principal findings, time-course efficacy and mechanism, target attainment, "
    "comparison with prior reviews and landmark trials, safety and laboratory profile, clinical "
    "implications and guideline alignment, strengths and limitations, future research, conclusions.\n"
    "- For every outcome domain use Restate, Compare, Interpret. Explain discrepancies by population, "
    "intervention or comparator, methodology, or power and measurement.\n"
    "- Interpret I2 with tau2 and the prediction interval where available. Do not recite heterogeneity "
    "without explaining what it means for applicability.\n"
    "- Calibrate every certainty claim to GRADE: high shows, moderate likely, low may, very low very "
    "uncertain. State explicitly if GRADE was not performed.\n"
    "- Split limitations into study-level and review-level, each as State, Impact, Mitigate. "
    "No apologetic wording.\n"
    "- Make future research specific: population, intervention and comparator, design, outcome, "
    "duration. Never write that more research is needed.\n"
    "- Prose: zero em dashes, no banned AI vocabulary, no study-by-study laundry lists. Cite in the "
    "requested style and never invent, round, or transpose a number."
)

def load_project_context(project_path: Path) -> str:
    """Read project Markdown sources for source-grounded drafting."""
    context_parts = []
    for source_file in sorted(project_path.rglob("*.md")):
        try:
            content = source_file.read_text(encoding="utf-8")
        except OSError as err:
            logging.warning("Could not read project file %s: %s", source_file, err)
            continue
        context_parts.append(f"\n--- PROJECT FILE: {source_file.name} ---\n{content}")
    return "".join(context_parts)


def load_tabular_evidence(project_path: Path, max_chars: int = 60000) -> str:
    """Read CSV/TSV/JSON evidence files (pooled tables) for SR/MA drafting.

    Markdown is already covered by ``load_project_context``. Meta-analysis
    folders commonly store pooled estimates as CSV or JSON, so those formats
    must be visible to the Discussion writer instead of being silently ignored.
    """
    parts: list[str] = []
    budget = max_chars
    for source_file in sorted(project_path.rglob("*")):
        if not source_file.is_file():
            continue
        if source_file.suffix.lower() not in {".csv", ".tsv", ".json"}:
            continue
        if budget <= 0:
            break
        try:
            content = source_file.read_text(encoding="utf-8", errors="replace")
        except OSError as err:
            logging.warning("Could not read data file %s: %s", source_file, err)
            continue
        snippet = content[: min(len(content), budget, 15000)]
        try:
            label = source_file.relative_to(project_path)
        except ValueError:
            label = source_file
        parts.append(f"\n--- DATA FILE: {label} ---\n{snippet}")
        budget -= len(snippet)
    return "".join(parts)


def collect_draft_dois(draft: str) -> set[str]:
    """Return every DOI-shaped token in the draft, punctuation stripped."""
    from meddraft_ai.extraction.citation_tracker import (
        DOI_PATTERN,
        strip_doi_punctuation,
    )
    return {
        doi
        for match in re.finditer(DOI_PATTERN, draft)
        if (doi := strip_doi_punctuation(match.group(0)))
    }


def _unverified_dois(draft: str, citations: list[dict]) -> list[str]:
    """DOIs cited in the draft that no API confirmed."""
    verified = {str(c.get("doi", "")).lower() for c in citations if c.get("doi")}
    return sorted(doi for doi in collect_draft_dois(draft) if doi.lower() not in verified)


def _write_reference_report(report_path: Path, citations: list[dict], unverified: list[str]) -> None:
    report_path.write_text(
        json.dumps(
            {
                "verified": citations,
                "unverified_dois": unverified,
                "note": (
                    "Unverified DOIs may be hallucinated or may have failed "
                    "live API validation; confirm before submission."
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def verify_and_report_references(draft: str, report_path: Path) -> tuple[int, list[str]]:
    """Validate draft references live and persist an auditable report.

    Returns the number of verified references and the DOIs present in the draft
    that no API could confirm. Unverified DOIs are *flagged*, never silently
    removed: a network outage and a hallucinated DOI look identical at this
    layer, so the author decides.
    """
    citations = validate_references(draft)
    unverified = _unverified_dois(draft, citations)
    _write_reference_report(report_path, citations, unverified)
    return len(citations), unverified


def run_post_draft_quality_gates(
    draft_text: str,
    *,
    study_router: StudyRouter,
    out_path: Path,
    project_path: Path | None = None,
    stats_json: dict | None = None,
    phase_label: str = "Phase 6: Universal Quality Gates",
) -> dict:
    """Execute Stage 5 quality gates (numeric fidelity, causal lint, live DOI/PMID).

    Called either after proofreading (when ``--humanize`` is off) or strictly AFTER
    ``HumanizerSpecialist.humanize()`` (when ``--humanize`` is on).
    """
    console.print(f"\n[bold blue]{phase_label}[/bold blue]")

    fidelity_report = None
    fidelity_passed = True
    if (project_path and project_path.is_dir()) or stats_json is not None:
        fidelity_report = verify_universal_fidelity(
            draft_text,
            project_dir=project_path,
            study_type=study_router.spec.study_type,
            stats_json=stats_json,
            exclude_paths=[out_path],
        )
        export_fidelity_report(fidelity_report, out_path / "universal_fidelity_report.json")
        fidelity_passed = fidelity_report.passed
        console.print(
            f"  Universal fidelity ({study_router.spec.study_type}): "
            f"{'[green]PASS[/green]' if fidelity_passed else '[red]FAIL[/red]'} "
            f"(unmatched={len(fidelity_report.unmatched_tokens)}, "
            f"key_fact={len(fidelity_report.key_fact_violations)}, "
            f"ref_flips={len(fidelity_report.reference_flips)})"
        )

    causal_report = None
    causal_passed = True
    if study_router.requires_causal_lint():
        causal_report = lint_causal_language(
            draft_text,
            study_type=study_router.spec.study_type,
            audit_dir=out_path,
        )
        if project_path and project_path.is_dir() and (project_path / "audit_exports").is_dir():
            export_causal_lint_report(causal_report, project_path / "audit_exports")
        causal_passed = causal_report.passed
        console.print(
            f"  Causal-language lint: "
            f"{'[green]PASS[/green]' if causal_passed else '[red]FAIL[/red]'} "
            f"(violations={len(causal_report.violations)}, "
            f"skipped_safe={causal_report.skipped_safe_contexts})"
        )

    reference_report = out_path / "reference_verification_report.json"
    verified_count, unverified_dois = verify_and_report_references(draft_text, reference_report)
    console.print(
        f"  Live references: [green]{verified_count}[/green] verified"
        + (f", [bold red]{len(unverified_dois)} unverified DOI(s)[/bold red]" if unverified_dois else "")
    )
    if unverified_dois:
        for doi in unverified_dois[:10]:
            console.print(f"    [red]• {doi}[/red]")

    claim_lint_report = lint_claims(draft_text, audit_dir=out_path)
    if project_path and project_path.is_dir() and (project_path / "audit_exports").is_dir():
        export_claim_lint_report(claim_lint_report, project_path / "audit_exports")
    console.print(
        f"  Claim/wording lint: {claim_lint_report.verdict} "
        f"(violations={len(claim_lint_report.violations)})"
    )

    integrity_report = audit_manuscript_integrity(
        draft_text,
        check_order_of_appearance=True,
        check_clusters=True,
        check_placeholders=True,
    )
    (out_path / "manuscript_integrity_report.json").write_text(
        json.dumps(integrity_report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    console.print(
        f"  Manuscript integrity: {integrity_report.verdict} "
        f"(findings={len(integrity_report.findings)}, vacuous={integrity_report.vacuous_checks})"
    )

    cross_drift = audit_single_manuscript_cross_section_drift(draft_text)
    (out_path / "cross_section_drift_report.json").write_text(
        json.dumps(cross_drift.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    inline_math = audit_inline_ranges_and_fractions(draft_text)
    (out_path / "inline_math_report.json").write_text(
        json.dumps(inline_math, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    placeholder_scan = scan_generic_placeholders(draft_text)
    (out_path / "placeholder_scan_report.json").write_text(
        json.dumps(placeholder_scan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    provenance_lint = lint_provenance_and_timeline(draft_text)
    (out_path / "provenance_lint_report.json").write_text(
        json.dumps(provenance_lint, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    inspect_sr_gate: dict[str, Any] = {"verdict": "VACUOUS", "quarantined_studies": []}
    if project_path and (project_path / "meta" / "inspect_sr_results.json").is_file():
        try:
            ins_raw = json.loads(
                (project_path / "meta" / "inspect_sr_results.json").read_text(encoding="utf-8-sig")
            )
            q_ids = [
                r.get("study_id")
                for r in (ins_raw.get("results") or [])
                if isinstance(r, dict) and r.get("status") == "QUARANTINE"
            ]
            inspect_sr_gate = {
                "verdict": "PASS",
                "quarantined_count": len(q_ids),
                "quarantined_studies": q_ids,
            }
        except Exception:
            inspect_sr_gate = {"verdict": "VACUOUS", "quarantined_studies": []}

    passed = bool(
        fidelity_passed
        and causal_passed
        and not unverified_dois
        and claim_lint_report.verdict != "FAIL"
        and integrity_report.verdict != "FAIL"
        and cross_drift.verdict != "FAIL"
        and inline_math.get("verdict") != "FAIL"
        and placeholder_scan.get("verdict") != "FAIL"
    )
    summary = {
        "phase": phase_label,
        "study_type": study_router.spec.study_type,
        "passed": passed,
        "fidelity_passed": fidelity_passed,
        "fidelity_verdict": fidelity_report.verdict if fidelity_report else "VACUOUS",
        "causal_passed": causal_passed,
        "causal_verdict": causal_report.verdict if causal_report else "VACUOUS",
        "claim_lint_verdict": claim_lint_report.verdict,
        "claim_lint_violations": len(claim_lint_report.violations),
        "manuscript_integrity_verdict": integrity_report.verdict,
        "manuscript_integrity_findings": len(integrity_report.findings),
        "cross_section_drift_verdict": cross_drift.verdict,
        "cross_section_drift_findings": len(cross_drift.findings),
        "inline_math_verdict": inline_math.get("verdict", "VACUOUS"),
        "inline_math_findings": len(inline_math.get("findings", [])),
        "placeholder_scan_verdict": placeholder_scan.get("verdict", "VACUOUS"),
        "placeholder_scan_count": int(placeholder_scan.get("count", 0)),
        "provenance_lint_verdict": provenance_lint.get("verdict", "VACUOUS"),
        "inspect_sr_gate": inspect_sr_gate,
        "verified_references_count": verified_count,
        "unverified_dois": unverified_dois,
        "unverified_dois_count": len(unverified_dois),
        "fidelity_unmatched_count": len(fidelity_report.unmatched_tokens) if fidelity_report else 0,
        "fidelity_key_fact_violations": len(fidelity_report.key_fact_violations) if fidelity_report else 0,
        "fidelity_reference_flips": len(fidelity_report.reference_flips) if fidelity_report else 0,
        "causal_violations_count": len(causal_report.violations) if causal_report else 0,
    }
    (out_path / "quality_gate_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


@click.command()
@click.option("--topic", default="", help="The medical topic or research question to write about.")
@click.option("--type", "manuscript_type", default="manuscript", type=click.Choice([
    "manuscript", "thesis", "dissertation", "systematic-review", "umbrella-review",
    "narrative-review", "scoping-review", "cross-sectional", "meta-analysis",
    "protocol", "grant-proposal", "clinical-report"
]), help="Type of document to generate.")
@click.option("--sections", default="all", help="Comma-separated list of sections to generate, or 'all'.")
@click.option("--chapter", default=None, help="Draft and checkpoint a single thesis chapter into thesis_state.json.")
@click.option("--humanize", is_flag=True, default=False, help="Enable on-demand humanization pass (neutral humanizer_general.md by default unless overridden in study_spec.json).")
@click.option("--strict-gates", is_flag=True, default=False, help="Fail with exit code 1 if Stage 5 post-humanization quality gates report violations.")
@click.option("--rollback-on-drift", is_flag=True, default=False, help="Roll back ProofReader/Humanizer rewrites if biomedical entities, P-values, or tables drift.")
@click.option("--assemble-imrad", is_flag=True, default=False, help="Deterministically assemble grounded IMRAD sections from project meta/ JSON artifacts instead of LLM generation.")
@click.option("--search-depth", default=10, type=int, help="Number of studies per database to retrieve.")
@click.option("--citation-style", default="Harvard", type=click.Choice(["Harvard", "Vancouver"]), help="Citation style.")
@click.option("--output-dir", default="./outputs", help="Output directory path.")
@click.option("--output-format", default="both", type=click.Choice(["md", "docx", "both"]), help="Output file format.")
@click.option("--data-file", default=None, help="Path to pre-computed stats JSON or raw dataset.")
@click.option("--pdf-input", default=None, help="Path to reference PDF file(s) for extraction.")
@click.option("--parse-pdf", default=None, help="Extract structured zero-hallucination study JSON from PDF.")
@click.option("--out", default=None, help="Output JSON path for --parse-pdf extraction.")
@click.option("--annotated-pdf", default=None, help="Output highlighted PDF path for --parse-pdf.")
@click.option("--no-ocr", is_flag=True, default=False, help="Disable OCR recovery for scanned pages.")
@click.option("--ocr-lang", default=None, help="OCR language (e.g. eng).")
@click.option("--no-figures", is_flag=True, default=False, help="Disable figure extraction pass.")
@click.option("--reuse-extraction", is_flag=True, default=False, help="Reuse existing extraction if JSON exists.")
@click.option("--coverage", "coverage_path", default=None, help="Output path for coverage.json.")
@click.option("--strict-coverage", is_flag=True, default=False, help="Fail if any section or content page is missing.")
@click.option("--project-dir", default=None, help="Directory containing protocol, study_spec.json, results, and discussion notes.")
@click.option("--sr-require", multiple=True, help="Outcome label that the SR/MA Discussion audit must find (repeatable).")
@click.option("--provider", default=None, type=click.Choice(["dual", "simple"]), help="LLM provider mode.")
@click.option("--verbose", is_flag=True, default=False, help="Enable verbose log output.")
def main(
    topic: str,
    manuscript_type: str,
    sections: str,
    chapter: str,
    humanize: bool,
    strict_gates: bool,
    rollback_on_drift: bool,
    assemble_imrad: bool,
    search_depth: int,
    citation_style: str,
    output_dir: str,
    output_format: str,
    data_file: str,
    pdf_input: str,
    parse_pdf: str,
    out: str,
    annotated_pdf: str,
    no_ocr: bool,
    ocr_lang: str,
    no_figures: bool,
    reuse_extraction: bool,
    coverage_path: str,
    strict_coverage: bool,
    project_dir: str,
    sr_require: tuple,
    provider: str,
    verbose: bool
):
    """
    ClinSynth-Suite (derived from MedDraft_AI): Local-First Medical Research & Evidence-Synthesis Platform.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = get_config()
    if provider:
        config.LLM_PROVIDER = provider

    # Standalone zero-hallucination study extraction workflow
    if parse_pdf:
        target_pdf = Path(parse_pdf)
        if not target_pdf.exists():
            console.print(f"[red]Error: PDF not found: {target_pdf}[/red]")
            return

        json_out = Path(out) if out else (out_path / f"{target_pdf.stem}_extraction.json")
        if reuse_extraction and json_out.exists():
            console.print(f"[green]Reusing existing extraction: {json_out}[/green]")
            return

        console.print(Panel.fit(
            f"[bold cyan]ClinSynth-Suite — Zero-Hallucination Study Extractor[/bold cyan]\n"
            f"Target PDF: [yellow]{target_pdf.name}[/yellow]",
            border_style="cyan"
        ))

        if no_ocr:
            config.OCR_ENABLED = False
        if ocr_lang:
            config.OCR_LANG = ocr_lang
        if no_figures:
            config.FIGURE_EXTRACTION_ENABLED = False
            config.FIGURE_OCR_ENABLED = False

        from meddraft_ai.extraction import (
            ExtractionEngine,
            SemanticDocumentChunker,
            GroundingVerifier,
            StudyExtractor,
            PDFAnnotator,
        )
        from meddraft_ai.core.llm_client import LLMClient

        llm = LLMClient(default_stage="extraction")
        engine = ExtractionEngine(target_pdf, output_dir=out_path)
        extraction_result = engine.process_pdf_full()
        bundle = extraction_result["bundle"]
        evidence = bundle.evidence

        chunker = SemanticDocumentChunker()
        chunks = chunker.chunk_bundle(bundle)

        annotator = None
        try:
            annotator = PDFAnnotator(target_pdf)
        except Exception as exc:
            console.print(f"[yellow]PDFAnnotator notice: {exc}[/yellow]")

        verifier = GroundingVerifier(
            page_texts=bundle.page_texts,
            tables_json=chunks.get("tables", []),
            pdf_annotator=annotator,
            evidence=evidence,
        )
        extractor = StudyExtractor(
            llm_structured_callable=llm.query_structured,
            verifier=verifier,
            max_retries=2,
        )

        study_doi = extraction_result.get("metadata", {}).get("doi")
        study_pmid = extraction_result.get("metadata", {}).get("pmid")

        study_data = extractor.extract_all(
            study_id=target_pdf.stem,
            semantic_chunks=chunks,
            metadata_doi=study_doi,
            metadata_pmid=study_pmid,
        )

        json_out.write_text(study_data.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[bold green]✨ Auditable study extraction saved to: {json_out}[/bold green]")

        # Coverage manifest
        from meddraft_ai.extraction.coverage import CoverageAuditor
        cov_manifest = CoverageAuditor.audit(
            evidence_index=evidence,
            semantic_chunks=chunks,
            study_schema=study_data,
            pass_budgets=extractor.pass_budgets,
            header_fallbacks=chunker.header_fallbacks,
        )
        cov_out = Path(coverage_path) if coverage_path else (out_path / f"{target_pdf.stem}_coverage.json")
        cov_manifest.save(cov_out)
        console.print(f"[bold green]✨ Coverage manifest saved to: {cov_out}[/bold green]")

        # One-screen coverage summary table
        from rich.table import Table
        summary_tbl = Table(title=f"Extraction Coverage Summary: {target_pdf.name}", show_header=True)
        summary_tbl.add_column("Metric", style="cyan")
        summary_tbl.add_column("Count / Status", style="green")

        summary_tbl.add_row("Total Pages", str(cov_manifest.pages_total))
        summary_tbl.add_row("Pages with Text", str(cov_manifest.pages_with_text))
        summary_tbl.add_row("Pages OCR'd", str(len(cov_manifest.pages_ocr)))
        summary_tbl.add_row("Tables Found", str(cov_manifest.tables.get("found", 0)))
        summary_tbl.add_row("Figures Exported", str(cov_manifest.figures.get("exported", 0)))
        summary_tbl.add_row("Reported Fields", str(cov_manifest.verification.get("reported", 0)))
        summary_tbl.add_row("Downgraded Fields", str(cov_manifest.verification.get("downgraded", 0)))
        summary_tbl.add_row("Extraction Warnings", str(len(study_data.extraction_warnings)))
        console.print(summary_tbl)

        if strict_coverage and cov_manifest.warnings:
            console.print(f"[bold red]Strict coverage failure: {cov_manifest.warnings}[/bold red]")
            sys.exit(1)

        # Write all accumulated verified sentence highlights in a single batch pass
        if annotator and verifier.verified_quotes:
            annotated_out = Path(annotated_pdf) if annotated_pdf else (out_path / f"{target_pdf.stem}_annotated.pdf")
            saved_annotated = verifier.save_annotated_pdf(annotated_out)
            if saved_annotated:
                console.print(f"[bold green]✨ Highlighted proof PDF saved to: {saved_annotated}[/bold green]")

        return

    # Use the PDF's parent as the project directory when available. This keeps
    # the documented PDF command useful even when the source PDF is accompanied
    # by extracted Markdown files rather than being present locally.
    project_path = Path(project_dir) if project_dir else None
    if project_path is None and pdf_input:
        candidate = Path(pdf_input).parent
        if candidate.exists():
            project_path = candidate

    fallback_type = (
        "narrative" if manuscript_type in ("protocol", "grant-proposal") else manuscript_type
    )
    study_router = StudyRouter.from_project_dir(project_path, fallback_type=fallback_type)
    if study_router.spec.extraction_model:
        config.EXTRACTION_MODEL = study_router.spec.extraction_model
    if study_router.spec.writing_model:
        config.WRITING_MODEL = study_router.spec.writing_model

    if not topic:
        topic = study_router.spec.title or click.prompt("Research topic/question")

    console.print(Panel.fit(
        f"[bold cyan]ClinSynth-Suite — Automated Medical Research & Evidence-Synthesis Platform[/bold cyan]\n"
        f"Topic: [yellow]{topic}[/yellow] | Study: [green]{study_router.spec.study_type}[/green] "
        f"({study_router.spec.reporting_guideline}) | Humanize: [magenta]{humanize} ({study_router.spec.humanizer_profile})[/magenta]",
        border_style="cyan"
    ))

    evidence_summary = ""
    sr_mode = (
        study_router.spec.study_type in ("systematic", "umbrella")
        and study_router.is_skill_allowed("systematic-review-discussion")
    )

    project_context = ""
    evidence_manifest = ""
    tabular_evidence = ""
    if project_path and project_path.is_dir():
        project_context = load_project_context(project_path)
        source_count = len(list(project_path.rglob("*.md")))
        console.print(f"  Loaded [green]{source_count}[/] project Markdown file(s) from [green]{project_path}[/]")

        # Step 0 of the SR/MA Discussion skill: prove the whole workspace was
        # inspected, and expose CSV/JSON pooled tables that Markdown loading misses.
        if sr_mode:
            inventory = inventory_project([project_path])
            evidence_manifest = inventory.to_markdown()[:8000]
            tabular_evidence = load_tabular_evidence(project_path)
            console.print(
                f"  SR/MA evidence inventory: [green]{len(inventory.files)}[/] file(s) "
                f"across {len(inventory.categories)} categories."
            )

    if chapter:
        section_list = [chapter]
    elif sections == "all" and study_router.spec.study_type in ("thesis", "systematic", "umbrella") and project_context:
        # These document types are source-grounded: never regenerate protocol
        # or Results text from memory when the authoritative files are present.
        section_list = ["Discussion", "References"]
    elif sections == "all":
        section_list = [
            "Title and Abstract", "Introduction", "Literature Review",
            "Methodology", "Results", "Discussion", "Conclusion & Future Work"
        ]
    else:
        section_list = [s.strip() for s in sections.split(",") if s.strip()]

    thesis_state_mgr: ThesisStateManager | None = None
    if chapter or study_router.spec.study_type == "thesis":
        thesis_root = project_path if (project_path and project_path.is_dir()) else out_path
        thesis_state_mgr = ThesisStateManager(
            thesis_root,
            thesis_title=study_router.spec.title or topic,
        )

    allowed_search_secs, locked_search_secs = study_router.partition_sections_for_search(section_list)
    if locked_search_secs:
        console.print(
            f"  [yellow]Section-Level Search Lock active for {study_router.spec.study_type}: "
            f"web search hard-locked OFF for {', '.join(locked_search_secs)}[/yellow]"
        )

    # --- Step 1: Deep Literature Search (subject to Section-Level Search Lock) ---
    if allowed_search_secs and not (assemble_imrad and project_path and project_path.is_dir()):
        console.print("\n[bold blue]Phase 1: Multi-Stage Literature Search[/bold blue]")
        orchestrator = ResearchOrchestrator()
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
            progress.add_task("Querying PubMed, ScienceDirect, Scholar, CrossRef...", total=None)
            papers = orchestrator.deep_search(topic, limit=search_depth)

        console.print(f"  Found and deduplicated [green]{len(papers)}[/green] relevant studies.")

        evidence_parts = []
        for idx, p in enumerate(papers[:5], start=1):
            evidence_parts.append(f"{idx}. {p.get('title')} ({p.get('year')}) - {p.get('journal')} [DOI: {p.get('doi')}]")
        evidence_summary = "\n".join(evidence_parts)

        # --- Step 1b: Automatic ClinicalTrials.gov enrichment ---
        try:
            from meddraft_ai.search.clinicaltrials import should_include_trials
            if should_include_trials(topic):
                trials = orchestrator.search_trials(query=topic, limit=5)
                console.print(f"  Found [green]{len(trials)}[/green] registered trial(s) on ClinicalTrials.gov.")
                for t in trials:
                    evidence_parts.append(
                        f"T. {t.get('title')} [{t.get('phase')}; {t.get('status')}] "
                        f"NCT: {t.get('nct_id')} {t.get('url')}"
                    )
                evidence_summary = "\n".join(evidence_parts)
            else:
                console.print("  No clinical-trial signals in topic; skipping ClinicalTrials.gov lookup.")
        except Exception as exc:
            console.print(f"  [yellow]ClinicalTrials.gov lookup skipped: {exc}[/yellow]")
    else:
        console.print(
            "\n[bold yellow]Phase 1: Literature Search Skipped (Hard-locked OFF for requested structured sections)[/bold yellow]"
        )

    # --- Step 2: PDF Ingestion (if provided) ---
    if pdf_input and Path(pdf_input).exists():
        console.print("\n[bold blue]Phase 2: Extracting Text & Metadata from PDF Input[/bold blue]")
        reader = PDFReader(pdf_input)
        pdf_text = reader.read_text()
        evidence_summary += f"\n\nPDF INPUT TEXT:\n{pdf_text[:25000]}"
        console.print(f"  Extracted text from [green]{Path(pdf_input).name}[/green]")

        # --- Step 2b: Automatic secondary/nested citation tracing ---
        try:
            from meddraft_ai.extraction.secondary_citation import (
                SecondaryCitationExtractor,
            )
            if SecondaryCitationExtractor.should_trigger(pdf_text):
                traced = SecondaryCitationExtractor.extract(
                    pdf_text,
                    container_meta=reader.extract_metadata(),
                    citation_style=citation_style,
                    max_claims=5,
                )
                console.print(
                    f"  Traced [green]{len(traced)}[/green] secondary citation(s) "
                    f"to root sources (dual attribution)."
                )
                for item in traced:
                    evidence_summary += (
                        f"\n\nSECONDARY CITATION: {item.in_text_attribution()}\n"
                        f"Claim: {item.claim[:400]}\n"
                        f"Root: {', '.join(item.root.authors) or '?'} — "
                        f"{item.root.title or '?'} "
                        f"({item.root.year or 'n.d.'})"
                        f"{' DOI:' + item.root.doi if item.root.doi else ''}"
                    )
            else:
                console.print("  No secondary/nested citation markers detected; skipping dual tracing.")
        except Exception as exc:
            console.print(f"  [yellow]Secondary citation tracing skipped: {exc}[/yellow]")

    # --- Step 3: Statistical Results Reporting (if data file provided) ---
    stats_narrative = ""
    stats_json = None
    if data_file and Path(data_file).exists():
        console.print("\n[bold blue]Phase 3: APA Statistical Results Drafting[/bold blue]")
        try:
            with open(data_file, "r", encoding="utf-8") as f:
                stats_json = json.load(f)
            if isinstance(stats_json, dict) and (
                study_router.spec.study_type == "cross-sectional"
                or "table1" in stats_json
                or "regressions" in stats_json
            ):
                obs_writer = ObservationalStatsWriterSpecialist(study_router=study_router)
                meta_dir = (project_path / "meta") if (project_path and project_path.is_dir()) else None
                obs_res = obs_writer.draft_results(stats_json, study_description=topic, meta_dir=meta_dir)
                if obs_res["passed"] and obs_res["narrative"]:
                    stats_narrative = f"{obs_res['tables_markdown']}\n\n{obs_res['narrative']}".strip()
                    console.print("  Generated pre-validated observational Table 1 & regression Results narrative.")
                elif not obs_res["validation"].get("passed", True):
                    console.print("  [red]⚠ Observational stats JSON failed validation; skipping prose generation.[/red]")
                elif obs_res["narrative"]:
                    stats_narrative = f"{obs_res['tables_markdown']}\n\n{obs_res['narrative']}".strip()
                    console.print("  [yellow]⚠ Observational narrative had suspected reference flips.[/yellow]")
            else:
                writer = MedicalWriterAgent()
                stats_narrative = writer.write_report(stats_json, topic)
                console.print("  Generated APA 7th statistical Results narrative.")
        except Exception as e:
            console.print(f"  ⚠️ Could not process data file: {e}")

    # --- Step 4: Core Manuscript Drafting (or Deterministic IMRAD Assembly) ---
    if assemble_imrad and project_path and project_path.is_dir():
        console.print("\n[bold blue]Phase 4: Deterministic IMRAD Assembly from Verified meta/ Artifacts[/bold blue]")
        assembled = assemble_deterministic_review_sections(project_path, title=topic or "Systematic Review and Meta-Analysis")
        full_draft = assembled["markdown"]
        discussion_text = assembled["sections"].get("Discussion", "")
        console.print(
            f"  Assembled deterministic IMRAD draft using {len(assembled['artifacts_used'])} meta/ artifact(s)."
        )
    else:
        console.print("\n[bold blue]Phase 4: Sequential IMRAD Manuscript Drafting[/bold blue]")
        writer_agent = (
            SystematicReviewDiscussionSpecialist(study_router=study_router)
            if sr_mode
            else CoreWriterSpecialist(study_router=study_router)
        )
        thesis_profile = (
            load_university_profile(project_dir=project_path)
            if thesis_state_mgr is not None
            else None
        )

        manuscript_draft_parts = [f"# {topic.title()}\n"]
        discussion_text = ""

        for sec in section_list:
            console.print(f"  Drafting section: [yellow]{sec}[/yellow]...")
            if sec.lower() == "results" and stats_narrative:
                sec_text = stats_narrative
                manuscript_draft_parts.append(f"## {sec}\n\n{sec_text}\n")
            else:
                sec_evidence = (
                    f"Synthesize the following verified literature evidence:\n{evidence_summary}\n"
                    if study_router.is_web_search_allowed(sec)
                    else "Section-Level Search Lock active: draft strictly from local project/data evidence without external search results.\n"
                )
                thesis_ctx_parts: list[str] = []
                if thesis_profile is not None:
                    thesis_ctx_parts.append(thesis_profile.render_prompt_context(chapter or sec))
                if thesis_state_mgr is not None:
                    thesis_ctx_parts.append(thesis_state_mgr.to_prompt_context())
                thesis_ctx = ("\n" + "\n\n".join(thesis_ctx_parts) + "\n") if thesis_ctx_parts else ""
                prompt = (
                    f"Draft the '{sec}' section for a medical {study_router.spec.study_type} "
                    f"({study_router.spec.reporting_guideline}) on the topic: '{topic}'.\n"
                    f"Use citation style: {citation_style}.\n"
                    "Use the project files below as the authoritative source for study design, results, notes, and supplied references. "
                    "Do not invent data, references, or missing protocol details. For Discussion, answer the research question first, "
                    "compare agreeing and conflicting studies, address heterogeneity and limitations, and use the exact required ending "
                    "headers: ## Summary, ## Summary of results, ## Conclusions, ## Limitations, ## Recommendations, ## References.\n"
                    f"{sec_evidence}"
                    f"{thesis_ctx}"
                    f"PROJECT MATERIALS:\n{project_context}"
                )
                if sr_mode:
                    prompt += SR_DISCUSSION_DIRECTIVE
                    if evidence_manifest:
                        prompt += f"\n\nWORKSPACE EVIDENCE INVENTORY (Step 0 proof):\n{evidence_manifest}"
                    if tabular_evidence:
                        prompt += f"\n\nPOOLED / TABULAR EVIDENCE FILES:\n{tabular_evidence}"

                if sr_mode and sec.lower() == "discussion":
                    sec_text = writer_agent.draft(prompt)
                    discussion_text = sec_text
                else:
                    sec_text = writer_agent.execute(prompt)
                manuscript_draft_parts.append(f"## {sec}\n\n{sec_text}\n")

            if thesis_state_mgr is not None and chapter:
                consistency_warnings = thesis_state_mgr.check_consistency(sec, sec_text)
                for warn in consistency_warnings:
                    console.print(f"  [yellow]Thesis consistency warning: {warn}[/yellow]")

        full_draft = "\n".join(manuscript_draft_parts)

    # --- Step 4b: SR/MA Discussion quality gate (deterministic) ---
    sr_audit = None
    fidelity = None
    if sr_mode and discussion_text:
        console.print("\n[bold blue]Phase 4b: Systematic-Review Discussion Quality Gate[/bold blue]")
        sr_audit = audit_discussion(
            discussion_text,
            required_outcomes=list(sr_require) or None,
        )
        (out_path / "sr_discussion_audit.json").write_text(
            json.dumps(sr_audit.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(
            f"  Words: {sr_audit.word_count} | Errors: [red]{len(sr_audit.errors)}[/] | "
            f"Warnings: [yellow]{len(sr_audit.warnings)}[/]"
        )
        for finding in sr_audit.errors[:10]:
            console.print(f"    [red]• {finding.code}: {finding.message}[/red]")
        for finding in sr_audit.warnings[:6]:
            console.print(f"    [yellow]• {finding.code}: {finding.message}[/yellow]")

        if project_path and project_path.is_dir():
            source_texts = read_source_texts([project_path])
            fidelity = check_numeric_fidelity(discussion_text, source_texts)
            (out_path / "sr_discussion_fidelity.json").write_text(
                json.dumps(fidelity.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            console.print(
                f"  Numeric fidelity: {len(fidelity.matched)} matched, "
                f"[yellow]{len(fidelity.unmatched)}[/] token(s) not found in the evidence files."
            )

    # --- Step 5: Proofreading & Scientific Prose Audit ---
    console.print("\n[bold blue]Phase 5: Scientific Prose Audit (5-Pass SciWrite)[/bold blue]")
    proofreader = ProofReaderSpecialist(study_router=study_router)
    sr_gate_suffix = ""
    if sr_audit and sr_audit.errors:
        gate_lines = "\n".join(
            f"- {finding.code}: {finding.message}" for finding in sr_audit.errors
        )
        sr_gate_suffix = (
            "\n\nThis is a systematic-review Discussion. Resolve these skill-gate errors "
            "without changing any number, statistic, or citation, and without adding new claims:\n"
            f"{gate_lines}"
        )

    def _proofread_with_prompt(frozen_text: str) -> str:
        prompt_txt = (
            "Audit and polish this manuscript draft for active voice, clarity, and "
            f"keyword consistency:\n\n{frozen_text}{sr_gate_suffix}"
        )
        return proofreader.execute(prompt_txt)

    proof_polish = safe_polish_markdown(
        full_draft,
        _proofread_with_prompt,
        rollback_on_drift=rollback_on_drift,
    )
    full_draft = proof_polish["final_text"]
    (out_path / "polish_proofreader_report.json").write_text(
        json.dumps(proof_polish, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    if proof_polish["rolled_back"]:
        console.print(f"  [yellow]⚠ Proofreader rolled back due to drift: {proof_polish['rollback_reason']}[/yellow]")

    # --- Step 6 & 7: On-Demand Humanization + Hard Post-Humanization Quality Gate ---
    # Stage 5 verification (universal numeric fidelity + causal lint + live DOI/PMID
    # re-validation) always executes on the FINAL text — strictly AFTER --humanize
    # when humanization is enabled.
    if humanize:
        console.print(
            f"\n[bold blue]Phase 7: On-Demand Humanization Pass ({study_router.spec.humanizer_profile})[/bold blue]"
        )
        humanizer = HumanizerSpecialist(study_router=study_router)
        hum_polish = safe_polish_markdown(
            full_draft,
            humanizer.humanize,
            rollback_on_drift=rollback_on_drift,
        )
        full_draft = hum_polish["final_text"]
        (out_path / "polish_humanizer_report.json").write_text(
            json.dumps(hum_polish, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        if hum_polish["rolled_back"]:
            console.print(f"  [yellow]⚠ Humanizer rolled back due to drift: {hum_polish['rollback_reason']}[/yellow]")
        gate_result = run_post_draft_quality_gates(
            full_draft,
            study_router=study_router,
            out_path=out_path,
            project_path=project_path,
            stats_json=stats_json,
            phase_label="Phase 7b: Post-Humanization Hard Quality Gate",
        )
    else:
        gate_result = run_post_draft_quality_gates(
            full_draft,
            study_router=study_router,
            out_path=out_path,
            project_path=project_path,
            stats_json=stats_json,
            phase_label="Phase 6: Universal Quality Gates",
        )

    if strict_gates and not gate_result["passed"]:
        console.print(
            "[bold red]Strict quality gate failure — inspect universal_fidelity_report.json, "
            "causal_lint_report.json, and reference_verification_report.json before export.[/bold red]"
        )
        sys.exit(1)

    # --- Step 8: Document Export ---
    console.print("\n[bold blue]Phase 8: Exporting Output Documents[/bold blue]")
    safe_title = "_".join(re.sub(r'[^a-zA-Z0-9\s_]', '', topic).split())[:50]
    suffix = f"_{re.sub(r'[^a-zA-Z0-9_]', '_', chapter).strip('_')}" if chapter else ""
    md_file = out_path / f"{safe_title}{suffix}_manuscript.md"
    docx_file = out_path / f"{safe_title}{suffix}_manuscript.docx"

    # The Markdown is the canonical artifact: DOCX export reads it, so it is
    # always written regardless of the requested output format.
    md_file.write_text(full_draft, encoding="utf-8")

    if thesis_state_mgr is not None and chapter:
        thesis_state_mgr.checkpoint_chapter(
            chapter,
            full_draft,
            file_path=md_file,
            status="drafted",
        )
        console.print(f"  [green]Thesis chapter checkpointed to: {thesis_state_mgr.state_path}[/green]")

    if output_format in ("md", "both"):
        console.print(f"  [green]Markdown manuscript saved: {md_file}[/green]")

    if output_format in ("docx", "both"):
        try:
            convert_markdown_to_docx(md_file, docx_file)
            console.print(f"  [green]DOCX manuscript saved: {docx_file}[/green]")
        except Exception as export_err:
            console.print(f"  [yellow]⚠️ DOCX export failed (Pandoc/python-docx): {export_err}[/yellow]")
            console.print(f"  [green]Markdown saved as fallback: {md_file}[/green]")

    console.print(Panel.fit("[bold green]✨ Manuscript Generation Completed Successfully![/bold green]", border_style="green"))

if __name__ == "__main__":
    main()
