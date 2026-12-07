"""Command-line interface for MedDraft_AI.

Primary usage from the research-surfer skill:

    python -m meddraft_ai refs deep-search "query" --limit 5
    python -m meddraft_ai refs scholar-search "query" --limit 5
    python -m meddraft_ai refs deep-dive "doi_or_pmid_or_json"
    python -m meddraft_ai refs download '{"title": "...", "pdf_url": "..."}'
    python -m meddraft_ai refs image-search "gingival sulcus histology" --limit 3 --markdown
    python -m meddraft_ai refs image-providers

Systematic-review Discussion tools:

    python -m meddraft_ai sr inventory "path/to/study" --json
    python -m meddraft_ai sr audit "discussion.md" --require "MSSBP week 8"
    python -m meddraft_ai sr fidelity --draft "discussion.md" --source "path/to/meta"
    python -m meddraft_ai sr brief --spec "study_spec.json"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meddraft_ai", description="MedDraft_AI research CLI.")
    sub = parser.add_subparsers(dest="command")

    refs = sub.add_parser("refs", help="Academic literature search & retrieval commands.")
    refs_sub = refs.add_subparsers(dest="refs_command")

    deep = refs_sub.add_parser("deep-search", help="Combined APIs + browser deep search.")
    deep.add_argument("query", help="Search query string.")
    deep.add_argument("--limit", type=int, default=10, help="Max results (default 10).")

    scholar = refs_sub.add_parser("scholar-search", help="Google Scholar stealth browser search.")
    scholar.add_argument("query", help="Search query string.")
    scholar.add_argument("--limit", type=int, default=10, help="Max results (default 10).")

    dive = refs_sub.add_parser("deep-dive", help="Full metadata for a paper: abstract, OA, PMCID.")
    dive.add_argument("identifier", help="DOI, PMID (or PMID:12345), or JSON with doi/pmid/title.")

    download = refs_sub.add_parser("download", help="Download an open-access PDF.")
    download.add_argument("paper", help='JSON string: {"title": "...", "pdf_url": "..."}')
    download.add_argument("--output", default=None, help="Optional output directory.")

    secondary = refs_sub.add_parser(
        "secondary-cite",
        help="Trace nested/secondary citations in a PDF or excerpt to root sources.",
    )
    secondary.add_argument(
        "input",
        help="Path to a PDF file, or a raw text excerpt containing a cited claim.",
    )
    secondary.add_argument(
        "--style",
        default="Harvard",
        choices=["Harvard", "Vancouver"],
        help="Dual-attribution citation style (default: Harvard).",
    )
    secondary.add_argument(
        "--max", type=int, default=10, help="Max claims to trace (default 10)."
    )
    secondary.add_argument(
        "--markdown",
        action="store_true",
        help="Emit the skill's dual-attribution Markdown template instead of JSON.",
    )

    trials = refs_sub.add_parser(
        "trials-search",
        help="Filtered ClinicalTrials.gov search (condition/intervention/phase/status).",
    )
    trials.add_argument("--condition", default="", help="Disease/condition filter.")
    trials.add_argument("--intervention", default="", help="Drug/treatment filter.")
    trials.add_argument("--phase", default="", help="Trial phase filter (e.g. 'Phase 3').")
    trials.add_argument("--status", default="", help="Status filter (e.g. 'Recruiting').")
    trials.add_argument("--term", default="", help="Free-text query term.")
    trials.add_argument("--limit", type=int, default=10, help="Max results (default 10).")

    trial_get = refs_sub.add_parser(
        "trials-get", help="Full ClinicalTrials.gov record by NCT ID."
    )
    trial_get.add_argument("nct_id", help="NCT identifier, e.g. NCT04368728.")

    angles = refs_sub.add_parser(
        "plan-angles",
        help="Draft 3-5 structured Scholar search angles for a topic (search playbook).",
    )
    angles.add_argument("query", help="Research topic string.")

    image = refs_sub.add_parser(
        "image-search",
        help="Google Images via SerpApi -> Google CSE -> Brave -> Playwright fallback.",
    )
    image.add_argument("query", help="Image search query.")
    image.add_argument("--limit", type=int, default=3, help="Max images (default 3, max 10).")
    image.add_argument(
        "--provider-order",
        default=None,
        help="Comma-separated order: serpapi,google_cse,brave,browser (default: env or all).",
    )
    image.add_argument("--no-fallback", action="store_true", help="Only try the first provider.")
    image.add_argument("--no-quota", action="store_true", help="Ignore the local free-tier quota ledger.")
    image.add_argument(
        "--safe-search", default="active", choices=["active", "off"], help="Safe-search mode."
    )
    image.add_argument(
        "--require-term", action="append", default=[], help="Term that should appear in title/URL (repeatable)."
    )
    image.add_argument(
        "--exclude-term", action="append", default=[], help="Term that disqualifies a result (repeatable)."
    )
    image.add_argument(
        "--prefer-host", action="append", default=[], help="Preferred source host, e.g. ncbi.nlm.nih.gov (repeatable)."
    )
    image.add_argument(
        "--screenshot",
        nargs="?",
        const="auto",
        default=None,
        help="With the browser provider, also save a results screenshot (optional path).",
    )
    image.add_argument("--markdown", action="store_true", help="Emit ![Title](image_url) blocks.")
    image.add_argument("--with-source", action="store_true", help="Include source pages in Markdown output.")
    image.add_argument("--json", action="store_true", help="Force JSON output (default unless --markdown).")

    image_status = refs_sub.add_parser(
        "image-providers",
        help="Show configured image providers and remaining local free-tier quota.",
    )
    image_status.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")

    sr = sub.add_parser(
        "sr",
        help="Systematic-review Discussion tools: workspace inventory, gate audit, numeric fidelity, brief builder.",
    )
    sr_sub = sr.add_subparsers(dest="sr_command")

    sr_inv = sr_sub.add_parser(
        "inventory", help="List and classify every file in a study workspace."
    )
    sr_inv.add_argument("paths", nargs="+", help="Files or directories to inventory.")
    sr_inv.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")

    sr_audit = sr_sub.add_parser(
        "audit", help="Audit a systematic-review Discussion against the skill gates."
    )
    sr_audit.add_argument("draft", help="Path to the Discussion Markdown file.")
    sr_audit.add_argument(
        "--require",
        action="append",
        default=[],
        help="Outcome label that must appear in the draft (repeatable).",
    )
    sr_audit.add_argument("--min-words", type=int, default=1500)
    sr_audit.add_argument("--max-words", type=int, default=3000)
    sr_audit.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")

    sr_fid = sr_sub.add_parser(
        "fidelity", help="Check draft quantitative tokens against the evidence files."
    )
    sr_fid.add_argument("--draft", required=True, help="Path to the Discussion Markdown file.")
    sr_fid.add_argument(
        "--source",
        action="append",
        default=[],
        required=True,
        help="Evidence file or directory (repeatable).",
    )
    sr_fid.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")

    sr_brief = sr_sub.add_parser(
        "brief", help="Render a plug-and-play system command from a JSON study spec."
    )
    sr_brief.add_argument(
        "--spec",
        required=True,
        help="JSON spec: title, population, intervention, comparator, outcomes, timepoint, workspace, output.",
    )
    sr_brief.add_argument("--out", default=None, help="Write to this file instead of stdout.")

    # Stage 0 Mini-Covidence Screening Suite (`screen`)
    scr = sub.add_parser(
        "screen",
        help="Stage 0 Mini-Covidence screening engine (SQLite, 4-pass dedup, active learning, Kappa, PRISMA CSV pack).",
    )
    scr_sub = scr.add_subparsers(dest="screen_command")

    scr_imp = scr_sub.add_parser("import", help="Import database/register or Covidence/Rayyan/DistillerSR/Zotero exports.")
    scr_imp.add_argument("--db", required=True, help="Path to screening.db.")
    scr_imp.add_argument("files", nargs="+", help="Export files (.nbib, .ris, .csv, .json, .bib).")
    scr_imp.add_argument("--source-name", default=None, help="Override source_name.")
    scr_imp.add_argument("--source-type", default=None, choices=["database", "register", "other"], help="Override source_type.")
    scr_imp.add_argument("--tool", default=None, choices=["covidence", "rayyan", "distillersr", "zotero"], help="Import via external tool bridge.")
    scr_imp.add_argument("--preserve-decisions", action="store_true", help="Preserve prior screening decisions from Covidence/Rayyan/DistillerSR.")
    scr_imp.add_argument("--pdf-root", default=None, help="Base folder for resolving Zotero attached PDFs.")

    scr_dedup = scr_sub.add_parser("dedup", help="Run 4-pass ASySD/Covidence/Rayyan deduplication on screening.db.")
    scr_dedup.add_argument("--db", required=True, help="Path to screening.db.")

    scr_pilot = scr_sub.add_parser("pilot", help="Select a CADIMA pilot sample and/or evaluate Cohen's Kappa.")
    scr_pilot.add_argument("--db", required=True, help="Path to screening.db.")
    scr_pilot.add_argument("--n", type=int, default=50, help="Pilot sample size (50-100 recommended).")
    scr_pilot.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    scr_pilot.add_argument("--kappa", action="store_true", help="Compute Cohen's Kappa across pilot records.")
    scr_pilot.add_argument("--threshold", type=float, default=0.75, help="Kappa pass threshold (default 0.75).")

    scr_prio = scr_sub.add_parser("prioritize", help="Prioritize unscreened records using ASReview CPU TF-IDF.")
    scr_prio.add_argument("--db", required=True, help="Path to screening.db.")
    scr_prio.add_argument("--model-config", default="elas_u3", help="ASReview configuration (elas_u3 or elas_u4).")

    scr_ex_r2 = scr_sub.add_parser("export-r2", help="Export strictly blind Reviewer 2 CSV.")
    scr_ex_r2.add_argument("--db", required=True, help="Path to screening.db.")
    scr_ex_r2.add_argument("--out", required=True, help="Output CSV path.")
    scr_ex_r2.add_argument("--pilot-only", action="store_true", help="Export only pilot-flagged records.")

    scr_im_r2 = scr_sub.add_parser("import-r2", help="Import blind Reviewer 2 CSV back into screening.db.")
    scr_im_r2.add_argument("--db", required=True, help="Path to screening.db.")
    scr_im_r2.add_argument("--csv", required=True, help="Path to reviewer_2_blind.csv.")

    scr_conf = scr_sub.add_parser("export-conflicts", help="Export conflicts-only CSV for adjudication.")
    scr_conf.add_argument("--db", required=True, help="Path to screening.db.")
    scr_conf.add_argument("--out", required=True, help="Output conflicts_to_resolve.csv path.")

    scr_ai = scr_sub.add_parser("ai-screen", help="Run high-recall EXTRACTION_MODEL batch screening.")
    scr_ai.add_argument("--db", required=True, help="Path to screening.db.")
    scr_ai.add_argument("--pico", required=True, help="PICO criteria string or path to criteria text file.")
    scr_ai.add_argument("--mode", default="ai_reviewer_2", choices=["ai_reviewer_2", "tail_screen"])
    scr_ai.add_argument("--limit", type=int, default=None, help="Optional max records to process.")

    scr_audit = scr_sub.add_parser("export-audit", help="Export all 8 human-audit CSVs and check PRISMA balance.")
    scr_audit.add_argument("--db", required=True, help="Path to screening.db.")
    scr_audit.add_argument("--audit-dir", required=True, help="Target audit_exports directory.")
    scr_audit.add_argument("--framework", default="prisma2020", choices=["prisma2020", "prisma_scr", "prior"])
    scr_audit.add_argument("--strict", action="store_true", help="Require zero pending T/A and full-text records.")
    scr_audit.add_argument("--render-diagram", action="store_true", help="Also render 300-DPI PNG and vector SVG PRISMA flow diagrams.")

    scr_sync = scr_sub.add_parser("sync-overrides", help="Ingest human edits from audit CSVs back into screening.db.")
    scr_sync.add_argument("--db", required=True, help="Path to screening.db.")
    scr_sync.add_argument("--audit-dir", default=None, help="Path to audit_exports directory.")
    scr_sync.add_argument("--csv", default=None, help="Single audit CSV file to sync.")
    scr_sync.add_argument("--strict-verified", action="store_true", help="Require human_verified=1 and exit 1 if downstream is blocked.")

    scr_ui = scr_sub.add_parser("ui", help="Launch local Streamlit Stage 0 screening UI.")
    scr_ui.add_argument("--db", required=True, help="Path to screening.db.")
    scr_ui.add_argument("--port", type=int, default=8501, help="Streamlit server port.")

    # Top-level `sync-overrides` shortcut required by the two-way CSV audit firewall
    top_sync = sub.add_parser("sync-overrides", help="Ingest human CSV/XLSX overrides back into screening.db and/or meta/*.json before downstream drafting.")
    top_sync.add_argument("--db", default=None, help="Path to screening.db (optional for Stage 1-3 meta sync).")
    top_sync.add_argument("--project-dir", default=None, help="Project directory containing audit_exports/, meta/, and optional screening.db.")
    top_sync.add_argument("--meta-dir", default=None, help="Directory for locked Stage 1-3 meta/*.json files.")
    top_sync.add_argument("--audit-dir", default=None, help="Path to audit_exports directory.")
    top_sync.add_argument("--csv", default=None, help="Single audit CSV file to sync.")
    top_sync.add_argument("--xlsx", default=None, help="Edited RoB 2 / ROBINS-I / INSPECT-SR / GRADE .xlsx workbook to two-way sync back into meta/*.json.")
    top_sync.add_argument("--tool", default="rob2", choices=["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr", "grade"], help="Appraisal/GRADE tool for --xlsx sync (default rob2).")
    top_sync.add_argument("--strict-verified", action="store_true", help="Require human_verified=1 and exit 1 if downstream is blocked.")

    # Stage 1: Template-driven extraction over SHA-256 cached Docling IMRaD chunks
    ext_parser = sub.add_parser("extract-template", help="Run template-driven extraction over cached PDF IMRaD chunks.")
    ext_parser.add_argument("--project-dir", required=True, help="Project directory for cache/, meta/, and audit_exports/.")
    ext_parser.add_argument("--template", required=True, help="Path to extraction_template.json or .yaml.")
    ext_parser.add_argument("--pdfs", nargs="*", default=None, help="Study PDF paths to extract.")
    ext_parser.add_argument("--studies-json", default=None, help="JSON file listing [{study_id, pdf_path}].")
    ext_parser.add_argument("--max-concurrency", type=int, default=None, help="Max concurrent EXTRACTION_MODEL calls (default 5).")
    ext_parser.add_argument("--force-reparse", action="store_true", help="Bypass SHA-256 PDF parse cache.")
    ext_parser.add_argument("--include-supplements", action="store_true", help="Discover and merge per-study supplements, errata, and registry JSONs into cached parses.")
    ext_parser.add_argument("--bundle-dir", default=None, help="Optional root directory for multi-file study bundles.")

    # Stage 2: Hybrid trustworthiness & critical appraisal tools
    app_parser = sub.add_parser("appraise", help="Run Stage 2 trustworthiness or critical appraisal tools.")
    app_parser.add_argument("--project-dir", required=True, help="Project directory for study_spec.json, cache/, meta/, and audit_exports/.")
    app_parser.add_argument(
        "--tool",
        required=True,
        choices=["inspect-sr", "rob2", "robins-i", "jbi-nos", "amstar2-robis"],
        help="Appraisal engine to run.",
    )
    app_parser.add_argument("--input-json", required=True, help="JSON file containing study/review inputs for the chosen tool.")
    app_parser.add_argument("--max-concurrency", type=int, default=None, help="Max concurrent API / EXTRACTION_MODEL calls (default 5).")

    # Stage 3A: Umbrella review CCA overlap matrix & discordance writer
    cca_parser = sub.add_parser("cca", help="Compute primary-study overlap matrix and Corrected Covered Area (CCA) for Umbrella Reviews.")
    cca_parser.add_argument("--project-dir", required=True, help="Project directory for meta/ and audit_exports/.")
    cca_parser.add_argument("--input-json", required=True, help="JSON mapping review_id -> primary_studies (or list of review metadata dicts).")
    cca_parser.add_argument("--draft-discordance", action="store_true", help="Invoke WRITING_MODEL DiscordanceWriter when review conclusions conflict.")

    # Stage 3B: Per-outcome GRADE certainty engine
    grade_parser = sub.add_parser("grade", help="Compute deterministic per-outcome GRADE certainty ratings from locked meta/ inputs.")
    grade_parser.add_argument("--project-dir", required=True, help="Project directory containing meta/ and audit_exports/.")
    grade_parser.add_argument("--input-json", required=True, help="JSON file containing outcome dict or list of outcome inputs.")
    grade_parser.add_argument("--draft-footnotes", action="store_true", help="Draft Summary of Findings footnotes via WRITING_MODEL.")

    # Project scaffold CLI
    init_parser = sub.add_parser("init-project", help="Scaffold a ClinSynth-Suite project workspace for any of the 6 study formats.")
    init_parser.add_argument("project_dir", help="Target project directory path.")
    init_parser.add_argument("--type", required=True, help="Study format (systematic, umbrella, scoping, narrative, cross-sectional, thesis).")
    init_parser.add_argument("--title", default="", help="Optional study/thesis title.")
    init_parser.add_argument("--profile", default="default_academic", help="University thesis profile name or YAML path (for --type thesis).")
    init_parser.add_argument("--force", action="store_true", help="Overwrite existing starter files.")

    # Stage 5: Causal-language linter
    causal_parser = sub.add_parser("lint-causal", help="Scan an observational/cross-sectional draft for accidental causal claims.")
    causal_parser.add_argument("--draft", required=True, help="Path to Markdown/text draft file.")
    causal_parser.add_argument("--study-type", default=None, help="Study format (defaults from study_spec.json or cross-sectional).")
    causal_parser.add_argument("--project-dir", default=None, help="Optional project directory containing study_spec.json / audit_exports/.")
    causal_parser.add_argument("--audit-dir", default=None, help="Target audit_exports directory for JSON/CSV report.")
    causal_parser.add_argument("--suggest-rewrites", action="store_true", help="Ask WRITING_MODEL for associational rewrites of flagged sentences.")
    causal_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Stage 5: Universal numeric & key-fact fidelity gate
    fid_parser = sub.add_parser("verify-fidelity", help="Run universal numeric & key-fact fidelity verification against locked project sources.")
    fid_parser.add_argument("--draft", required=True, help="Path to drafted manuscript or chapter Markdown file.")
    fid_parser.add_argument("--project-dir", default=None, help="Project directory containing meta/, thesis_state.json, and study_spec.json.")
    fid_parser.add_argument("--study-type", default=None, help="Override study type.")
    fid_parser.add_argument("--source", action="append", default=[], help="Extra evidence file or directory (repeatable).")
    fid_parser.add_argument("--data-file", default=None, help="Optional observational stats JSON file.")
    fid_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    fid_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Stage 5: Pandoc + .bib citation exporter
    bib_parser = sub.add_parser("export-bib", help="Export citation-key-preserved Markdown, verified .bib, and optional Pandoc --citeproc DOCX.")
    bib_parser.add_argument("--draft", required=True, help="Draft Markdown file (preserves [@AuthorYear] citation keys).")
    bib_parser.add_argument("--out-dir", required=True, help="Output directory for .md, .bib, and .docx.")
    bib_parser.add_argument("--db", default=None, help="Optional Stage 0 screening.db path.")
    bib_parser.add_argument("--zotero-bib", default=None, help="Optional Zotero .bib export path.")
    bib_parser.add_argument("--ref-report", default=None, help="Optional reference_verification_report.json path.")
    bib_parser.add_argument("--csl", default=None, help="Optional CSL stylesheet path (APA, Vancouver, AMA, Nature).")
    bib_parser.add_argument("--all-unique", action="store_true", help="Include all non-duplicate screening.db records instead of INCLUDED only.")
    bib_parser.add_argument("--no-docx", action="store_true", help="Write Markdown and .bib only without DOCX compilation.")

    # Stage 4/5: Viva voce thesis defense examiner
    viva_parser = sub.add_parser("viva-check", help="Audit thesis consistency/gaps and optionally generate viva voce defense questions.")
    viva_parser.add_argument("--project-dir", required=True, help="Thesis project directory containing thesis_state.json and chapters.")
    viva_parser.add_argument("--chapters", nargs="*", default=None, help="Optional explicit chapter Markdown paths.")
    viva_parser.add_argument("--questions", type=int, default=15, help="Target number of examiner questions (default 15).")
    viva_parser.add_argument("--out", default=None, help="Optional output file path for viva dossier/report.")
    viva_parser.add_argument("--deterministic-only", action="store_true", help="Run deterministic dossier checks only without calling WRITING_MODEL.")

    # Phase 5A & 5D: Manuscript structure, citation-placement, float-order, and claim-linter gate
    int_parser = sub.add_parser("audit-integrity", help="Run tri-state manuscript structure, float-order, citation-placement, and claim-lint audit.")
    int_parser.add_argument("--draft", required=True, help="Path to manuscript Markdown file.")
    int_parser.add_argument("--project-dir", default=None, help="Optional project directory for audit_exports/.")
    int_parser.add_argument("--allow-abstract-citations", action="store_true", help="Permit citations inside Abstract.")
    int_parser.add_argument("--execution-id", default="", help="Verified run execution ID backing verification claims.")
    int_parser.add_argument("--audit-dir", default=None, help="Optional audit_exports directory to write JSON/CSV reports.")
    int_parser.add_argument("--check-order", action="store_true", help="Verify references appear in numerical first-appearance order.")
    int_parser.add_argument("--check-clusters", action="store_true", help="Flag citation-clustered sentences exceeding --max-refs-per-sentence.")
    int_parser.add_argument("--max-refs-per-sentence", type=int, default=2, help="Max citations per sentence when --check-clusters is set (default 2).")
    int_parser.add_argument("--check-placeholders", action="store_true", help="Flag unresolved placeholders ([TBD], [CITE], XX) outside code/references.")
    int_parser.add_argument("--retired-claims", default=None, help="Optional JSON file of retired/withdrawn claims to scan against draft.")
    int_parser.add_argument("--ledger", default=None, help="Optional claim_ledger.json path passed to claim linter.")
    int_parser.add_argument("--read-log", default=None, help="Optional ReadDepthLog JSON path backing 'read in full' claims.")
    int_parser.add_argument("--baseline", default=None, help="Optional baseline Markdown file to check entity/P-value drift.")
    int_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Phase 5A & 5D: Cross-document & single-manuscript numeric drift & analysis-set registry gate
    drift_parser = sub.add_parser("check-drift", help="Detect numeric drift across documents or within a single manuscript and check analysis-set boundaries.")
    drift_parser.add_argument("--file", action="append", default=[], metavar="LABEL=PATH", help="Document to compare in LABEL=PATH form (repeatable).")
    drift_parser.add_argument("--single-manuscript", default=None, help="Path to a single Markdown manuscript to split and check cross-section drift.")
    drift_parser.add_argument("--retired-claims", default=None, help="Optional JSON file of retired claims to scan across sections/files.")
    drift_parser.add_argument("--ledger", default=None, help="Optional claim_ledger.json path.")
    drift_parser.add_argument("--project-dir", default=None, help="Optional project directory for study_spec.json / meta/analysis_sets.json.")
    drift_parser.add_argument("--analysis-sets", default=None, help="Optional JSON file declaring analysis_sets.")
    drift_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    drift_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Phase 5D: Pre/post-edit entity & P-value drift gate
    ent_parser = sub.add_parser("check-entity-drift", help="Verify zero lost or spurious gene/biomarker symbols and P-values between baseline and edited Markdown.")
    ent_parser.add_argument("--baseline", required=True, help="Path to baseline Markdown file.")
    ent_parser.add_argument("--edited", required=True, help="Path to edited Markdown file.")
    ent_parser.add_argument("--ignore", action="append", default=[], help="Entity token to ignore (repeatable).")
    ent_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    ent_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Phase 5D: Derived-number recomputation, partition ledger conservation & claim provenance gate
    lm_parser = sub.add_parser("check-ledger-math", help="Verify derived quantitative formulas, batch partition conservation, and claim provenance.")
    lm_parser.add_argument("--derived", default=None, help="Optional JSON file of derived-number specs (list or {'specs': [...]}).")
    lm_parser.add_argument("--partition", default=None, help="Optional JSON file of batch partition spec (declared_total, buckets, expected_ids, ...).")
    lm_parser.add_argument("--ledger", default=None, help="Optional claim_ledger.json path to validate claim provenance.")
    lm_parser.add_argument("--retrieved-texts", default=None, help="Optional JSON mapping {id_or_ref: retrieved_text} for quote verification.")
    lm_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    lm_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Phase 5D: Adversarial sub-agent / reviewer audit reply triage gate
    ta_parser = sub.add_parser("triage-audit", help="Triage audit replies for dropped IDs, unquoted edits, negative locator gaps, and suspicious error rates.")
    ta_parser.add_argument("--replies", required=True, help="Path to JSON file containing audit replies (list or {'replies': [...]}).")
    ta_parser.add_argument("--expected-ids", default=None, help="Optional JSON file or comma-separated list of expected item IDs.")
    ta_parser.add_argument("--retrieved-texts", default=None, help="Optional JSON mapping {item_id: source_text} for quote matching.")
    ta_parser.add_argument("--max-confirmed-rate", type=float, default=0.85, help="Sanity ceiling for confirmed-error rate (default 0.85).")
    ta_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    ta_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")

    # Phase 5E: Observational / KAP Forensic Schemas, Statistical Stability & Document Forensics
    vs_parser = sub.add_parser("validate-forensic-schema", help="Validate JSON payload(s) against formal result_record or claim_record Draft 2020-12 schema.")
    vs_parser.add_argument("--file", required=True, help="JSON file containing a single record or list of records.")
    vs_parser.add_argument("--schema", required=True, choices=["result_record", "claim_record"], help="Target forensic schema.")
    vs_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    obs_parser = sub.add_parser("check-observational-forensics", help="Run G1-G4 & G8 checks (typed claims, typed results, reproduction, stochastic stability, subgroup, OLS power, diagnostics).")
    obs_parser.add_argument("--typed-claims", default=None, help="Optional JSON file of TypedClaimRecord list (or dict with claims/tool_lookups/software_manifest/clustering_stats).")
    obs_parser.add_argument("--typed-results", default=None, help="Optional JSON file of TypedResultRecord list (or dict with records/table_pair_claims).")
    obs_parser.add_argument("--reproduction", default=None, help="Optional JSON file of ReproductionItem list (or dict with items/claimed_exact).")
    obs_parser.add_argument("--stochastic", default=None, help="Optional JSON file with seed_runs, b_draws, alpha, claimed_surviving_count.")
    obs_parser.add_argument("--subgroup", default=None, help="Optional JSON file with claim_text, strata, interaction_p, stratifier_exposure_p.")
    obs_parser.add_argument("--ols-power", default=None, help="Optional JSON file with n_obs, n_predictors, claimed_min_power, f2_values.")
    obs_parser.add_argument("--diagnostics", default=None, help="Optional JSON file with diagnostics, reported_robust_se, identified_fragilities, sensitivity_analyses, subscales.")
    obs_parser.add_argument("--draft", default=None, help="Optional manuscript Markdown file for G1 software/clustering prose cross-check.")
    obs_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    obs_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of summary.")

    doc_parser = sub.add_parser("check-document-forensics", help="Run G5-G7 & G9-G10 checks (ranges, table diff, timeline, third-party quarantine, placeholders, cleaning log, DOCX/STROBE, coverage, sign-off).")
    doc_parser.add_argument("--draft", default=None, help="Path to current manuscript Markdown file.")
    doc_parser.add_argument("--baseline", default=None, help="Optional baseline Markdown file for table hash/cell diff.")
    doc_parser.add_argument("--claim-tables-identical", action="store_true", help="Enforce strict byte-identical table assertion against --baseline.")
    doc_parser.add_argument("--timeline", default=None, help="Optional JSON file with data_first_viewed_at and entries for G6 timeline audit.")
    doc_parser.add_argument("--third-party", default=None, help="Optional pasted third-party assistant text file for G7 quarantine.")
    doc_parser.add_argument("--transcript", default=None, help="Optional JSON/text transcript messages file backing third-party claims.")
    doc_parser.add_argument("--cleaning-log", default=None, help="Optional JSON DataCleaningLog file ({entries: [...]}) to compare against Methods.")
    doc_parser.add_argument("--csv", default=None, help="Optional CSV file path to scan for unconsented PII headers/values.")
    doc_parser.add_argument("--pii-irb-covered", action="store_true", help="Mark CSV PII columns as explicitly covered by IRB/exemption.")
    doc_parser.add_argument("--strobe", default=None, help="Optional STROBE checklist Markdown/text file.")
    doc_parser.add_argument("--docx", default=None, help="Optional .docx file for pagination metadata check.")
    doc_parser.add_argument("--request-items", default=None, help="Optional JSON file listing requested audit items for G10 coverage check.")
    doc_parser.add_argument("--ref-tiers", default=None, help="Optional JSON file listing references with DOI/abstract/fulltext/retraction flags.")
    doc_parser.add_argument("--open-blockers", default=None, help="Optional comma-separated IDs or JSON list of open blockers for sign-off gate.")
    doc_parser.add_argument("--claimed-abstract-words", type=int, default=None, help="Optional quoted Abstract word count to check for staleness.")
    doc_parser.add_argument("--out", default=None, help="Optional output JSON report path.")
    doc_parser.add_argument("--json", action="store_true", help="Emit JSON output instead of summary.")

    # Phase 5B & 5C: RoB 2 / ROBINS-I V2 / INSPECT-SR Workbook, Word Appendix, XLSM Importer & Dual-Reviewer Comparison
    exp_app = sub.add_parser("export-appraisal", help="Export RoB 2 / ROBINS-I V2 / INSPECT-SR .xlsx workbook, .docx appendix, and figures.")
    exp_app.add_argument("--project-dir", required=True, help="Project directory containing meta/*.json appraisal results.")
    exp_app.add_argument("--tool", required=True, choices=["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr"], help="Appraisal tool outputs to export.")
    exp_app.add_argument("--out-dir", default=None, help="Optional output directory for .xlsx and .docx (defaults to <project_dir>/outputs).")
    exp_app.add_argument("--conflicts-json", default=None, help="Optional comparison report JSON to embed as a Conflicts sheet.")

    imp_xlsm = sub.add_parser("import-rob2-xlsm", help="Import filled Cochrane ROB2_IRPG_beta_v9.xlsm Results sheet into meta/rob2_results.json.")
    imp_xlsm.add_argument("--xlsm", required=True, help="Path to filled .xlsm (or 85-column .xlsx) RoB 2 workbook.")
    imp_xlsm.add_argument("--project-dir", required=True, help="Project directory for meta/rob2_results.json and audit_exports/rob2_review.csv.")
    imp_xlsm.add_argument("--sheet", default="Results", help="Source worksheet name (default Results).")

    cmp_app = sub.add_parser("compare-appraisal", help="Compare two independent reviewer appraisal/GRADE result files, compute weighted kappa, and flag #FF9696 conflicts.")
    cmp_app.add_argument("--r1", required=True, help="Reviewer 1 results (.json or RoB 2 .xlsm/.xlsx).")
    cmp_app.add_argument("--r2", required=True, help="Reviewer 2 results (.json or RoB 2 .xlsm/.xlsx).")
    cmp_app.add_argument("--tool", required=True, choices=["rob2", "robins-i", "robins_i", "inspect-sr", "inspect_sr", "grade"], help="Appraisal/GRADE tool schema.")
    cmp_app.add_argument("--out-dir", required=True, help="Output directory for <tool>_conflicts.csv/.json and highlighted .xlsx.")
    cmp_app.add_argument("--adjudicate-json", default=None, help="Optional JSON list of Reviewer 3 consensus resolutions to emit <tool>_consensus.json.")

    # Phase 5C: GRADE SoF Exporter & Unified Pre-Finalization Gate
    exp_grade = sub.add_parser("export-grade", help="Export GRADE Summary of Findings (.xlsx, .docx, iSoF .html) and 300-DPI plots.")
    exp_grade.add_argument("--project-dir", required=True, help="Project directory containing meta/grade_evidence_profile.json.")
    exp_grade.add_argument("--out-dir", default=None, help="Optional output directory (defaults to <project_dir>/outputs).")
    exp_grade.add_argument("--format", default="preferred", choices=["preferred", "classic"], help="Cochrane Fig 14.1.b preferred or Fig 14.1.a classic SoF layout.")
    exp_grade.add_argument("--conflicts-json", default=None, help="Optional GRADE comparison JSON for Conflicts tab.")
    exp_grade.add_argument("--pico-json", default=None, help="Optional GRADEPicoHeader JSON path.")

    pre_gate = sub.add_parser("prefinalize-gate", help="Verify INSPECT-SR 1.1/1.2/4.7 re-checks, MECIR C74/C75 GRADE rules, <=7 SoF cap, and zero unresolved conflicts.")
    pre_gate.add_argument("--project-dir", required=True, help="Project directory containing meta/*.json.")
    pre_gate.add_argument("--strict-verified", action="store_true", help="Require human_verified=True across INSPECT-SR & GRADE.")
    pre_gate.add_argument("--meta-analysis-pending", action="store_true", help="Skip Check 4.7 post-meta-analysis re-check requirement if pooling has not run yet.")
    pre_gate.add_argument("--conflicts-json", action="append", default=[], help="Comparison report JSON path to check for unresolved conflicts (repeatable).")

    # Phase 6: Deterministic Pooling, Observational SAP Analyzer, Conveyor, Plots, EQUATOR, Packaging, Rebuttal
    pool_p = sub.add_parser("pool-meta", help="Run fixed/random meta-analysis pooling (OR/RR/HR/RD/MD/SMD) and render forest/funnel plots.")
    pool_p.add_argument("--input-json", required=True, help="JSON list or {outcomes: [...]} of MetaOutcomeSpec specs.")
    pool_p.add_argument("--project-dir", required=True, help="Project directory for meta/, audit_exports/, and outputs/figures/.")
    pool_p.add_argument("--no-plots", action="store_true", help="Skip 300-DPI forest/funnel plot generation.")

    sap_p = sub.add_parser("analyze-dataset", help="Run deterministic SAP-driven raw CSV analysis (Table 1, Cronbach alpha, OLS/Logistic/Firth/Poisson).")
    sap_p.add_argument("--csv", required=True, help="Input raw CSV dataset path.")
    sap_p.add_argument("--sap-json", required=True, help="JSON or YAML Statistical Analysis Plan (SAP) specification.")
    sap_p.add_argument("--project-dir", default=None, help="Optional project directory to write meta/stats.json and audit tables.")
    sap_p.add_argument("--out", default=None, help="Optional output JSON bundle path.")

    conv_p = sub.add_parser("conveyor", help="Deterministic cross-stage data conveyor between Screening, Extraction, Appraisal, and IMRAD Assembly.")
    conv_sub = conv_p.add_subparsers(dest="conveyor_command")
    conv_s2e = conv_sub.add_parser("screening-to-extraction", help="Export INCLUDED studies from screening.db to extraction manifest.")
    conv_s2e.add_argument("--db", required=True, help="Path to screening.db.")
    conv_s2e.add_argument("--out", required=True, help="Output manifest JSON path.")
    conv_s2e.add_argument("--bundle-dir", default=None, help="Optional study evidence bundle directory.")

    conv_e2a = conv_sub.add_parser("extraction-to-appraisal", help="Convert extracted_studies.json into RoB 2 / ROBINS-I V2 / INSPECT-SR inputs.")
    conv_e2a.add_argument("--extracted-json", required=True, help="Path to meta/extracted_studies.json.")
    conv_e2a.add_argument("--out-dir", required=True, help="Directory for appraisal_inputs.json.")
    conv_e2a.add_argument("--study-design", default="auto", choices=["auto", "rct", "nrsi"])
    conv_e2a.add_argument("--outcome", default="Primary Outcome")

    conv_asm = conv_sub.add_parser("assemble-imrad", help="Deterministically assemble grounded IMRAD draft from verified meta/ artifacts.")
    conv_asm.add_argument("--project-dir", required=True, help="Project directory containing meta/ JSON files.")
    conv_asm.add_argument("--out", default=None, help="Optional output Markdown path.")
    conv_asm.add_argument("--title", default="Systematic Review and Meta-Analysis Manuscript")

    pp_p = sub.add_parser("export-prisma-diagram", help="Render PRISMA 2020, PRISMA-ScR, or PRIOR flow diagram in 300-DPI PNG/SVG.")
    pp_p.add_argument("--db", default=None, help="Path to screening.db.")
    pp_p.add_argument("--stats-json", default=None, help="Path to PRISMA stats JSON (alternative to --db).")
    pp_p.add_argument("--out", required=True, help="Output image path (stem used for --formats).")
    pp_p.add_argument("--framework", default="prisma2020", choices=["prisma2020", "prisma_scr", "prior"])
    pp_p.add_argument("--formats", default="png,svg", help="Comma-separated output formats (e.g. png,svg).")
    pp_p.add_argument("--strict", action="store_true")

    chk_p = sub.add_parser("export-checklist", help="Audit manuscript section coverage and export EQUATOR checklist (JSON/CSV/DOCX).")
    chk_p.add_argument("--manuscript", required=True, help="Path to manuscript Markdown file.")
    chk_p.add_argument("--guideline", default="PRISMA_2020", choices=["PRISMA_2020", "PRIOR", "PRISMA_SCR", "SANRA", "STROBE", "STROBE_CHERRIES"])
    chk_p.add_argument("--out-dir", required=True, help="Output directory for checklist files.")
    chk_p.add_argument("--pdf-pages-json", default=None, help="Optional compiled PDF page map JSON.")

    pkg_p = sub.add_parser("package-submission", help="Check journal venue caps, compile Title Page & Declarations, and build SHA-256 submission bundle.")
    pkg_p.add_argument("--project-dir", required=True, help="Project directory with study_spec.json and meta/ figures.")
    pkg_p.add_argument("--manuscript", required=True, help="Path to final manuscript file.")
    pkg_p.add_argument("--out-dir", required=True, help="Parent directory for submission_package/.")
    pkg_p.add_argument("--venue", default="general_medical_jama_lancet", help="Shipped profile ID or custom YAML path.")
    pkg_p.add_argument("--guideline", default=None, help="Optional EQUATOR guideline override.")
    pkg_p.add_argument("--authors-json", default=None, help="Optional authors metadata JSON.")
    pkg_p.add_argument("--extra-file", action="append", default=[], help="Extra artifact path to bundle (repeatable).")
    pkg_p.add_argument("--strict-compliance", action="store_true", help="Exit 1 if venue compliance fails.")

    reb_p = sub.add_parser("rebuttal-audit", help="Audit peer-review rebuttal coverage + diff-verified quoted edits and export MD/DOCX/JSON.")
    reb_p.add_argument("--comments", required=True, help="Raw reviewer comments file.")
    reb_p.add_argument("--responses", required=True, help="Structured author responses JSON file.")
    reb_p.add_argument("--baseline", required=True, help="Baseline manuscript Markdown file.")
    reb_p.add_argument("--revised", required=True, help="Revised manuscript Markdown file.")
    reb_p.add_argument("--out-dir", default=None, help="Optional output directory for rebuttal_letter.md/.docx/rebuttal_audit.json.")

    return parser


def _run_sync_overrides(args: argparse.Namespace) -> int:
    from meddraft_ai.screening.audit_sync import (
        sync_appraisal_xlsx,
        sync_audit_directory,
        sync_csv_file,
    )
    from meddraft_ai.screening.db import ScreeningDB

    try:
        proj_dir = Path(args.project_dir) if getattr(args, "project_dir", None) else None
        db_path = getattr(args, "db", None)
        if db_path is None and proj_dir is not None and (proj_dir / "screening.db").is_file():
            db_path = proj_dir / "screening.db"
        db = ScreeningDB(db_path) if db_path is not None else None

        meta_dir = getattr(args, "meta_dir", None)
        if meta_dir is None and proj_dir is not None:
            meta_dir = proj_dir / "meta"

        audit_dir = getattr(args, "audit_dir", None)
        if audit_dir is None and proj_dir is not None:
            audit_dir = proj_dir / "audit_exports"
        elif audit_dir is None and db_path is not None:
            audit_dir = Path(db_path).parent / "audit_exports"

        xlsx_arg = getattr(args, "xlsx", None)
        csv_arg = getattr(args, "csv", None)
        if xlsx_arg:
            resolved_meta = Path(meta_dir) if meta_dir is not None else (Path(xlsx_arg).parent.parent / "meta")
            report = sync_appraisal_xlsx(
                xlsx_arg,
                meta_dir=resolved_meta,
                tool=getattr(args, "tool", "rob2"),
                require_human_verified=args.strict_verified,
            )
        elif csv_arg:
            report = sync_csv_file(
                db,
                csv_arg,
                meta_dir=meta_dir,
                require_human_verified=args.strict_verified,
            )
        elif audit_dir:
            report = sync_audit_directory(
                db,
                audit_dir,
                meta_dir=meta_dir,
                require_human_verified=args.strict_verified,
            )
        else:
            raise ValueError("Provide --project-dir, --db, --audit-dir, --csv, or --xlsx.")

        print(json.dumps({"success": True, **report.to_dict()}, indent=2))
        if args.strict_verified and not report.downstream_ready:
            return 1
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_extract_template(args: argparse.Namespace) -> int:
    from meddraft_ai.extraction.template_extractor import (
        TemplateExtractorSpecialist,
        export_extraction_review_csv,
        load_extraction_template,
        save_extracted_studies_meta,
    )

    try:
        proj = Path(args.project_dir)
        template = load_extraction_template(args.template)
        items: list[tuple[str, str]] = []
        if args.studies_json:
            raw_list = json.loads(Path(args.studies_json).read_text(encoding="utf-8-sig"))
            for entry in raw_list:
                items.append((str(entry["study_id"]), str(entry["pdf_path"])))
        for pdf in args.pdfs or []:
            p = Path(pdf)
            items.append((p.stem, str(p)))
        if not items:
            raise ValueError("No study PDFs supplied via --pdfs or --studies-json.")

        extractor = TemplateExtractorSpecialist(template, project_dir=proj)
        results = extractor.extract_batch(
            items,
            max_concurrency=args.max_concurrency,
            force_reparse=args.force_reparse,
            include_supplements=bool(getattr(args, "include_supplements", False)),
            bundle_dir=getattr(args, "bundle_dir", None),
        )
        meta_path = save_extracted_studies_meta(results, proj / "meta" / "extracted_studies.json")
        csv_path = export_extraction_review_csv(
            results, proj / "audit_exports" / "extraction_review.csv", template=template
        )
        print(
            json.dumps(
                {
                    "success": True,
                    "study_count": len(results),
                    "meta_path": str(meta_path),
                    "csv_path": str(csv_path),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_appraise(args: argparse.Namespace) -> int:
    from meddraft_ai.appraisal.amstar2_robis import (
        AMSTAR2ROBISAssessor,
        ReviewAppraisalInput,
        export_amstar2_robis_outputs,
    )
    from meddraft_ai.appraisal.inspect_sr import (
        InspectSREngine,
        InspectSRStudyInput,
        export_inspect_sr_outputs,
    )
    from meddraft_ai.appraisal.jbi_nos import (
        JBINOSAssessor,
        JBINOSStudyInput,
        export_jbi_nos_outputs,
    )
    from meddraft_ai.appraisal.rob2 import (
        RoB2Assessor,
        RoB2StudyInput,
        export_rob2_outputs,
    )
    from meddraft_ai.appraisal.robins_i import (
        RobinsIAssessor,
        RobinsIStudyInput,
        export_robins_i_outputs,
    )
    from meddraft_ai.core.study_router import StudyRouter

    try:
        proj = Path(args.project_dir)
        raw_payload = json.loads(Path(args.input_json).read_text(encoding="utf-8-sig"))
        entries = raw_payload if isinstance(raw_payload, list) else raw_payload.get("studies") or raw_payload.get("reviews") or [raw_payload]

        if args.tool == "inspect-sr":
            engine = InspectSREngine(project_dir=proj)
            res = engine.evaluate_batch(
                [InspectSRStudyInput.model_validate(e) for e in entries],
                max_concurrency=args.max_concurrency,
            )
            meta_p, csv_p = export_inspect_sr_outputs(
                res,
                meta_path=proj / "meta" / "inspect_sr_results.json",
                csv_path=proj / "audit_exports" / "inspect_sr_review.csv",
            )
        elif args.tool == "rob2":
            assessor = RoB2Assessor(project_dir=proj)
            res = assessor.assess_batch(
                [RoB2StudyInput.model_validate(e) for e in entries],
                max_concurrency=args.max_concurrency,
            )
            meta_p, csv_p = export_rob2_outputs(
                res,
                meta_path=proj / "meta" / "rob2_results.json",
                csv_path=proj / "audit_exports" / "rob2_review.csv",
            )
        elif args.tool == "robins-i":
            router = StudyRouter.from_project_dir(proj)
            assessor_ri = RobinsIAssessor(project_dir=proj, study_spec=router.spec)
            res = assessor_ri.assess_batch(
                [RobinsIStudyInput.model_validate(e) for e in entries],
                max_concurrency=args.max_concurrency,
            )
            meta_p, csv_p = export_robins_i_outputs(
                res,
                meta_path=proj / "meta" / "robins_i_results.json",
                csv_path=proj / "audit_exports" / "robins_i_review.csv",
            )
        elif args.tool == "jbi-nos":
            assessor_jbi = JBINOSAssessor(project_dir=proj)
            res = assessor_jbi.assess_batch(
                [JBINOSStudyInput.model_validate(e) for e in entries],
                max_concurrency=args.max_concurrency,
            )
            meta_p, csv_p = export_jbi_nos_outputs(
                res,
                meta_path=proj / "meta" / "jbi_nos_results.json",
                csv_path=proj / "audit_exports" / "jbi_nos_review.csv",
            )
        else:
            assessor_am = AMSTAR2ROBISAssessor(project_dir=proj)
            res = assessor_am.assess_batch(
                [ReviewAppraisalInput.model_validate(e) for e in entries],
                max_concurrency=args.max_concurrency,
            )
            meta_p, csv_p = export_amstar2_robis_outputs(
                res,
                meta_path=proj / "meta" / "amstar2_robis_results.json",
                csv_path=proj / "audit_exports" / "amstar2_robis_review.csv",
            )

        print(
            json.dumps(
                {
                    "success": True,
                    "tool": args.tool,
                    "count": len(res),
                    "meta_path": str(meta_p),
                    "csv_path": str(csv_p),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_cca(args: argparse.Namespace) -> int:
    from meddraft_ai.synthesis.cca_overlap import (
        DiscordanceWriter,
        ReviewMetadataForCCA,
        compute_cca_overlap,
        export_cca_outputs,
    )

    try:
        proj = Path(args.project_dir)
        raw = json.loads(Path(args.input_json).read_text(encoding="utf-8-sig"))
        reviews_meta: list[ReviewMetadataForCCA] = []
        mapping: dict[str, list[str]] = {}

        if isinstance(raw, dict) and "reviews" in raw:
            for rv in raw["reviews"]:
                obj = ReviewMetadataForCCA.model_validate(rv)
                reviews_meta.append(obj)
                mapping[obj.review_id] = list(obj.primary_studies)
        elif isinstance(raw, dict):
            mapping = {str(k): list(v) for k, v in raw.items()}
        elif isinstance(raw, list):
            for rv in raw:
                obj = ReviewMetadataForCCA.model_validate(rv)
                reviews_meta.append(obj)
                mapping[obj.review_id] = list(obj.primary_studies)
        else:
            raise ValueError("Unsupported CCA input JSON format.")

        cca_res = compute_cca_overlap(mapping)
        if args.draft_discordance and reviews_meta:
            writer = DiscordanceWriter()
            if writer.has_discordance(reviews_meta):
                cca_res.discordance_narrative = writer.draft_discordance_explanation(
                    cca_res, reviews_meta
                )

        json_p, md_p, csv_p = export_cca_outputs(
            cca_res,
            meta_json_path=proj / "meta" / "overlap_cca.json",
            meta_md_path=proj / "meta" / "overlap_cca.md",
            csv_path=proj / "audit_exports" / "overlap_matrix.csv",
            reviews=reviews_meta,
        )
        print(
            json.dumps(
                {
                    "success": True,
                    "overall_cca": cca_res.overall_cca,
                    "overall_cca_percent": cca_res.overall_cca_percent,
                    "overall_band": cca_res.overall_band,
                    "meta_json": str(json_p),
                    "meta_md": str(md_p),
                    "csv_path": str(csv_p),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_grade(args: argparse.Namespace) -> int:
    from meddraft_ai.synthesis.grade_engine import (
        GRADEEngine,
        GRADEOutcomeInput,
        export_grade_outputs,
    )

    try:
        proj = Path(args.project_dir)
        raw = json.loads(Path(args.input_json).read_text(encoding="utf-8-sig"))
        items = raw if isinstance(raw, list) else raw.get("outcomes") or [raw]
        engine = GRADEEngine(meta_dir=proj / "meta")
        profiles = engine.evaluate_all(
            [GRADEOutcomeInput.model_validate(x) for x in items],
            draft_footnotes=args.draft_footnotes,
        )
        meta_p, csv_p = export_grade_outputs(
            profiles,
            meta_path=proj / "meta" / "grade_evidence_profile.json",
            csv_path=proj / "audit_exports" / "grade_review.csv",
        )
        print(
            json.dumps(
                {
                    "success": True,
                    "outcome_count": len(profiles),
                    "profiles": [
                        {"outcome": p.outcome, "certainty": p.certainty}
                        for p in profiles
                    ],
                    "meta_path": str(meta_p),
                    "csv_path": str(csv_p),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_screen(args: argparse.Namespace) -> int:
    from meddraft_ai.integrations.import_bridge import import_external_into_db
    from meddraft_ai.screening.active_screener import (
        AIBatchScreener,
        ActiveLearningPrioritizer,
        evaluate_pilot_kappa,
        export_conflicts_csv,
        export_reviewer2_blind_csv,
        import_reviewer2_blind_csv,
        select_pilot_sample,
    )
    from meddraft_ai.screening.db import ScreeningDB
    from meddraft_ai.screening.deduplicator import run_deduplication_on_db
    from meddraft_ai.screening.importers import import_file_into_db
    from meddraft_ai.screening.prisma_exporter import export_audit_pack

    if args.screen_command == "sync-overrides":
        return _run_sync_overrides(args)

    try:
        db = ScreeningDB(args.db)
        if args.screen_command == "import":
            inserted: list[int] = []
            for fpath in args.files:
                if args.tool:
                    inserted.extend(
                        import_external_into_db(
                            db,
                            args.tool,
                            fpath,
                            preserve_decisions=args.preserve_decisions,
                            pdf_root=args.pdf_root,
                        )
                    )
                else:
                    inserted.extend(
                        import_file_into_db(
                            db,
                            fpath,
                            source_name=args.source_name,
                            source_type=args.source_type,
                        )
                    )
            print(json.dumps({"success": True, "imported_count": len(inserted)}, indent=2))
            return 0

        if args.screen_command == "dedup":
            res = run_deduplication_on_db(db)
            print(json.dumps({"success": True, "stats": res.stats}, indent=2))
            return 0

        if args.screen_command == "pilot":
            chosen = select_pilot_sample(db, n=args.n, seed=args.seed)
            payload: dict[str, object] = {"success": True, "pilot_count": len(chosen), "pilot_ids": chosen}
            if args.kappa:
                payload["kappa_report"] = evaluate_pilot_kappa(db, threshold=args.threshold)
            print(json.dumps(payload, indent=2))
            return 0

        if args.screen_command == "prioritize":
            ranked = ActiveLearningPrioritizer(model_config=args.model_config).prioritize(db)
            print(json.dumps({"success": True, "ranked_count": len(ranked)}, indent=2))
            return 0

        if args.screen_command == "export-r2":
            out = export_reviewer2_blind_csv(db, args.out, pilot_only=args.pilot_only)
            print(json.dumps({"success": True, "path": str(out)}, indent=2))
            return 0

        if args.screen_command == "import-r2":
            res = import_reviewer2_blind_csv(db, args.csv)
            print(json.dumps({"success": True, **res}, indent=2))
            return 0

        if args.screen_command == "export-conflicts":
            out = export_conflicts_csv(db, args.out)
            print(json.dumps({"success": True, "path": str(out)}, indent=2))
            return 0

        if args.screen_command == "ai-screen":
            pico_path = Path(args.pico)
            pico_text = pico_path.read_text(encoding="utf-8") if pico_path.is_file() else args.pico
            screener = AIBatchScreener(pico_criteria=pico_text)
            res = screener.screen_db(db, mode=args.mode, limit=args.limit)
            print(json.dumps({"success": True, "screened_count": len(res), "results": res}, indent=2))
            return 0

        if args.screen_command == "export-audit":
            paths = export_audit_pack(
                db,
                args.audit_dir,
                framework=args.framework,
                strict=args.strict,
                include_flow_diagram=bool(getattr(args, "render_diagram", False)),
            )
            print(json.dumps({"success": True, "files": {k: str(v) for k, v in paths.items()}}, indent=2))
            return 0

        if args.screen_command == "ui":
            import subprocess
            ui_file = Path(__file__).resolve().parent / "screening" / "ui_app.py"
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(ui_file),
                "--server.port",
                str(args.port),
                "--",
                "--db",
                str(args.db),
            ]
            return subprocess.call(cmd)

        print(json.dumps({"error": "No screen subcommand given."}, indent=2))
        return 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_sr(args: argparse.Namespace) -> int:
    """Dispatch the ``sr`` tool group. Network-free and side-effect limited."""
    from meddraft_ai.core.sr_discussion import (
        audit_discussion,
        build_system_command,
        check_numeric_fidelity,
        inventory_project,
        load_spec,
        read_source_texts,
    )

    try:
        if args.sr_command == "inventory":
            inventory = inventory_project(args.paths)
            if args.json:
                print(json.dumps(inventory.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(inventory.to_markdown())
            return 0

        if args.sr_command == "audit":
            text = Path(args.draft).read_text(encoding="utf-8")
            report = audit_discussion(
                text,
                required_outcomes=args.require or None,
                min_words=args.min_words,
                max_words=args.max_words,
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(report.to_markdown())
            return 0 if report.passed else 1

        if args.sr_command == "fidelity":
            draft = Path(args.draft).read_text(encoding="utf-8")
            report = check_numeric_fidelity(
                draft, read_source_texts(args.source, exclude=[args.draft])
            )
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(report.to_markdown())
            return 0 if report.passed else 1

        if args.sr_command == "brief":
            command = build_system_command(load_spec(args.spec))
            if args.out:
                Path(args.out).write_text(command, encoding="utf-8")
                print(json.dumps({"success": True, "path": args.out}, indent=2))
            else:
                print(command)
            return 0

        print(
            json.dumps(
                {
                    "error": "No sr subcommand given. Use inventory, audit, fidelity or brief."
                },
                indent=2,
            )
        )
        return 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_init_project(args: argparse.Namespace) -> int:
    from meddraft_ai.core.project_scaffold import scaffold_project

    try:
        res = scaffold_project(
            args.project_dir,
            args.type,
            title=args.title,
            profile_name=args.profile,
            force=args.force,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_lint_causal(args: argparse.Namespace) -> int:
    from meddraft_ai.core.study_router import StudyRouter
    from meddraft_ai.validation.causal_linter import lint_causal_language

    try:
        draft_text = Path(args.draft).read_text(encoding="utf-8-sig")
        study_type = args.study_type
        if not study_type and args.project_dir:
            study_type = StudyRouter.from_project_dir(args.project_dir, fallback_type="cross-sectional").spec.study_type
        audit_dir = args.audit_dir
        if not audit_dir and args.project_dir:
            audit_dir = str(Path(args.project_dir) / "audit_exports")
        report = lint_causal_language(
            draft_text,
            study_type=study_type or "cross-sectional",
            suggest_rewrites=args.suggest_rewrites,
            audit_dir=audit_dir,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(report.to_markdown())
        return 0 if report.passed else 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_verify_fidelity(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.universal_fidelity import (
        export_fidelity_report,
        verify_universal_fidelity,
    )

    try:
        draft_path = Path(args.draft)
        draft_text = draft_path.read_text(encoding="utf-8-sig")
        stats_json = None
        if args.data_file:
            stats_json = json.loads(Path(args.data_file).read_text(encoding="utf-8-sig"))
        report = verify_universal_fidelity(
            draft_text,
            project_dir=args.project_dir,
            study_type=args.study_type,
            extra_sources=args.source or None,
            stats_json=stats_json,
            exclude_paths=[draft_path],
        )
        if args.out:
            export_fidelity_report(report, args.out)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(report.to_markdown())
        return 0 if report.passed else 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_export_bib(args: argparse.Namespace) -> int:
    from meddraft_ai.export.pandoc_bib_exporter import export_manuscript_with_bib

    try:
        res = export_manuscript_with_bib(
            args.draft,
            args.out_dir,
            db_path=args.db,
            zotero_bib=args.zotero_bib,
            reference_report=args.ref_report,
            csl_path=args.csl,
            include_all_unique=args.all_unique,
            compile_docx=not args.no_docx,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_viva_check(args: argparse.Namespace) -> int:
    from meddraft_ai.agents.specialists import VivaExaminerSpecialist
    from meddraft_ai.core.study_router import StudyRouter

    try:
        router = StudyRouter.from_project_dir(args.project_dir, fallback_type="thesis")
        examiner = VivaExaminerSpecialist(study_router=router)
        res = examiner.examine(
            args.project_dir,
            chapter_files=args.chapters or None,
            num_questions=args.questions,
            invoke_llm=not args.deterministic_only,
        )
        out_payload = {
            "success": True,
            "project_dir": res["project_dir"],
            "profile_id": res["profile_id"],
            "chapter_count": res["chapter_count"],
            "consistency_warnings": res["consistency_warnings"],
            "structural_gaps": res["structural_gaps"],
            "examiner_report": res["examiner_report"],
        }
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".json":
                out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                lines = [
                    f"# Viva Voce Dossier ({res['profile_id']})",
                    "",
                    f"- Chapters scanned: {res['chapter_count']}",
                    f"- Consistency warnings: {len(res['consistency_warnings'])}",
                    f"- Structural gaps: {len(res['structural_gaps'])}",
                    "",
                ]
                if res["consistency_warnings"]:
                    lines.append("## Consistency Warnings")
                    lines.extend(f"- {w}" for w in res["consistency_warnings"])
                    lines.append("")
                if res["structural_gaps"]:
                    lines.append("## Structural Gaps")
                    lines.extend(f"- {g}" for g in res["structural_gaps"])
                    lines.append("")
                if res["examiner_report"]:
                    lines.append(res["examiner_report"])
                out_path.write_text("\n".join(lines), encoding="utf-8")
        print(json.dumps(out_payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_audit_integrity(args: argparse.Namespace) -> int:
    from meddraft_ai.core.safe_ops import diff_entities_and_pvalues
    from meddraft_ai.validation.claim_ledger import ClaimLedger, audit_retired_phrases
    from meddraft_ai.validation.claim_linter import lint_claims
    from meddraft_ai.validation.forensic_governance import ReadDepthLog
    from meddraft_ai.validation.manuscript_integrity import audit_manuscript_integrity

    try:
        draft_text = Path(args.draft).read_text(encoding="utf-8-sig")
        audit_dir = args.audit_dir
        if not audit_dir and args.project_dir:
            audit_dir = str(Path(args.project_dir) / "audit_exports")

        integrity = audit_manuscript_integrity(
            draft_text,
            allow_abstract_citations=args.allow_abstract_citations,
            check_order_of_appearance=args.check_order,
            check_clusters=args.check_clusters,
            max_refs_per_sentence=args.max_refs_per_sentence,
            check_placeholders=args.check_placeholders,
        )
        ledger = ClaimLedger.load(args.ledger) if getattr(args, "ledger", None) else None
        read_log = ReadDepthLog.load(args.read_log) if getattr(args, "read_log", None) else None
        claims = lint_claims(
            draft_text,
            execution_id=args.execution_id,
            ledger=ledger,
            audit_dir=audit_dir,
            read_log=read_log,
        )

        extra_reports: list[dict[str, Any]] = []
        retired_rep = None
        if getattr(args, "retired_claims", None):
            raw_ret = json.loads(Path(args.retired_claims).read_text(encoding="utf-8-sig"))
            ret_items = raw_ret if isinstance(raw_ret, list) else list(raw_ret.get("retired_claims") or [])
            retired_rep = audit_retired_phrases(draft_text, ret_items)
            extra_reports.append(retired_rep.to_dict())

        entity_drift = None
        if getattr(args, "baseline", None):
            base_text = Path(args.baseline).read_text(encoding="utf-8-sig")
            entity_drift = diff_entities_and_pvalues(base_text, draft_text)
            extra_reports.append(entity_drift.to_dict())

        verdicts = [integrity.verdict, claims.verdict] + [r["verdict"] for r in extra_reports]
        if "FAIL" in verdicts:
            verdict = "FAIL"
        elif all(v == "VACUOUS" for v in verdicts):
            verdict = "VACUOUS"
        else:
            verdict = "PASS"

        payload: dict[str, Any] = {
            "verdict": verdict,
            "passed": verdict != "FAIL",
            "manuscript_integrity": integrity.to_dict(),
            "claim_lint": claims.to_dict(),
        }
        if retired_rep is not None:
            payload["retired_claims"] = retired_rep.to_dict()
        if entity_drift is not None:
            payload["entity_drift"] = entity_drift.to_dict()

        if audit_dir:
            out = Path(audit_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "manuscript_integrity_report.json").write_text(
                json.dumps(integrity.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            parts = [integrity.to_markdown(), claims.to_markdown()]
            if retired_rep is not None:
                parts.append(retired_rep.to_markdown())
            if entity_drift is not None:
                parts.append(f"## Entity Drift Gate\n- **Verdict**: `{entity_drift.verdict}`")
            print("\n".join(parts))
        return 1 if verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_check_drift(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.claim_ledger import (
        AnalysisSetRegistry,
        ClaimLedger,
        audit_analysis_sets,
        audit_cross_document_drift,
        audit_retired_phrases,
        audit_single_manuscript_cross_section_drift,
        load_analysis_sets,
    )

    try:
        files: dict[str, str] = {}
        for item in args.file or []:
            if "=" in item:
                label, fpath = item.split("=", 1)
            else:
                label, fpath = Path(item).stem, item
            files[label.strip()] = Path(fpath.strip()).read_text(encoding="utf-8-sig")

        ledger = ClaimLedger.load(args.ledger) if args.ledger else None
        retired_items: list[Any] = []
        if getattr(args, "retired_claims", None):
            raw_ret = json.loads(Path(args.retired_claims).read_text(encoding="utf-8-sig"))
            retired_items = raw_ret if isinstance(raw_ret, list) else list(raw_ret.get("retired_claims") or [])

        retired_report = None
        if getattr(args, "single_manuscript", None):
            ms_text = Path(args.single_manuscript).read_text(encoding="utf-8-sig")
            drift = audit_single_manuscript_cross_section_drift(
                ms_text,
                ledger=ledger,
                retired_claims=retired_items,
            )
            if not files:
                files = {"manuscript": ms_text}
        else:
            drift = audit_cross_document_drift(files, ledger=ledger)
            if retired_items and files:
                retired_report = audit_retired_phrases(files, retired_items)

        analysis_report = None
        registry = None
        if args.analysis_sets:
            raw_sets = json.loads(Path(args.analysis_sets).read_text(encoding="utf-8-sig"))
            registry = AnalysisSetRegistry.from_mapping(raw_sets)
        elif args.project_dir:
            registry = load_analysis_sets(args.project_dir)

        if registry is not None and registry.unanalyzed_items and files:
            analysis_report = audit_analysis_sets(files, registry)

        overall_fail = (
            drift.verdict == "FAIL"
            or (analysis_report is not None and analysis_report.verdict == "FAIL")
            or (retired_report is not None and retired_report.verdict == "FAIL")
        )
        all_vacuous = (
            drift.verdict == "VACUOUS"
            and (analysis_report is None or analysis_report.verdict == "VACUOUS")
            and (retired_report is None or retired_report.verdict == "VACUOUS")
        )
        overall_verdict = "FAIL" if overall_fail else ("VACUOUS" if all_vacuous else "PASS")
        payload: dict[str, Any] = {
            "verdict": overall_verdict,
            "passed": overall_verdict != "FAIL",
            "drift": drift.to_dict(),
            "analysis_sets": analysis_report.to_dict() if analysis_report else None,
        }
        if retired_report is not None:
            payload["retired_claims"] = retired_report.to_dict()
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            md_parts = [drift.to_markdown()]
            if retired_report is not None:
                md_parts.append(retired_report.to_markdown())
            print("\n".join(md_parts))
        return 1 if overall_verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_check_entity_drift(args: argparse.Namespace) -> int:
    from meddraft_ai.core.safe_ops import diff_entities_and_pvalues

    try:
        base_text = Path(args.baseline).read_text(encoding="utf-8-sig")
        edit_text = Path(args.edited).read_text(encoding="utf-8-sig")
        report = diff_entities_and_pvalues(
            base_text,
            edit_text,
            ignore_entities=args.ignore or [],
        )
        payload = report.to_dict()
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            lines = [
                "## Entity & P-Value Drift Check",
                f"- **Verdict**: `{report.verdict}`",
                f"- **Checked entities**: `{report.checked_entities}`, **Checked P-values**: `{report.checked_pvalues}`",
                f"- **Lost entities**: {report.lost_entities}",
                f"- **Spurious entities**: {report.spurious_entities}",
                f"- **Lost P-values**: {report.lost_pvalues}",
                f"- **Spurious P-values**: {report.spurious_pvalues}",
            ]
            print("\n".join(lines))
        return 1 if report.verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_check_ledger_math(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.claim_ledger import (
        ClaimLedger,
        validate_batch_partition_ledger,
        validate_claim_provenance,
        verify_derived_numbers,
    )

    try:
        if not args.derived and not args.partition and not args.ledger:
            raise ValueError("Specify at least one of --derived, --partition, or --ledger.")

        sub_verdicts: list[str] = []
        payload: dict[str, Any] = {}

        if args.derived:
            raw_der = json.loads(Path(args.derived).read_text(encoding="utf-8-sig"))
            specs = raw_der if isinstance(raw_der, list) else list(raw_der.get("specs") or [])
            der_rep = verify_derived_numbers(specs)
            payload["derived"] = der_rep
            sub_verdicts.append(der_rep["verdict"])

        if args.partition:
            part_spec = json.loads(Path(args.partition).read_text(encoding="utf-8-sig"))
            part_rep = validate_batch_partition_ledger(
                declared_total=int(part_spec.get("declared_total", 0)),
                buckets=part_spec.get("buckets") or {},
                expected_ids=part_spec.get("expected_ids"),
                tool_citation_cap=part_spec.get("tool_citation_cap"),
                schema_items=part_spec.get("schema_items"),
                id_key=str(part_spec.get("id_key") or "id"),
            )
            payload["partition"] = part_rep
            sub_verdicts.append(part_rep["verdict"])

        if args.ledger:
            ledger = ClaimLedger.load(args.ledger)
            ret_texts = (
                json.loads(Path(args.retrieved_texts).read_text(encoding="utf-8-sig"))
                if args.retrieved_texts
                else None
            )
            prov_rep = validate_claim_provenance(ledger, retrieved_texts=ret_texts)
            payload["provenance"] = prov_rep
            sub_verdicts.append(prov_rep["verdict"])

        if "FAIL" in sub_verdicts:
            verdict = "FAIL"
        elif all(v == "VACUOUS" for v in sub_verdicts):
            verdict = "VACUOUS"
        else:
            verdict = "PASS"

        payload["verdict"] = verdict
        payload["passed"] = verdict != "FAIL"

        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"## Ledger Math & Provenance Check\n- **Verdict**: `{verdict}`")
        return 1 if verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_triage_audit(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.forensic_governance import triage_audit_replies

    try:
        raw_rep = json.loads(Path(args.replies).read_text(encoding="utf-8-sig"))
        replies = raw_rep if isinstance(raw_rep, list) else list(raw_rep.get("replies") or [])

        expected_ids: Optional[list[str]] = None
        if args.expected_ids:
            ep = Path(args.expected_ids)
            if ep.is_file():
                raw_ids = json.loads(ep.read_text(encoding="utf-8-sig"))
                expected_ids = (
                    [str(x) for x in raw_ids]
                    if isinstance(raw_ids, list)
                    else [str(x) for x in (raw_ids.get("expected_ids") or [])]
                )
            else:
                expected_ids = [tok.strip() for tok in args.expected_ids.split(",") if tok.strip()]

        ret_texts = (
            json.loads(Path(args.retrieved_texts).read_text(encoding="utf-8-sig"))
            if args.retrieved_texts
            else None
        )
        report = triage_audit_replies(
            replies,
            expected_ids=expected_ids,
            retrieved_texts=ret_texts,
            max_confirmed_rate=args.max_confirmed_rate,
        )
        payload = report.to_dict()
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(report.to_markdown())
        return 1 if report.verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_validate_forensic_schema(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.observational_forensics import validate_forensic_schema

    try:
        raw = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
        records = raw if isinstance(raw, list) else [raw]
        results = [validate_forensic_schema(r, args.schema) for r in records]
        all_valid = all(r["valid"] for r in results)
        payload = {
            "schema": args.schema,
            "valid": all_valid,
            "checked_count": len(results),
            "results": results,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if all_valid else 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_check_observational_forensics(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.observational_forensics import (
        audit_ols_diagnostics_and_sensitivity,
        audit_subgroup_and_collider_inference,
        audit_typed_claims,
        evaluate_stochastic_stability,
        run_reproduction_harness,
        validate_typed_result_records,
        verify_ols_power_claim,
    )

    try:
        if not any(
            getattr(args, attr, None)
            for attr in ("typed_claims", "typed_results", "reproduction", "stochastic", "subgroup", "ols_power", "diagnostics")
        ):
            raise ValueError("Specify at least one observational forensics input JSON flag.")

        draft_text = Path(args.draft).read_text(encoding="utf-8-sig") if getattr(args, "draft", None) else ""
        payload: dict[str, Any] = {}
        verdicts: list[str] = []

        if args.typed_claims:
            raw_tc = json.loads(Path(args.typed_claims).read_text(encoding="utf-8-sig"))
            if isinstance(raw_tc, list):
                res_tc = audit_typed_claims(raw_tc, manuscript_text=draft_text)
            else:
                res_tc = audit_typed_claims(
                    raw_tc.get("claims") or [],
                    manuscript_text=draft_text or str(raw_tc.get("manuscript_text") or ""),
                    tool_lookups=raw_tc.get("tool_lookups") or [],
                    software_manifest=raw_tc.get("software_manifest") or [],
                    clustering_stats=raw_tc.get("clustering_stats"),
                )
            payload["typed_claims"] = res_tc
            verdicts.append(res_tc["verdict"])

        if args.typed_results:
            raw_tr = json.loads(Path(args.typed_results).read_text(encoding="utf-8-sig"))
            if isinstance(raw_tr, list):
                res_tr = validate_typed_result_records(raw_tr)
            else:
                res_tr = validate_typed_result_records(
                    raw_tr.get("records") or [],
                    table_pair_claims=raw_tr.get("table_pair_claims") or [],
                )
            payload["typed_results"] = res_tr
            verdicts.append(res_tr["verdict"])

        if args.reproduction:
            raw_rep = json.loads(Path(args.reproduction).read_text(encoding="utf-8-sig"))
            if isinstance(raw_rep, list):
                rep_res = run_reproduction_harness(raw_rep)
            else:
                rep_res = run_reproduction_harness(
                    raw_rep.get("items") or [],
                    claimed_exact=bool(raw_rep.get("claimed_exact", False)),
                )
            payload["reproduction"] = rep_res.to_dict()
            verdicts.append(rep_res.verdict)

        if args.stochastic:
            raw_st = json.loads(Path(args.stochastic).read_text(encoding="utf-8-sig"))
            parsed_runs = {int(k): v for k, v in (raw_st.get("seed_runs") or {}).items()}
            st_res = evaluate_stochastic_stability(
                parsed_runs,
                b_draws=int(raw_st.get("b_draws", 0)),
                alpha=float(raw_st.get("alpha", 0.05)),
                min_b_draws=int(raw_st.get("min_b_draws", 100_000)),
                min_seeds=int(raw_st.get("min_seeds", 5)),
                adjust=raw_st.get("adjust", "bh"),
                claimed_surviving_count=raw_st.get("claimed_surviving_count"),
                labels=raw_st.get("labels") or (),
            )
            payload["stochastic"] = st_res.to_dict()
            verdicts.append(st_res.verdict)

        if args.subgroup:
            raw_sg = json.loads(Path(args.subgroup).read_text(encoding="utf-8-sig"))
            sg_res = audit_subgroup_and_collider_inference(
                claim_text=str(raw_sg.get("claim_text") or ""),
                strata=raw_sg.get("strata") or [],
                interaction_p=raw_sg.get("interaction_p"),
                stratifier_exposure_p=raw_sg.get("stratifier_exposure_p"),
                stratifier_exposure_or=raw_sg.get("stratifier_exposure_or"),
                stratifier_exposure_ci=tuple(raw_sg["stratifier_exposure_ci"]) if raw_sg.get("stratifier_exposure_ci") else None,
                alpha=float(raw_sg.get("alpha", 0.05)),
            )
            payload["subgroup"] = sg_res
            verdicts.append(sg_res["verdict"])

        if args.ols_power:
            raw_pw = json.loads(Path(args.ols_power).read_text(encoding="utf-8-sig"))
            pw_res = verify_ols_power_claim(
                n_obs=int(raw_pw["n_obs"]),
                n_predictors=int(raw_pw["n_predictors"]),
                claimed_min_power=float(raw_pw.get("claimed_min_power", 0.80)),
                f2_values=raw_pw.get("f2_values") or (0.02, 0.05),
                alpha=float(raw_pw.get("alpha", 0.05)),
                scope=raw_pw.get("scope", "both"),
            )
            payload["ols_power"] = pw_res
            verdicts.append(pw_res["verdict"])

        if args.diagnostics:
            raw_dg = json.loads(Path(args.diagnostics).read_text(encoding="utf-8-sig"))
            dg_res = audit_ols_diagnostics_and_sensitivity(
                diagnostics=raw_dg.get("diagnostics"),
                reported_robust_se=bool(raw_dg.get("reported_robust_se", False)),
                identified_fragilities=raw_dg.get("identified_fragilities") or (),
                sensitivity_analyses=raw_dg.get("sensitivity_analyses") or (),
                subscales=raw_dg.get("subscales") or (),
            )
            payload["diagnostics"] = dg_res
            verdicts.append(dg_res["verdict"])

        if "FAIL" in verdicts:
            verdict = "FAIL"
        elif "BORDERLINE" in verdicts:
            verdict = "BORDERLINE"
        elif all(v == "VACUOUS" for v in verdicts):
            verdict = "VACUOUS"
        else:
            verdict = "PASS"

        payload["verdict"] = verdict
        payload["passed"] = verdict not in {"FAIL"}

        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 1 if verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_check_document_forensics(args: argparse.Namespace) -> int:
    import csv

    from meddraft_ai.validation.document_forensics import (
        AnalysisTimeline,
        AnalysisTimelineEntry,
        CleaningRuleEntry,
        DataCleaningLog,
        audit_cleaning_log_against_methods,
        audit_docx_pagination_and_strobe,
        audit_ethics_and_pii_governance,
        audit_inline_ranges_and_fractions,
        audit_reference_retrieval_tiers,
        audit_request_coverage,
        diff_markdown_tables,
        evaluate_signoff_readiness,
        lint_provenance_and_timeline,
        quarantine_third_party_text,
        scan_generic_placeholders,
        verify_abstract_word_count,
    )

    try:
        draft_text = Path(args.draft).read_text(encoding="utf-8-sig") if args.draft else ""
        payload: dict[str, Any] = {}
        verdicts: list[str] = []

        if draft_text:
            rng_res = audit_inline_ranges_and_fractions(draft_text)
            payload["inline_ranges"] = rng_res
            verdicts.append(rng_res["verdict"])

            ph_res = scan_generic_placeholders(draft_text)
            payload["placeholders"] = ph_res
            verdicts.append(ph_res["verdict"])

            abs_res = verify_abstract_word_count(draft_text, claimed_word_count=args.claimed_abstract_words)
            payload["abstract_word_count"] = abs_res
            verdicts.append(abs_res["verdict"])

        if args.baseline and draft_text:
            base_text = Path(args.baseline).read_text(encoding="utf-8-sig")
            tbl_res = diff_markdown_tables(
                base_text,
                draft_text,
                claim_byte_identical=bool(args.claim_tables_identical),
            )
            payload["table_diff"] = tbl_res
            verdicts.append(tbl_res["verdict"])

        if args.timeline or draft_text:
            tl_obj = None
            if args.timeline:
                raw_tl = json.loads(Path(args.timeline).read_text(encoding="utf-8-sig"))
                entries = [
                    AnalysisTimelineEntry(**e) for e in (raw_tl.get("entries") or [])
                ]
                tl_obj = AnalysisTimeline(str(raw_tl.get("data_first_viewed_at") or ""), entries)
            prov_res = lint_provenance_and_timeline(draft_text, timeline=tl_obj)
            payload["provenance_timeline"] = prov_res
            verdicts.append(prov_res["verdict"])

        if args.third_party:
            tp_text = Path(args.third_party).read_text(encoding="utf-8-sig")
            tx_msgs: list[str] = []
            if args.transcript:
                tx_raw = Path(args.transcript).read_text(encoding="utf-8-sig")
                try:
                    loaded_tx = json.loads(tx_raw)
                    tx_msgs = [str(x) for x in loaded_tx] if isinstance(loaded_tx, list) else [tx_raw]
                except json.JSONDecodeError:
                    tx_msgs = tx_raw.splitlines()
            q_res = quarantine_third_party_text(tp_text, transcript_messages=tx_msgs)
            payload["third_party_quarantine"] = q_res
            verdicts.append(q_res["verdict"])

        if args.cleaning_log:
            raw_cl = json.loads(Path(args.cleaning_log).read_text(encoding="utf-8-sig"))
            cl_entries = [CleaningRuleEntry(**e) for e in (raw_cl if isinstance(raw_cl, list) else raw_cl.get("entries") or [])]
            cl_res = audit_cleaning_log_against_methods(DataCleaningLog(cl_entries), draft_text)
            payload["cleaning_log"] = cl_res
            verdicts.append(cl_res["verdict"])

        if args.csv:
            with Path(args.csv).open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                headers = list(reader.fieldnames or [])
                sample_rows = [row for _, row in zip(range(20), reader)]
            eth_res = audit_ethics_and_pii_governance(
                draft_text,
                csv_headers=headers,
                csv_sample_rows=sample_rows,
                pii_irb_covered=bool(args.pii_irb_covered),
            )
            payload["ethics_pii"] = eth_res
            verdicts.append(eth_res["verdict"])

        if args.strobe or args.docx:
            strobe_text = Path(args.strobe).read_text(encoding="utf-8-sig") if args.strobe else ""
            st_res = audit_docx_pagination_and_strobe(strobe_text, docx_path=args.docx)
            payload["docx_strobe"] = st_res
            verdicts.append(st_res["verdict"])

        if args.request_items and draft_text:
            req_items = json.loads(Path(args.request_items).read_text(encoding="utf-8-sig"))
            req_res = audit_request_coverage(req_items, draft_text)
            payload["request_coverage"] = req_res
            verdicts.append(req_res["verdict"])

        if args.ref_tiers:
            ref_items = json.loads(Path(args.ref_tiers).read_text(encoding="utf-8-sig"))
            rt_res = audit_reference_retrieval_tiers(ref_items)
            payload["reference_tiers"] = rt_res
            verdicts.append(rt_res["verdict"])

        if args.open_blockers is not None and draft_text:
            bp = Path(args.open_blockers)
            if bp.is_file():
                b_list = json.loads(bp.read_text(encoding="utf-8-sig"))
            else:
                b_list = [x.strip() for x in args.open_blockers.split(",") if x.strip()]
            sg_res = evaluate_signoff_readiness(draft_text, open_blockers=b_list)
            payload["signoff"] = sg_res
            verdicts.append(sg_res["verdict"])

        if not verdicts:
            raise ValueError("Provide --draft or at least one forensic input file for check-document-forensics.")

        if "FAIL" in verdicts:
            verdict = "FAIL"
        elif all(v == "VACUOUS" for v in verdicts):
            verdict = "VACUOUS"
        else:
            verdict = "PASS"

        payload["verdict"] = verdict
        payload["passed"] = verdict != "FAIL"

        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 1 if verdict == "FAIL" else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_export_appraisal(args: argparse.Namespace) -> int:
    from meddraft_ai.appraisal.common import AppraisalComparisonReport
    from meddraft_ai.appraisal.inspect_sr import InspectSRStudyResult
    from meddraft_ai.appraisal.plots import export_appraisal_figures
    from meddraft_ai.appraisal.rob2 import RoB2Result
    from meddraft_ai.appraisal.robins_i import RobinsIResult
    from meddraft_ai.export.appraisal_exporters import (
        export_appraisal_docx,
        export_appraisal_workbook,
    )

    try:
        proj = Path(args.project_dir)
        tool_norm = (args.tool or "rob2").strip().lower().replace("-", "_")
        meta_filename_map = {
            "rob2": "rob2_results.json",
            "robins_i": "robins_i_results.json",
            "inspect_sr": "inspect_sr_results.json",
        }
        meta_filename = meta_filename_map.get(tool_norm, "robins_i_results.json")
        meta_path = proj / "meta" / meta_filename
        if not meta_path.is_file():
            raise FileNotFoundError(f"Appraisal meta JSON not found: {meta_path}")
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        raw_results = raw_meta.get("results") or []
        model_cls_map = {
            "rob2": RoB2Result,
            "robins_i": RobinsIResult,
            "inspect_sr": InspectSRStudyResult,
        }
        model_cls = model_cls_map.get(tool_norm, RobinsIResult)
        results = [model_cls.model_validate(r) for r in raw_results]

        out_dir = Path(args.out_dir) if args.out_dir else (proj / "outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = proj / "outputs" / "figures"

        conflicts_rep = None
        if args.conflicts_json:
            c_raw = json.loads(Path(args.conflicts_json).read_text(encoding="utf-8-sig"))
            conflicts_rep = AppraisalComparisonReport.model_validate(c_raw)

        xlsx_path = export_appraisal_workbook(
            results,
            tool=tool_norm,  # type: ignore[arg-type]
            out_path=out_dir / f"{tool_norm}_workbook.xlsx",
            conflicts_report=conflicts_rep,
        )
        docx_path = export_appraisal_docx(
            results,
            tool=tool_norm,  # type: ignore[arg-type]
            out_path=out_dir / f"{tool_norm}_appendix.docx",
        )
        fig_paths = export_appraisal_figures(
            results,
            tool=tool_norm,  # type: ignore[arg-type]
            figures_dir=figures_dir,
        )

        print(
            json.dumps(
                {
                    "success": True,
                    "tool": tool_norm,
                    "count": len(results),
                    "xlsx_path": str(xlsx_path),
                    "docx_path": str(docx_path),
                    "figures": {k: str(v) for k, v in fig_paths.items()},
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_import_rob2_xlsm(args: argparse.Namespace) -> int:
    from meddraft_ai.appraisal.rob2 import export_rob2_outputs, import_rob2_xlsm

    try:
        proj = Path(args.project_dir)
        meta_path = proj / "meta" / "rob2_results.json"
        csv_path = proj / "audit_exports" / "rob2_review.csv"
        imported = import_rob2_xlsm(
            args.xlsm,
            sheet_name=args.sheet,
            save_meta_path=meta_path,
        )
        saved_meta, saved_csv = export_rob2_outputs(
            imported,
            meta_path=meta_path,
            csv_path=csv_path,
        )
        print(
            json.dumps(
                {
                    "success": True,
                    "count": len(imported),
                    "meta_path": str(saved_meta),
                    "csv_path": str(saved_csv),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _load_comparable_inputs(path: Path, tool_norm: str) -> list[Any]:
    from meddraft_ai.appraisal.rob2 import import_rob2_xlsm

    if path.suffix.lower() in {".xlsm", ".xlsx"} and tool_norm == "rob2":
        return import_rob2_xlsm(path)
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return raw
    if tool_norm == "grade" and isinstance(raw, dict) and "profiles" in raw:
        return list(raw.get("profiles") or [])
    return list(raw.get("results") or raw.get("profiles") or [])


def _run_compare_appraisal(args: argparse.Namespace) -> int:
    from meddraft_ai.appraisal.common import (
        adjudicate_appraisal_conflicts,
        compare_appraisal_reviewers,
    )
    from meddraft_ai.export.appraisal_exporters import export_appraisal_workbook
    from meddraft_ai.export.grade_exporters import export_grade_workbook
    from meddraft_ai.synthesis.grade_engine import GRADEOutcomeProfile

    try:
        tool_norm = (args.tool or "rob2").strip().lower().replace("-", "_")
        r1 = _load_comparable_inputs(Path(args.r1), tool_norm)
        r2 = _load_comparable_inputs(Path(args.r2), tool_norm)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_out = out_dir / f"{tool_norm}_conflicts.csv"
        report = compare_appraisal_reviewers(
            r1,
            r2,
            tool=tool_norm,  # type: ignore[arg-type]
            out_csv=csv_out,
        )

        consensus_out: Path | None = None
        if getattr(args, "adjudicate_json", None):
            adj_raw = json.loads(Path(args.adjudicate_json).read_text(encoding="utf-8-sig"))
            resolutions = adj_raw if isinstance(adj_raw, list) else list(adj_raw.get("resolutions") or [])
            consensus_out = out_dir / f"{tool_norm}_consensus.json"
            report = adjudicate_appraisal_conflicts(
                report,
                resolutions,
                out_consensus_json=consensus_out,
                out_audit_csv=csv_out,
            )

        json_out = out_dir / f"{tool_norm}_conflicts.json"
        json_out.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if tool_norm == "grade":
            typed_profs = [
                p if isinstance(p, GRADEOutcomeProfile) else GRADEOutcomeProfile.model_validate(p)
                for p in r1
            ]
            xlsx_out = export_grade_workbook(
                typed_profs,
                out_dir / "grade_conflicts_review.xlsx",
                conflicts_report=report,
            )
        else:
            xlsx_out = export_appraisal_workbook(
                r1,
                tool=tool_norm,  # type: ignore[arg-type]
                out_path=out_dir / f"{tool_norm}_conflicts_review.xlsx",
                conflicts_report=report,
            )

        payload: dict[str, Any] = {
            "success": True,
            "tool": tool_norm,
            "matched_records": report.matched_records,
            "conflict_count": report.conflict_count,
            "unresolved_conflict_count": report.unresolved_conflict_count,
            "exact_agreement_pct": report.exact_agreement_pct,
            "weighted_kappa": report.weighted_kappa,
            "csv_path": str(csv_out),
            "json_path": str(json_out),
            "xlsx_path": str(xlsx_out),
            "only_in_r1": report.only_in_r1,
            "only_in_r2": report.only_in_r2,
        }
        if consensus_out is not None:
            payload["consensus_json_path"] = str(consensus_out)
        print(json.dumps(payload, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_export_grade(args: argparse.Namespace) -> int:
    from meddraft_ai.appraisal.common import AppraisalComparisonReport
    from meddraft_ai.export.grade_exporters import (
        export_grade_docx,
        export_grade_isof_html,
        export_grade_workbook,
    )
    from meddraft_ai.synthesis.grade_engine import GRADEOutcomeProfile, GRADEPicoHeader
    from meddraft_ai.synthesis.grade_plots import export_grade_figures

    try:
        proj = Path(args.project_dir)
        meta_path = proj / "meta" / "grade_evidence_profile.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"GRADE meta JSON not found: {meta_path}")
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        raw_profs = raw_meta.get("profiles") or raw_meta.get("results") or []
        profiles = [GRADEOutcomeProfile.model_validate(p) for p in raw_profs]

        pico = None
        if getattr(args, "pico_json", None):
            p_raw = json.loads(Path(args.pico_json).read_text(encoding="utf-8-sig"))
            pico = GRADEPicoHeader.model_validate(p_raw)

        conflicts_rep = None
        if getattr(args, "conflicts_json", None):
            c_raw = json.loads(Path(args.conflicts_json).read_text(encoding="utf-8-sig"))
            conflicts_rep = AppraisalComparisonReport.model_validate(c_raw)

        out_dir = Path(args.out_dir) if args.out_dir else (proj / "outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = proj / "outputs" / "figures"

        xlsx_path = export_grade_workbook(
            profiles,
            out_dir / "GRADE_Summary_of_Findings.xlsx",
            pico=pico,
            format_style=args.format,
            conflicts_report=conflicts_rep,
        )
        docx_path = export_grade_docx(
            profiles,
            out_dir / "GRADE_Summary_of_Findings.docx",
            pico=pico,
            format_style=args.format,
        )
        html_path = export_grade_isof_html(
            profiles,
            out_dir / "GRADE_iSoF.html",
            pico=pico,
        )
        fig_paths = export_grade_figures(profiles, figures_dir=figures_dir)

        print(
            json.dumps(
                {
                    "success": True,
                    "count": len(profiles),
                    "format": args.format,
                    "xlsx_path": str(xlsx_path),
                    "docx_path": str(docx_path),
                    "html_path": str(html_path),
                    "figures": {k: str(v) for k, v in fig_paths.items()},
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_prefinalize_gate(args: argparse.Namespace) -> int:
    from meddraft_ai.synthesis.grade_engine import check_prefinalization_pipeline_gate

    try:
        conflicts_list: list[Any] = []
        for cpath in getattr(args, "conflicts_json", None) or []:
            conflicts_list.append(json.loads(Path(cpath).read_text(encoding="utf-8-sig")))

        gate = check_prefinalization_pipeline_gate(
            args.project_dir,
            meta_analysis_completed=not bool(getattr(args, "meta_analysis_pending", False)),
            require_human_verified=bool(getattr(args, "strict_verified", False)),
            conflicts_reports=conflicts_list,
        )
        print(json.dumps({"success": gate["passed"], **gate}, indent=2))
        return 0 if gate["passed"] else 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_pool_meta(args: argparse.Namespace) -> int:
    from meddraft_ai.synthesis.meta_pooling import run_project_meta_pooling

    try:
        raw = json.loads(Path(args.input_json).read_text(encoding="utf-8-sig"))
        specs = raw if isinstance(raw, list) else (raw.get("outcomes") or [raw])
        out = run_project_meta_pooling(specs, args.project_dir, render_plots=not bool(args.no_plots))
        print(json.dumps({"success": True, **out}, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_analyze_dataset(args: argparse.Namespace) -> int:
    import yaml
    from meddraft_ai.synthesis.sap_analyzer import run_sap_analysis

    try:
        sap_p = Path(args.sap_json)
        raw_txt = sap_p.read_text(encoding="utf-8-sig")
        sap_spec = yaml.safe_load(raw_txt) if sap_p.suffix.lower() in {".yaml", ".yml"} else json.loads(raw_txt)
        res = run_sap_analysis(args.csv, sap_spec, project_dir=args.project_dir)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_conveyor(args: argparse.Namespace) -> int:
    from meddraft_ai.core.pipeline_conveyor import (
        assemble_deterministic_review_sections,
        build_appraisal_inputs_from_extractions,
        build_extraction_manifest_from_screening_db,
    )

    try:
        cmd = getattr(args, "conveyor_command", None)
        if cmd == "screening-to-extraction":
            res = build_extraction_manifest_from_screening_db(
                args.db,
                args.out,
                bundle_root=args.bundle_dir,
            )
            print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
            return 0
        if cmd == "extraction-to-appraisal":
            res = build_appraisal_inputs_from_extractions(
                args.extracted_json,
                study_design=args.study_design,
                outcome=args.outcome,
                output_dir=args.out_dir,
            )
            print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
            return 0
        if cmd == "assemble-imrad":
            res = assemble_deterministic_review_sections(
                args.project_dir,
                output_path=args.out,
                title=args.title,
            )
            print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
            return 0
        print(json.dumps({"error": "No conveyor subcommand given. Use screening-to-extraction, extraction-to-appraisal, or assemble-imrad."}, indent=2))
        return 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_export_prisma_diagram(args: argparse.Namespace) -> int:
    from meddraft_ai.screening.db import ScreeningDB
    from meddraft_ai.screening.prisma_plot import render_prisma_flow_diagram

    try:
        if not args.db and not args.stats_json:
            raise ValueError("Specify either --db or --stats-json.")
        src: Any = (
            ScreeningDB(args.db)
            if args.db
            else json.loads(Path(args.stats_json).read_text(encoding="utf-8-sig"))
        )
        fmts = [f.strip() for f in str(args.formats).split(",") if f.strip()]
        written = render_prisma_flow_diagram(
            src,
            args.out,
            framework=args.framework,
            formats=fmts or ("png", "svg"),
            strict=bool(args.strict),
        )
        print(json.dumps({"success": True, "files": [str(p) for p in written]}, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_export_checklist(args: argparse.Namespace) -> int:
    from meddraft_ai.export.equator_exporter import audit_and_export_equator_checklist

    try:
        pages = None
        if args.pdf_pages_json:
            pages = json.loads(Path(args.pdf_pages_json).read_text(encoding="utf-8-sig"))
        res = audit_and_export_equator_checklist(
            args.manuscript,
            guideline=args.guideline,
            output_dir=args.out_dir,
            final_pdf_pages=pages,
        )
        print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_package_submission(args: argparse.Namespace) -> int:
    from meddraft_ai.export.submission_packager import build_submission_package

    try:
        authors = []
        if args.authors_json:
            authors = json.loads(Path(args.authors_json).read_text(encoding="utf-8-sig"))
        res = build_submission_package(
            args.project_dir,
            args.manuscript,
            output_dir=args.out_dir,
            profile_name=args.venue,
            extra_files=args.extra_file or (),
            equator_guideline=args.guideline,
            authors=authors,
            require_clean_compliance=bool(args.strict_compliance),
        )
        print(json.dumps({"success": True, **res}, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _run_rebuttal_audit(args: argparse.Namespace) -> int:
    from meddraft_ai.validation.rebuttal_forensics import audit_and_export_rebuttal

    try:
        res = audit_and_export_rebuttal(
            args.comments,
            args.responses,
            baseline_manuscript=args.baseline,
            revised_manuscript=args.revised,
            output_dir=args.out_dir,
        )
        print(json.dumps({"success": res["passed"], **res}, indent=2, ensure_ascii=False))
        return 0 if res["passed"] else 1
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


def _configure_utf8_output() -> None:
    """Prevent UnicodeEncodeError on Windows consoles (image titles can contain emoji)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_output()
    args = build_parser().parse_args(argv)

    if args.command == "sr":
        return _run_sr(args)
    if args.command == "screen":
        return _run_screen(args)
    if args.command == "sync-overrides":
        return _run_sync_overrides(args)
    if args.command == "extract-template":
        return _run_extract_template(args)
    if args.command == "appraise":
        return _run_appraise(args)
    if args.command == "cca":
        return _run_cca(args)
    if args.command == "grade":
        return _run_grade(args)
    if args.command == "init-project":
        return _run_init_project(args)
    if args.command == "lint-causal":
        return _run_lint_causal(args)
    if args.command == "verify-fidelity":
        return _run_verify_fidelity(args)
    if args.command == "export-bib":
        return _run_export_bib(args)
    if args.command == "viva-check":
        return _run_viva_check(args)
    if args.command == "audit-integrity":
        return _run_audit_integrity(args)
    if args.command == "check-drift":
        return _run_check_drift(args)
    if args.command == "check-entity-drift":
        return _run_check_entity_drift(args)
    if args.command == "check-ledger-math":
        return _run_check_ledger_math(args)
    if args.command == "triage-audit":
        return _run_triage_audit(args)
    if args.command == "validate-forensic-schema":
        return _run_validate_forensic_schema(args)
    if args.command == "check-observational-forensics":
        return _run_check_observational_forensics(args)
    if args.command == "check-document-forensics":
        return _run_check_document_forensics(args)
    if args.command == "export-appraisal":
        return _run_export_appraisal(args)
    if args.command == "import-rob2-xlsm":
        return _run_import_rob2_xlsm(args)
    if args.command == "compare-appraisal":
        return _run_compare_appraisal(args)
    if args.command == "export-grade":
        return _run_export_grade(args)
    if args.command == "prefinalize-gate":
        return _run_prefinalize_gate(args)
    if args.command == "pool-meta":
        return _run_pool_meta(args)
    if args.command == "analyze-dataset":
        return _run_analyze_dataset(args)
    if args.command == "conveyor":
        return _run_conveyor(args)
    if args.command == "export-prisma-diagram":
        return _run_export_prisma_diagram(args)
    if args.command == "export-checklist":
        return _run_export_checklist(args)
    if args.command == "package-submission":
        return _run_package_submission(args)
    if args.command == "rebuttal-audit":
        return _run_rebuttal_audit(args)

    if args.command != "refs":
        print(
            json.dumps(
                {
                    "error": (
                        "Unknown command. Use 'refs', 'sr', 'screen', 'sync-overrides', "
                        "'extract-template', 'appraise', 'cca', 'grade', 'init-project', "
                        "'lint-causal', 'verify-fidelity', 'export-bib', 'viva-check', "
                        "'audit-integrity', 'check-drift', 'check-entity-drift', "
                        "'check-ledger-math', 'triage-audit', 'validate-forensic-schema', "
                        "'check-observational-forensics', 'check-document-forensics', "
                        "'export-appraisal', 'import-rob2-xlsm', 'compare-appraisal', "
                        "'export-grade', 'prefinalize-gate', 'pool-meta', 'analyze-dataset', "
                        "'conveyor', 'export-prisma-diagram', 'export-checklist', "
                        "'package-submission', or 'rebuttal-audit'."
                    )
                },
                indent=2,
            )
        )
        return 1

    try:
        from meddraft_ai.search.research_orchestrator import ResearchOrchestrator
        orchestrator = ResearchOrchestrator()
    except Exception as e:
        print(json.dumps({"error": f"Failed to initialize orchestrator: {e}"}, indent=2))
        return 1

    try:
        if args.refs_command == "deep-search":
            results = orchestrator.deep_search(args.query, limit=args.limit)
            print(json.dumps({"success": True, "count": len(results), "results": results}, indent=2))
        elif args.refs_command == "scholar-search":
            results = orchestrator.search_scholar_stealth(args.query, limit=args.limit)
            print(json.dumps({"success": True, "count": len(results), "results": results}, indent=2))
        elif args.refs_command == "deep-dive":
            result = orchestrator.deep_dive(args.identifier)
            print(json.dumps(result, indent=2))
        elif args.refs_command == "download":
            result = orchestrator.download(args.paper, output_dir=args.output)
            print(json.dumps(result, indent=2))
        elif args.refs_command == "secondary-cite":
            from pathlib import Path
            from meddraft_ai.extraction.secondary_citation import (
                SecondaryCitationExtractor,
            )
            source = args.input
            candidate = Path(source)
            if candidate.exists() and candidate.suffix.lower() == ".pdf":
                from meddraft_ai.extraction.pdf_reader import PDFReader
                text = PDFReader(candidate).read_text()
                meta: dict = {}
                try:
                    meta = PDFReader(candidate).extract_metadata()
                except Exception:
                    meta = {}
                container_meta = {"title": meta.get("title", ""), "author": meta.get("author", "")}
            else:
                text = source
                container_meta = {}
            traced = SecondaryCitationExtractor.extract(
                text,
                container_meta=container_meta,
                citation_style=args.style,
                max_claims=args.max,
            )
            if args.markdown:
                print(SecondaryCitationExtractor.extract_to_markdown(
                    text, container_meta, args.style, args.max
                ))
            else:
                print(json.dumps(
                    {"success": True, "count": len(traced),
                     "results": [c.to_dict() for c in traced]},
                    indent=2, default=str,
                ))
        elif args.refs_command == "trials-search":
            results = orchestrator.search_trials(
                query=args.term,
                condition=args.condition,
                intervention=args.intervention,
                phase=args.phase,
                status=args.status,
                limit=args.limit,
            )
            print(json.dumps({"success": True, "count": len(results), "results": results}, indent=2))
        elif args.refs_command == "trials-get":
            print(json.dumps(orchestrator.get_trial(args.nct_id), indent=2))
        elif args.refs_command == "plan-angles":
            from meddraft_ai.search.search_planner import plan_search_angles
            print(json.dumps(
                {"success": True, "angles": plan_search_angles(args.query)},
                indent=2,
            ))
        elif args.refs_command == "image-search":
            from meddraft_ai.search.image_search import render_markdown, search_images

            result = search_images(
                args.query,
                num_results=args.limit,
                provider_order=args.provider_order,
                allow_fallback=not args.no_fallback,
                use_quota=not args.no_quota,
                safe_search=args.safe_search,
                capture_screenshot=args.screenshot is not None,
                screenshot_path=(
                    None if args.screenshot in (None, "auto") else args.screenshot
                ),
                required_terms=args.require_term,
                exclude_terms=args.exclude_term,
                preferred_hosts=args.prefer_host,
            )
            if args.markdown:
                print(render_markdown(result, include_source=args.with_source)
                      or result.get("error") or "No images found.")
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("success") else 1
        elif args.refs_command == "image-providers":
            from meddraft_ai.search.image_search import get_provider_status

            statuses = get_provider_status()
            if args.json:
                print(json.dumps({"providers": statuses}, indent=2, ensure_ascii=False))
            else:
                lines = []
                for status in statuses:
                    if status["configured"]:
                        state = (
                            "available"
                            if status["provider"] == "browser"
                            else "credentials set"
                        )
                    else:
                        state = f"missing {status['missing']}"
                    quota = status["quota"]
                    if quota["limit"] is None:
                        usage = "no API quota"
                    else:
                        reset = (quota.get("reset_at") or "")[:10]
                        usage = (
                            f"{quota['used']}/{quota['limit']} used, "
                            f"{quota['remaining']} left, resets {reset}"
                        )
                    lines.append(f"{status['provider']}: {state} | {usage}")
                lines = [
                    line + (" | legacy" if status.get("legacy") else "")
                    for line, status in zip(lines, statuses)
                ]
                print("\n".join(lines))
            return 0
        else:
            print(json.dumps({"error": "No refs subcommand given. Use deep-search, scholar-search, deep-dive, download, secondary-cite, trials-search, trials-get, plan-angles, image-search or image-providers."}, indent=2))
            return 1
    except Exception as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
