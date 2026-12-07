# ClinSynth-Suite Architecture

ClinSynth-Suite (derived from MedDraft_AI) is a local-first, deterministic, auditable Python framework for end-to-end medical research synthesis and manuscript preparation across **6 core study formats**:

1. `systematic` — Systematic Reviews & Meta-Analyses (PRISMA 2020 / Cochrane MECIR / GRADE / INSPECT-SR)
2. `umbrella` — Overviews of Reviews (PRIOR / AMSTAR 2 / ROBIS / Corrected Covered Area)
3. `scoping` — Scoping Reviews (PRISMA-ScR)
4. `narrative` — Narrative Reviews (SANRA / Critical Literature Synthesis)
5. `cross-sectional` — Cross-Sectional & Web-Survey Observational Studies (STROBE / CHERRIES / SAP)
6. `thesis` — University Medical Theses & Dissertations (Institutional Chapter Checkpointing & Viva Audits)

---

## Dual-Role Routing & Zero-Hallucination Design

- **Model Routing (`meddraft_ai/core/model_router.py`):**
  - `EXTRACTION_MODEL` (`gpt-5.4` / extraction-tier) handles high-recall screening, template extraction, INSPECT-SR/RoB/ROBINS-I quote extraction, and post-draft verification.
  - `WRITING_MODEL` (`claude-sonnet-4-6` / prose-tier) drafts narrative prose, Discussion, and on-demand humanization only from locked, verified `meta/` outputs and grounded extractions.
- **Zero Numeric Invention Policy:** LLMs never compute pooled statistics, heterogeneity, regression coefficients, RoB algorithm ratings, GRADE certainty levels, PRISMA counts, or SHA-256 manifests. All quantitative computation and decision trees live in deterministic Python engines backed by Pydantic schemas, SciPy, NumPy, pandas, openpyxl, python-docx, and Matplotlib (`Agg`).

---

## End-to-End Stage Map

| Stage | Modules | Responsibilities & Key Outputs |
|---|---|---|
| **Stage 0: Screening & Flow** | `meddraft_ai/screening/` (`db.py`, `importers.py`, `deduplicator.py`, `active_screener.py`, `prisma_exporter.py`, `prisma_plot.py`, `audit_sync.py`, `ui_app.py`) | SQLite state machine, RIS/NBIB/CSV/JSON multi-source ingestion, 4-pass dedup + NCT links, Cohen's kappa pilot gate, ASReview prioritization, 8 human-auditable CSVs, 300-DPI PNG / vector SVG PRISMA 2020 / ScR / PRIOR flow diagrams, two-way human override firewall (`sync-overrides`). |
| **Stage 0.5 & 1: Bundles & Extraction** | `meddraft_ai/extraction/` (`study_bundle.py`, `parse_cache.py`, `template_extractor.py`, `grounding_verifier.py`, `secondary_citation.py`) | Legal Open-Access PDF resolution (Europe PMC & Unpaywall only), multi-file study bundles (primary PDF + DOCX/CSV/XLSX/PDF supplements + errata + registry JSON), SHA-256 Docling/PDF parse cache, verbatim quote verification (`extracted_studies.json`, `extraction_review.csv`). |
| **Stage 2: Trustworthiness & Critical Appraisal** | `meddraft_ai/appraisal/` (`rob2.py`, `robins_i.py`, `inspect_sr.py`, `inspect_sr_forensics.py`, `jbi_nos.py`, `amstar2_robis.py`, `common.py`, `plots.py`) | Official Cochrane RoB 2 (85-column `ROB2_IRPG_beta_v9.xlsm` parity), ROBINS-I V2 (Nov 2025, 6-domain follow-up + confounding table + early Critical gate), INSPECT-SR v1.1.2 (21 checks, GRIM/GRIMMER/Carlisle-Stouffer/tortured-phrase forensics, strict/inclusive partitions), JBI/NOS, AMSTAR 2 / ROBIS, dual-reviewer reconciliation (`#FF9696` conflicts), traffic-light & summary plots. |
| **Stage 2.5 & 3: Statistical Synthesis & GRADE** | `meddraft_ai/synthesis/` (`meta_pooling.py`, `meta_plots.py`, `sap_analyzer.py`, `observational_stats.py`, `cca.py`, `grade_engine.py`, `grade_stats.py`, `grade_plots.py`) | Deterministic fixed/random meta-analysis (`OR`, `RR`, `HR`, `RD`, `MD`, `SMD`; Mantel-Haenszel & IV; `DL`, `PM`, `REML` $\tau^2$; HKSJ CIs; 95% PI; LOO; Subgroup $Q_{\text{between}}$; Egger/Peters) + forest/funnel plots; SAP-driven observational analyzer (Arabic-Indic cleaning, exclusions, Cronbach $\alpha$ reverse-scoring, Table 1, OLS HC3/VIF, Logistic, Firth penalized, Modified Poisson sandwich SEs); CCA overlap matrix; GRADE Book 2026 & Guidance 42 SoF engine + iSoF/DOCX/XLSX exports. |
| **Stage 4 & 4.5: Conveyor, Drafting & Frozen Blocks** | `meddraft_ai/core/` (`pipeline_conveyor.py`, `frozen_rewrite.py`, `study_router.py`, `skill_registry.py`, `sr_discussion.py`, `thesis_state.py`, `safe_ops.py`) & `main.py` | End-to-end JSON conveyor (`screening.db` -> extraction manifest -> RoB 2 / ROBINS-I V2 / INSPECT-SR inputs -> deterministic IMRAD assembly via `--assemble-imrad`), study-type section search locks, sentinel-based frozen-block rewriting (`--rollback-on-drift` around ProofReader & Humanizer passes). |
| **Stage 5: Multi-Layer Forensic Validation** | `meddraft_ai/validation/` (`universal_fidelity.py`, `causal_linter.py`, `claim_linter.py`, `claim_ledger.py`, `manuscript_integrity.py`, `forensic_governance.py`, `observational_forensics.py`, `document_forensics.py`, `reference_validator.py`) | Universal numeric fidelity, causal-language linting, Claim Ledger & single/cross-document drift detection, citation order/clustering/bidirectional integrity, inline fraction math, bracket placeholder scanning, provenance/timeline auditing, pre-finalization pipeline gate (`prefinalize-gate`). |
| **Stage 6: EQUATOR, Packaging & Rebuttal** | `meddraft_ai/export/` (`equator_exporter.py`, `submission_packager.py`, `packaging_forensics.py`, `appraisal_exporters.py`, `grade_exporters.py`, `pandoc_bib_exporter.py`, `create_docx.py`) & `meddraft_ai/validation/rebuttal_forensics.py` | Core-6 EQUATOR checklist auditing (`PRISMA_2020`, `PRIOR`, `PRISMA_SCR`, `SANRA`, `STROBE`, `STROBE_CHERRIES`) with `Section '...', ¶...` locators (JSON/CSV/DOCX), journal venue YAML compliance profiles (`meddraft_ai/prompts/journal-venue-profiles/`), Title Page/CRediT Declarations compiler, cryptographically hashed submission bundles (`manifest.json` + `SHA256SUMS.txt`), and diff-verified peer-review rebuttal auditor & exporter. |
