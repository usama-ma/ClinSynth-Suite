# ClinSynth-Suite

**Local-First, Forensic-Hardened Medical Evidence Synthesis & Scientific Writing Platform**

ClinSynth-Suite combines deterministic Python biostatistics, Cochrane/GRADE/INSPECT-SR appraisal engines, two-way human-in-the-loop audit firewalls, and multi-stage anti-hallucination quality gates across **6 core research study formats**:

- `systematic` — Systematic Reviews & Meta-Analyses (PRISMA 2020, RoB 2, ROBINS-I V2, INSPECT-SR, GRADE)
- `umbrella` — Overviews of Reviews (PRIOR, AMSTAR 2, ROBIS, CCA Overlap)
- `scoping` — Scoping Reviews (PRISMA-ScR)
- `narrative` — Narrative Reviews (SANRA)
- `cross-sectional` — Cross-Sectional & E-Survey Observational Studies (STROBE + CHERRIES, SAP)
- `thesis` — University Theses & Dissertations (Chapter Checkpointing, Viva Audits)

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete module map.

---

## Installation

```bash
git clone https://github.com/usama-ma/ClinSynth-Suite.git
cd ClinSynth-Suite
pip install -r requirements.txt
```

Verify the CLI and test suite offline:

```bash
python -m meddraft_ai.cli --help
python main.py --help
python -m pytest tests/ -v --ignore=tests/test_pdf.py
```

---

## Quick Start: End-to-End Workflows

### 1. Project Scaffold & Stage 0 Screening

```bash
python -m meddraft_ai.cli init-project --dir projects/my_review --type systematic --title "My Clinical Systematic Review"

python -m meddraft_ai.cli screen import --db projects/my_review/screening.db --files refs.ris pubmed.csv
python -m meddraft_ai.cli screen dedup --db projects/my_review/screening.db --audit-dir projects/my_review/audit_exports
python -m meddraft_ai.cli screen ai-screen --db projects/my_review/screening.db --pico "P: Adults; I: Intervention; C: Placebo; O: Mortality"
python -m meddraft_ai.cli screen export-audit --db projects/my_review/screening.db --audit-dir projects/my_review/audit_exports --render-diagram
python -m meddraft_ai.cli sync-overrides --project-dir projects/my_review --strict-verified
```

Standalone high-resolution PRISMA 2020 / PRISMA-ScR / PRIOR vector diagrams:

```bash
python -m meddraft_ai.cli export-prisma-diagram --db projects/my_review/screening.db --out projects/my_review/outputs/prisma_flow.png --framework prisma2020 --formats png,svg
```

### 2. Conveyor -> Multi-File Extraction -> Stage 2 Appraisal

```bash
# Export INCLUDED studies from screening.db (linking per-study supplement bundles if present)
python -m meddraft_ai.cli conveyor screening-to-extraction --db projects/my_review/screening.db --out projects/my_review/meta/extraction_manifest.json --bundle-dir projects/my_review/studies

# Structured extraction over primary PDFs + supplements/errata/registry JSON
python -m meddraft_ai.cli extract-template --project-dir projects/my_review --template template.yaml --pdfs studies/*.pdf --include-supplements --bundle-dir projects/my_review/studies

# Route extracted RCTs vs NRSIs into RoB 2, ROBINS-I V2, and INSPECT-SR inputs
python -m meddraft_ai.cli conveyor extraction-to-appraisal --extracted-json projects/my_review/meta/extracted_studies.json --out-dir projects/my_review/meta --study-design auto

# Run critical appraisal & trustworthiness screening + export XLSX/DOCX/figures
python -m meddraft_ai.cli appraise --project-dir projects/my_review --tool inspect-sr --input-json projects/my_review/meta/appraisal_inputs.json
python -m meddraft_ai.cli appraise --project-dir projects/my_review --tool rob2 --input-json projects/my_review/meta/appraisal_inputs.json
python -m meddraft_ai.cli export-appraisal --project-dir projects/my_review --tool rob2
python -m meddraft_ai.cli compare-appraisal --r1 r1_rob2.json --r2 r2_rob2.json --tool rob2 --out-dir projects/my_review/outputs/reconcile
python -m meddraft_ai.cli import-rob2-xlsm --xlsm filled_rob2_v9.xlsm --project-dir projects/my_review
```

### 3. Quantitative Meta-Pooling OR Raw-CSV Observational SAP Analysis

**Systematic Review / Meta-Analysis (`pool-meta` -> Forest/Funnel + GRADE):**

```bash
python -m meddraft_ai.cli pool-meta --input-json outcomes_spec.json --project-dir projects/my_review
python -m meddraft_ai.cli grade --project-dir projects/my_review --outcomes-json projects/my_review/meta/pooled_outcomes.json
python -m meddraft_ai.cli export-grade --project-dir projects/my_review --format preferred
python -m meddraft_ai.cli cca --matrix-csv overlap_matrix.csv --project-dir projects/my_review
```

**Observational / Cross-Sectional Raw CSV (`analyze-dataset`):**

```bash
python -m meddraft_ai.cli analyze-dataset --csv data/survey_raw.csv --sap-json sap_spec.json --project-dir projects/my_survey --out projects/my_survey/meta/sap_bundle.json
```

Supports UTF-8 BOM CSVs, Arabic-Indic digit normalization with `DataCleaningLog`, eligibility exclusion participant flow, reverse-coded psychometric scales + Cronbach's alpha, Table 1 (Shapiro-Wilk auto-routing across parametric/non-parametric/categorical tests), OLS (HC3 + Breusch-Pagan + VIF), standard Logistic (Nagelkerke $R^2$, AUC), Firth penalized Logistic regression (separation-proof), and Modified Poisson with Huber-White sandwich SEs (`aPR`).

### 4. Grounded IMRAD Assembly, Frozen-Block Rewriting & Quality Gates

```bash
# Deterministic IMRAD assembly directly from verified meta/ artifacts
python -m meddraft_ai.cli conveyor assemble-imrad --project-dir projects/my_review --out projects/my_review/outputs/assembled_draft.md

# Or full pipeline orchestrator with deterministic IMRAD + frozen-block drift rollback
python main.py --topic "Efficacy and Safety of X" --type systematic-review --project-dir projects/my_review --assemble-imrad --humanize --rollback-on-drift --strict-gates
```

Standalone quality & pre-finalization gates:

```bash
python -m meddraft_ai.cli prefinalize-gate --project-dir projects/my_review --strict-verified
python -m meddraft_ai.cli audit-integrity --draft manuscript.md --project-dir projects/my_review --check-order --check-clusters --check-placeholders
python -m meddraft_ai.cli verify-fidelity --draft manuscript.md --project-dir projects/my_review --study-type systematic
python -m meddraft_ai.cli lint-causal --draft manuscript.md --study-type cross-sectional
python -m meddraft_ai.cli check-drift --ledger claim_ledger.json --docs draft_v1.md draft_v2.md
python -m meddraft_ai.cli check-entity-drift --baseline draft_before.md --edited draft_after.md
python -m meddraft_ai.cli check-ledger-math --ledger-json derived_specs.json --manuscript manuscript.md
python -m meddraft_ai.cli triage-audit --findings findings.json --source-file manuscript.md
python -m meddraft_ai.cli validate-forensic-schema --results-json typed_results.json --claims-json typed_claims.json
python -m meddraft_ai.cli check-observational-forensics --regression-json regression.json
python -m meddraft_ai.cli check-document-forensics --draft manuscript.md --baseline prior.md
```

### 5. EQUATOR Checklists, Submission Packaging & Peer-Review Rebuttal

```bash
# Export EQUATOR checklist (PRISMA_2020, PRIOR, PRISMA_SCR, SANRA, STROBE, STROBE_CHERRIES)
python -m meddraft_ai.cli export-checklist --manuscript manuscript.md --guideline PRISMA_2020 --out-dir projects/my_review/outputs/equator

# Venue compliance check + Title Page / Declarations + EQUATOR + SHA-256 Submission Bundle
python -m meddraft_ai.cli package-submission --project-dir projects/my_review --manuscript manuscript.md --out-dir projects/my_review/outputs --venue general_medical_jama_lancet --authors-json authors.json

# Point-by-point rebuttal audit & diff-verified DOCX/MD letter export
python -m meddraft_ai.cli rebuttal-audit --comments reviewer_comments.txt --responses responses.json --baseline v1.md --revised v2.md --out-dir projects/my_review/outputs/rebuttal

# Pandoc BibTeX compilation & thesis checks
python -m meddraft_ai.cli export-bib --draft manuscript.md --bib refs.bib --out outputs/manuscript.docx
python -m meddraft_ai.cli viva-check --project-dir projects/my_thesis
```
