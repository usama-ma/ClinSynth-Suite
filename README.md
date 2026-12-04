# ClinSynth-Suite 🩺🧬

**Modular, Local-First Medical Research & Evidence-Synthesis Suite**

`ClinSynth-Suite` is a modular derivative of [`noora-noureldin2000/MedDraft_AI-`](https://github.com/noora-noureldin2000/MedDraft_AI-) (upstream **MIT License** preserved intact in [`LICENSE`](LICENSE)).

It upgrades the upstream manuscript assistant into a strict, local-first, 6-stage research and evidence-synthesis suite covering **6 study formats**:
**Systematic Reviews (`systematic`), Umbrella Reviews (`umbrella`), Scoping Reviews (`scoping`), Narrative Reviews (`narrative`), Cross-Sectional Studies (`cross-sectional`), and Master's/PhD Theses (`thesis`).**

**Strict Python vs. LLM Split:** Deterministic Python owns ALL math, scoring, deduplication, PRISMA/PRIOR balance checks, Cohen's Kappa, RoB 2 / ROBINS-I / JBI / NOS / AMSTAR 2 / ROBIS algorithms, Pieper CCA overlap matrices, GRADE certainty scoring, Table 1 / regression validation, causal-language linting, numeric fidelity checks, and BibTeX generation. LLMs ONLY screen text, return quote-anchored JSON answers, draft prose from locked evidence tables, or propose rewrites.

---

## 🏗️ 6-Stage Architecture

| Stage | Subsystem | Python Owns (Deterministic) | LLM Owns (`EXTRACTION_MODEL` / `WRITING_MODEL`) |
|---|---|---|---|
| **Stage 0** | Mini-Covidence Screening (`meddraft_ai/screening/`, `meddraft_ai/integrations/`) | SQLite `screening.db`, RIS/NBIB/CSV/Covidence/Rayyan/DistillerSR/Zotero import, 4-pass ASySD dedup (`rapidfuzz`), NCT linking, CADIMA Kappa, `asreview` CPU TF-IDF, PRISMA CSV firewall, `sync-overrides` | `EXTRACTION_MODEL`: high-recall JSON batch screening with verbatim quote anchors (`ai-screen`) |
| **Stage 1** | Template Extraction (`meddraft_ai/extraction/`) | SHA-256 `DoclingParseCache` (`cache/pdf_parse_cache.db`), type/quote verification, `NOT_REPORTED` enforcement, `extraction_review.csv` + `sync-overrides` | `EXTRACTION_MODEL`: schema-driven per-cell extraction with bounded async concurrency |
| **Stage 2** | Trustworthiness & Critical Appraisal (`meddraft_ai/appraisal/`) | CrossRef/PubMed/ClinicalTrials.gov registration & retraction checks, baseline dispersion checks, RoB 2 / ROBINS-I / JBI / NOS / AMSTAR 2 / ROBIS decision trees, review CSVs | `EXTRACTION_MODEL`: quote-anchored signaling answers |
| **Stage 3** | Synthesis, Overlap & Statistics (`meddraft_ai/synthesis/`) | Primary-study overlap matrix & Pieper CCA (`overlap_cca.json`), per-outcome GRADE scoring (`grade_evidence_profile.json`), Table 1 / regression JSON validator & Markdown formatter (`observational_stats.py`) | `WRITING_MODEL`: `DiscordanceWriter`, `grade-sof-writer` SoF footnotes, `ObservationalStatsWriterSpecialist` narrative |
| **Stage 4** | Design-Specific Drafting (`meddraft_ai/core/study_router.py`, `meddraft_ai/agents/specialists.py`) | Positive + negative skill firewall, Section-Level Web-Search Lock, swappable YAML `UniversityProfile`, `ThesisStateManager` (`thesis_state.json`) | `WRITING_MODEL`: `CoreWriterSpecialist`, `SystematicReviewDiscussionSpecialist`, `ThesisConsistencyKeeperSpecialist`, `VivaExaminerSpecialist` |
| **Stage 5** | Post-Humanization Gates & Export (`meddraft_ai/validation/`, `meddraft_ai/export/`) | `causal_linter` + CSV/JSON audit, `universal_fidelity` across all 6 formats, `verify_and_report_references`, `pandoc_bib_exporter` (`[@AuthorYear]` + `.bib` + `--csl` DOCX) | `WRITING_MODEL`: optional `HumanizerSpecialist` (`humanizer_general.md`), associational rewrite suggestions |

---

## 📊 Study-Type Activation Matrix

| Study Type (`--type`) | Guideline | Screening & Extraction | Appraisal Tools | Synthesis Tools | Stage 4 Drafting Pack(s) | Stage 5 Auditor / Gates | Phase 1 Web-Search Lock |
|---|---|---|---|---|---|---|---|
| `systematic` | **PRISMA 2020** | Stage 0 + Stage 1 | `inspect-sr`, `rob2`, `robins-i`, `jbi-nos` | `grade` | `systematic-review-discussion` | `prisma-p-auditor`, `universal_fidelity`, DOI/PMID | OFF for `methods`, `results`, `abstract`, `references`; ON for `intro`, `discussion` |
| `umbrella` | **PRIOR** | Stage 0 + Stage 1 | `inspect-sr`, `amstar2-robis` | `cca`, `grade` | `prior-umbrella`, `systematic-review-discussion` | `prisma-p-auditor`, `universal_fidelity`, DOI/PMID | OFF for `methods`, `results`, `abstract`, `references`; ON for `intro`, `discussion` |
| `scoping` | **PRISMA-ScR** | Stage 0 + Stage 1 | Optional (`jbi-nos`) | Descriptive / charting (GRADE blocked) | `prisma-scr-gap-map`, `review-article-architecture` | `prisma-p-auditor`, `universal_fidelity` (rejects GRADE), DOI/PMID | OFF for `methods`, `results`, `abstract`, `references`; ON for `intro`, `discussion` |
| `narrative` | **SANRA** | Optional PDF/Stage 1 | N/A | Thematic / mechanistic (GRADE blocked) | `sanra-narrative`, `review-article-architecture` | `sanra-narrative`, `universal_fidelity`, DOI/PMID | **ON** across sections |
| `cross-sectional` | **STROBE / CHERRIES** | Template / Raw Stats JSON | `jbi-nos` (analytical) | `observational_stats` (GRADE blocked) | `observational-stats-writer`, `results-analysis` | `strobe-cherries-auditor`, **`causal_linter`**, `universal_fidelity`, DOI/PMID | OFF for `methods`, `results`, `abstract`, `references`; ON for `intro`, `discussion` |
| `thesis` | **University YAML Profile** | Stage 0 / Stage 1 / Stats JSON | Design-dependent | Design-dependent + `thesis_state.json` | `university-thesis-profiles`, `thesis-consistency-keeper`, `thesis-discussion-writer` | `viva-examiner`, **`causal_linter`** (if observational), `universal_fidelity`, DOI/PMID | OFF for `methods`, `results`, `abstract`, `references`; ON for `intro`, `discussion` |

---

## 💻 Local Windows Setup (Python 3.11 + Gemini Tier 1 `.env`)

> **Why Python 3.11?** Upstream Windows environments running Python 3.12 can encounter native `pypdfium2` teardown crashes during PDF collection. ClinSynth-Suite targets **Python 3.11** for full stability on Windows 10/11 while preserving Python 3.11+ compatibility across Linux/macOS.

### 1. Install Prerequisites & Python 3.11 Virtual Environment (PowerShell)

```powershell
# 1. Verify Python 3.11 is installed
py -3.11 --version

# 2. Clone and enter ClinSynth-Suite
git clone https://github.com/usama-ma/ClinSynth-Suite.git
cd ClinSynth-Suite

# 3. Create and activate Python 3.11 venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 4. Install Python dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. (Optional) Install Node Playwright browser engine for Scholar/search fallback
npm run setup

# 6. (Optional) Install Pandoc for compiled DOCX + CSL bibliography rendering
winget install --id JohnMacFarlane.Pandoc -e
```

### 2. Configure Gemini Tier 1 Routing (`.env`)

Copy `.env.example` to `.env` (gitignored automatically) and configure two-tier routing:

```powershell
Copy-Item .env.example .env
```

```env
# --- Gemini Tier 1 Two-Tier Model Routing (OpenAI-compatible endpoint) ---
LLM_PROVIDER=simple
SIMPLE_API_KEY=your_gemini_tier1_api_key
SIMPLE_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

# Low-latency / high-recall tier: screening, Docling/PDF extraction, appraisal signaling questions, retry loops
EXTRACTION_MODEL=gemini-3.8-flash
# Optional high-recall escalation for difficult PDF extraction:
# EXTRACTION_MODEL=gemini-4-hydrogen

# High-reasoning tier: IMRaD drafting, Discussion, SoF footnotes, rebuttals, viva & final audits
WRITING_MODEL=gemini-4-neon
SIMPLE_MODEL=gemini-4-neon

# Concurrency cap for async Stage 0-2 LLM & CrossRef/PubMed/CTG checks
LLM_MAX_CONCURRENCY=5

# Optional Academic & Image APIs
NCBI_API_KEY=your_ncbi_key
SCIENCEDIRECT_API_KEY=your_elsevier_key
SERP_API_KEY=your_serpapi_key
BRAVE_API_KEY=your_brave_key
```

---

## 🚀 End-to-End Quickstart Commands (All 6 Study Formats)

### 0. Scaffold Any Project (`init-project`)

```bash
# Systematic Review (PRISMA 2020)
python -m meddraft_ai init-project ./projects/sglt2_sr --type systematic --title "SGLT2 inhibitors in HFpEF"

# Umbrella Review (PRIOR)
python -m meddraft_ai init-project ./projects/obesity_umbrella --type umbrella --title "GLP-1 agonists across cardiometabolic outcomes"

# Scoping Review (PRISMA-ScR + PCC)
python -m meddraft_ai init-project ./projects/ai_triage_scoping --type scoping --title "LLM clinical triage tools in primary care"

# Narrative Review (SANRA)
python -m meddraft_ai init-project ./projects/microbiome_narrative --type narrative --title "Oral-gut microbiome axis"

# Cross-Sectional / KAP Survey (STROBE / CHERRIES + Causal Linter)
python -m meddraft_ai init-project ./projects/kap_survey --type cross-sectional --title "Burnout and sleep quality among residents"

# Master's / PhD Thesis (swappable YAML profile + thesis_state.json; use --profile example_bilingual_arabic for EN+AR)
python -m meddraft_ai init-project ./projects/my_thesis --type thesis --profile default_academic --title "Salivary MMP-8 in Stage III Periodontitis"
```

### 1. Stage 0 — Mini-Covidence Screening & Two-Way Audit Firewall

```bash
# Import PubMed/Scopus/ClinicalTrials.gov or Covidence/Rayyan/DistillerSR/Zotero
python -m meddraft_ai screen import --db ./projects/sglt2_sr/screening.db ./exports/pubmed.nbib ./exports/ctg.csv
python -m meddraft_ai screen import --db ./projects/sglt2_sr/screening.db --tool zotero ./exports/zotero.bib --pdf-root ./exports/files

# 4-pass ASySD/Covidence/Rayyan deduplication + NCT cross-linking
python -m meddraft_ai screen dedup --db ./projects/sglt2_sr/screening.db

# CADIMA pilot Kappa, ASReview CPU TF-IDF prioritization, blind Reviewer 2 CSV, AI batch screening
python -m meddraft_ai screen pilot --db ./projects/sglt2_sr/screening.db --n 50 --kappa
python -m meddraft_ai screen prioritize --db ./projects/sglt2_sr/screening.db
python -m meddraft_ai screen export-r2 --db ./projects/sglt2_sr/screening.db --out ./projects/sglt2_sr/audit_exports/r2_blind.csv
python -m meddraft_ai screen ai-screen --db ./projects/sglt2_sr/screening.db --pico "Adults with HFpEF receiving SGLT2i vs placebo"

# Export full audit CSV pack + sync human overrides back before Stage 1
python -m meddraft_ai screen export-audit --db ./projects/sglt2_sr/screening.db --audit-dir ./projects/sglt2_sr/audit_exports --framework prisma2020
python -m meddraft_ai sync-overrides --project-dir ./projects/sglt2_sr --strict-verified

# Launch local Streamlit screening UI (I/E/M shortcuts + conflict resolution)
python -m meddraft_ai screen ui --db ./projects/sglt2_sr/screening.db
```

### 2. Stage 1 & Stage 2 — Cached Extraction & Hybrid Trustworthiness / Appraisal

```bash
# Stage 1: Template-driven extraction over SHA-256 cached Docling IMRaD chunks
python -m meddraft_ai extract-template --project-dir ./projects/sglt2_sr \
  --template ./projects/sglt2_sr/extraction_template.yaml --pdfs "./projects/sglt2_sr/included studies/"*.pdf

# Stage 2: Trustworthiness (INSPECT-SR FIRST) & Critical Appraisal
python -m meddraft_ai appraise --project-dir ./projects/sglt2_sr --tool inspect-sr --input-json ./projects/sglt2_sr/meta/studies_meta.json
python -m meddraft_ai appraise --project-dir ./projects/sglt2_sr --tool rob2 --input-json ./projects/sglt2_sr/meta/rct_outcomes.json
python -m meddraft_ai appraise --project-dir ./projects/kap_survey --tool jbi-nos --input-json ./projects/kap_survey/meta/obs_studies.json
python -m meddraft_ai appraise --project-dir ./projects/obesity_umbrella --tool amstar2-robis --input-json ./projects/obesity_umbrella/meta/reviews.json

# Sync human overrides on all Stage 1-2 audit CSVs into locked meta/*.json
python -m meddraft_ai sync-overrides --project-dir ./projects/sglt2_sr --strict-verified
```

### 3. Stage 3 — Umbrella CCA Overlap & Per-Outcome GRADE Certainty

```bash
# Umbrella review primary-study overlap matrix + Pieper CCA + DiscordanceWriter
python -m meddraft_ai cca --project-dir ./projects/obesity_umbrella --input-json ./projects/obesity_umbrella/meta/review_studies.json --draft-discordance

# Per-outcome deterministic GRADE scoring (auto-loads INSPECT-SR & RoB locks from meta/) + SoF footnotes
python -m meddraft_ai grade --project-dir ./projects/sglt2_sr --input-json ./projects/sglt2_sr/meta/pooled_outcomes.json --draft-footnotes
```

### 4. Stage 4 & Stage 5 — Design-Routed Drafting, Hard Post-`--humanize` Gate & Export

```bash
# Cross-sectional drafting from Table 1 / regression JSON + humanization + hard post-humanization fidelity & causal gate
python main.py --project-dir ./projects/kap_survey --data-file ./projects/kap_survey/meta/stats.json --humanize --strict-gates

# Thesis chapter checkpointing (reads university_profile.yaml + locks/checks thesis_state.json)
python main.py --project-dir ./projects/my_thesis --type thesis --chapter "Chapter 3: Materials and Methods" --humanize --strict-gates
python main.py --project-dir ./projects/my_thesis --type thesis --chapter "Chapter 5: Discussion" --humanize --strict-gates

# Stage 5 Standalone Quality Gates & Viva Check
python -m meddraft_ai lint-causal --draft ./outputs/kap_manuscript.md --project-dir ./projects/kap_survey --suggest-rewrites --json
python -m meddraft_ai verify-fidelity --draft ./outputs/kap_manuscript.md --project-dir ./projects/kap_survey --json
python -m meddraft_ai viva-check --project-dir ./projects/my_thesis --out ./projects/my_thesis/viva_dossier.md

# Preserve [@AuthorYear] citation keys + build verified .bib + compile DOCX via Pandoc --citeproc
python -m meddraft_ai export-bib --draft ./outputs/sglt2_manuscript.md --out-dir ./outputs/submission \
  --db ./projects/sglt2_sr/screening.db --ref-report ./outputs/reference_verification_report.json --csl ./styles/nature.csl

# Existing SR & Research Surfer tools
python -m meddraft_ai sr inventory ./projects/sglt2_sr --json
python -m meddraft_ai sr audit ./outputs/discussion.md --require "primary outcome"
python -m meddraft_ai sr fidelity --draft ./outputs/discussion.md --source ./projects/sglt2_sr/meta
python -m meddraft_ai refs deep-search "SGLT2 inhibitors HFpEF" --limit 5
python -m meddraft_ai refs trials-search --condition "HFpEF" --phase "Phase 3" --status Recruiting
```

---

## 🧠 Prompt Packs & Agent Skills

- **ClinSynth-Suite Stage 1–5 Prompt Packs (`meddraft_ai/prompts/`):**
  `template-extractor` · `inspect-sr-appraisal` · `rob2-appraisal` · `robins-i-appraisal` · `jbi-nos-appraisal` · `amstar2-robis-appraisal` · `discordance-writer` · `grade-sof-writer` · `observational-stats-writer` · `prisma-scr-gap-map` · `prior-umbrella` · `sanra-narrative` · `university-thesis-profiles` · `thesis-consistency-keeper` · `strobe-cherries-auditor` · `prisma-p-auditor` · `viva-examiner` · `causal-language-linter`
- **Upstream Writing, Search & Nature Paper Prompt Packs (`meddraft_ai/prompts/`):**
  `academic-writing` · `academic_research_skills` · `academic-search-agent` · `citation-integrity` · `surgical-word-reduction` · `claude_scientific_writer` · `docx` · `pptx` · `doi_reference_validator` · `humanizer-main` · `humanizer_noora` · `language-refinement` · `medical-clinicaltrials` · `medical_research_skills` · `med_paper_assistant` · `pdf` · `research_surfer` · `sciwrite` · `secondary-citation-extractor` · `thesis-discussion-writer` · `systematic-review-discussion` · `claim-source-verification` · `citation-verifier` · `stats-reporting-audit` · `submission-audit` · `rebuttal-response` · `paper-reviewer` · `manuscript-optimizer` · `results-section-revision` · `figure-planner` · `figure-style` · `scientific-prose-style` · `anti-defensive-writing` · `write-scientific-manuscript` · `data-availability` · `draft-marker-discipline` · `paper-bootstrap` · `review-article-architecture` · `paper-analyzer` · `results-analysis` · `nature-portfolio-playbook` · `nature-paper-skills`
- **Rule files (`meddraft_ai/prompts/`):** `humanizer_general.md` (default `--humanize` profile), `arabic-mixed-rtl.md`, `apa_reporting.md`, `agent_instructions.md`, `document_formatting.md`, `proofreading.md`, `Thesis_guide.md` (Cairo Dentistry profile — blocked by default unless `"enable_cairo_thesis_guide": true`).
- **Agent skills (`.agents/skills/`, pinned in `skills-lock.json`):** `clean-code-guard`, `test-guard`, `docs-guard`, plus core repository workflow skills verified by `tests/test_skills_lock.py`.

---

## 🧪 Testing

```bash
# Run full test suite (skipping test_pdf.py if Windows Python 3.12 pypdfium2 is present)
python -m pytest tests/ -v --ignore=tests/test_pdf.py
```

---

## 🏛️ Repository Layout

```text
ClinSynth-Suite/
├── main.py                         # Pipeline orchestrator (Stages 3-5 + hard post-humanize gate)
├── meddraft_ai/
│   ├── core/                       # config, model_router, study_router, thesis_state, project_scaffold, skill_registry, sr_discussion
│   ├── screening/                  # Stage 0 SQLite DB, importers, 4-pass dedup, active screener, PRISMA exporter, Streamlit UI, audit_sync
│   ├── integrations/               # Covidence, Rayyan, DistillerSR, Zotero bridges
│   ├── extraction/                 # Docling SHA-256 parse cache, template_extractor, grounding_verifier, secondary_citation
│   ├── appraisal/                  # Stage 2 INSPECT-SR, RoB 2, ROBINS-I, JBI/NOS, AMSTAR 2 / ROBIS engines
│   ├── synthesis/                  # Stage 3 CCA overlap matrix, GRADE engine, observational Table 1 / regression validator
│   ├── agents/                     # BaseSpecialist, CoreWriter, Humanizer, ObservationalStatsWriter, ThesisConsistencyKeeper, VivaExaminer, etc.
│   ├── validation/                 # causal_linter, universal_fidelity, reference_validator
│   ├── export/                     # pandoc_bib_exporter ([@AuthorYear] + .bib + --citeproc), pandoc_converter, create_docx
│   ├── search/                     # PubMed, ScienceDirect, CrossRef, OpenAlex, Semantic Scholar, ClinicalTrials, image search, browser engine
│   ├── prompts/                    # Registered SKILL.md packs + swappable university YAML profiles
│   └── cli.py                      # Unified CLI (init-project, screen, sync-overrides, extract-template, appraise, cca, grade, lint-causal, verify-fidelity, export-bib, viva-check, sr, refs)
├── tests/                          # Offline pytest suite covering Core, Stages 0-5, SkillRegistry & skills-lock
├── .env.example                    # Gemini Tier 1 & API configuration template
├── requirements.txt                # Python 3.11+ dependencies (rapidfuzz, asreview, streamlit, docling, etc.)
└── LICENSE                         # MIT License (upstream attribution to noora-noureldin2000/MedDraft_AI-)
```

---

## 📜 Attribution & License

- **Upstream Base:** [`noora-noureldin2000/MedDraft_AI-`](https://github.com/noora-noureldin2000/MedDraft_AI-)
- **License:** Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for the complete license text.
