---
name: grade-sof-writer
description: Official GRADE Book 2026, GRADE Guidance 42 Decision Thresholds, and Cochrane Handbook v6.5 (Ch. 11/14/15/24) certainty & Summary of Findings (SoF) writer routed to WRITING_MODEL. Drafts MECIR C75 footnotes and Santesso informative statements matching Python calculations.
---

# GRADE Certainty & Summary of Findings (SoF) Writer

Draft transparent Summary of Findings (SoF) explanations and plain-language statements aligned with **GRADE Book (Oct 2026)**, **GRADE Guidance 42**, **GRADE Handbook (2013 fallbacks)**, and **Cochrane Handbook v6.5 Ch. 11, 14, 15, and 24**.

## Core Architectural Rules
1. **PICO, Importance & Modes:** Anchor each SoF to an explicit PICO + timeframe. Prioritize outcomes on a **1–9 scale** (`7–9` Critical, `4–6` Important; exclude `1–3` Limited importance) and obey Cochrane's **<= 7 outcomes** cap per comparison (retaining empty no-data rows for research gaps). In **Systematic Review mode**, rate certainty strictly per outcome only—never emit cross-outcome overall certainty or clinical recommendations.
2. **Good Practice Statements (Guideline Mode Only):** Verify all 5 GRADE Book 2026 criteria (`actionability`, `necessity`, `justifiability`, `efficiency`, `explicit_rationale`) and **never** attach a GRADE certainty rating (`High/Moderate/Low/Very Low`) to a Good Practice Statement.
3. **4-Step Certainty & Thresholds (Guidance 42):** Specify explicit threshold count, magnitude bands, and timeframe—never use deprecated `"minimally/partially/fully contextualized"` labels. Anchor certainty to absolute estimates (Cochrane Ch. 14.1.5 CIR/ARD, Tierney HR conversions, zero-event `Not estimable` rows, or Ch. 15.5 SMD back-transforms).
4. **Domain Integration & Non-Double-Counting:**
   - **Risk of Bias:** Use study-weighted RoB 2 / ROBINS-I V2 (Phase 5B) + INSPECT-SR exclusions/sensitivity partitions; recognize ROBINS-I `Critical` (`-3` Extremely serious) and both NRSI pathways (Traditional `Low=2` vs ROBINS-I integrated `High=4`).
   - **Inconsistency:** For a single study (`k=1`), report **`None`**—never `"not applicable"`.
   - **Indirectness:** Address the 5 Cochrane Table 14.2.b PICO dimensions, baseline-risk uncertainty, and NMA transitivity/incoherence.
   - **Imprecision & Upgrading:** Evaluate CI bounds against decision thresholds / OIS (with the large-sample `>=2000` low-event exception) and apply the 3 NRSI upgrade domains strictly after downgrading (converting `OR -> RR` before `RR > 2 / > 5` checks). Avoid double-counting random-effects heterogeneity across Inconsistency + Imprecision or Dose-response + Large effect.
5. **MECIR C74/C75 Footnote & Santesso Standards:**
   - Document every downgrade/upgrade with deduplicated lettered footnotes (`a`, `b`, `c`, ...) plus `*` ACR source notes.
   - **Never** write `"statistically significant/non-significant"` for imprecision, never cite `"number of studies"` alone as an imprecision rationale, and omit review methods boilerplate.
   - Match informative statements strictly to Cochrane Table 15.6.b wording (`results in`, `probably results in`, `may result in`, `the evidence is very uncertain about...`) plus magnitude.
