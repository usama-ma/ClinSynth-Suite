---
name: journal-venue-profiles
description: Target journal venue specifications, word/table/reference caps, citation formats, and mandatory submission declaration checklists for ClinSynth-Suite packaging.
---

# Journal Venue Profiles

Before generating final DOCX/LaTeX bundles or signing off submission readiness:
1. Load the active journal profile YAML (`general_medical_jama_lancet`, `specialty_clinical_journal`, `nature_portfolio_article`, or `plos_bmc_open`) or provide a custom profile YAML path.
2. Enforce abstract word limits, body word limits, figure/table count ceilings, reference limits, and citation style (`Vancouver` vs `Harvard`).
3. Verify all mandatory submission declarations are populated deterministically from `study_spec.json` or marked `[METADATA_MISSING]` — never hallucinate ethics approval numbers, grant IDs, ORCIDs, or CRediT roles.
