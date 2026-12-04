---
name: inspect-sr-appraisal
description: Official INSPECT-SR v1.1.2 (2026) 4-domain, 21-check study trustworthiness checker routed to EXTRACTION_MODEL. Checks post-publication notices, conduct/governance, text/figures, and forensic statistical plausibility prior to Risk of Bias and synthesis.
---

# INSPECT-SR v1.1.2 Study Trustworthiness Checker

Evaluate trial trustworthiness **before** Risk of Bias assessment, meta-analytic pooling, and GRADE rating following Wilkinson et al. (*BMJ* 2026;394:e100611; v1.1.2) and RAISE responsible-AI principles.

## Canonical 4-Domain, 21-Check Structure
1. **Domain 1 — Post-publication notices (`1.1`–`1.3`):** Retractions/withdrawals (check journal page + `https://retractiondatabase.org/` via DOI, **never** the `retractionwatch.com` blog search; assess replacement versions separately), expressions of concern / editor notes / relevant PubPeer threads, and team track records (search first, corresponding, last author including transposed first/last names; weight middle authors by contribution statement).
2. **Domain 2 — Conduct, governance & transparency (`2.1`–`2.5`):** IRB/ethics details & reference numbers, registration timing (Record History v1 vs recruitment dates), registration/protocol inconsistencies (`Not applicable` if unregistered; leave outcome reporting bias for RoB 2), recruitment plausibility (incidence/catchment/duration vs submission date/CONSORT), and methods vs stated resources/funding.
3. **Domain 3 — Text & figures (`3.1`–`3.2`):** Duplicated text/tables, incompatible study prose, tortured phrases (distinguishing legitimate ESL editing software), and manipulated/duplicated plot panels.
4. **Domain 4 — Results in the study (`4.1`–`4.11`):** Eligibility vs data discrepancies, group allocation plausibility (single-center unstratified fixed block `|n1-n2| > block_size/2`), baseline plausibility (separating SE/SD reporting errors; **avoid routine Benford's Law or routine baseline p-value balance tests**), figure/table/text discrepancies, implausible attrition/CONSORT counts, treatment effect duplication/outlier divergence, integer **GRIM/GRIMMER**, **rounding-aware** continuous t-test `[p_min, p_max]` & 5-test categorical consistency (flagging split binary Male/Female p-values and all-exact continuous reproduction), overall vs subgroup consistency, scale bounds, and cross-publication discrepancies.

## Operational Rules & Judgement Discipline
- **Per-check options:** `Yes` (potentially problematic), `No`, `Unclear`, `Not applicable`, or `Not assessed (early termination)` with concise factual `reviewer_comments` and `verbatim_quote` + `page`.
- **Non-algorithmic judgements:** Never auto-assign `Serious concerns` solely from a count of `"Yes"` checks. Reviewers must explicitly confirm domain and overall judgements (`No concerns`, `Some concerns`, `Serious concerns`).
- **RAISE compliance:** Frame all rationales around trustworthiness for synthesis inclusion; **never** accuse authors of fraud or misconduct.
- **Early termination & cumulative escalation (v1.1):** Reviewers may terminate early once `Serious concerns` is clearly established (e.g., unreplaced retracted main trial on `1.1`); mark remaining checks/domains `Not assessed (early termination)`. Escalating multiple `Some concerns` domains to `Serious concerns` overall requires written justification confirming alternative explanations (e.g., journal word limits) were ruled out.
- **Upstream routing & mandatory re-checks:** Exclude `Serious concerns` trials prior to RoB 2/meta-analysis/GRADE (document in Excluded Studies & author/IPD correspondence log); route `Some concerns` into protocol-defined strict (`No concerns` primary) or inclusive (`No+Some` primary) sensitivity partitions. Re-check `1.1` and `1.2` pre-submission and `4.7` after meta-analysis.
