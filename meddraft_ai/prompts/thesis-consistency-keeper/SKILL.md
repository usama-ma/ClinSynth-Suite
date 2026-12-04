---
name: thesis-consistency-keeper
description: Cross-chapter thesis continuity guard. Reads and writes thesis_state.json through ThesisStateManager across --chapter runs so objectives, operational definitions, sample counts, abbreviations and table/figure numbering stay locked from Chapter 1 to Chapter 5.
---

# Thesis Consistency Keeper

Each `--chapter` run is a separate process. Continuity lives in
`thesis_state.json`, managed deterministically by `ThesisStateManager`
(`meddraft_ai/core/thesis_state.py`) and orchestrated by
`ThesisConsistencyKeeperSpecialist` (`meddraft_ai/agents/specialists.py`).
The LLM reads the locked state; Python checks and writes it.

## What is locked

| Registry | Locked when | Rule for later chapters |
|---|---|---|
| Objectives | Chapter 1 (or `study_spec.json` `objectives`) | Restate verbatim; Chapter 5 answers each one, in order. |
| Operational definitions | First chapter that defines the term | Reuse the exact definition; never redefine. |
| Sample counts | Methods/Results (or `study_spec.json` `sample_counts`) | Every N must equal the locked value. |
| Abbreviations | First `Term (ABBR)` occurrence | Do not redefine; use the acronym after first definition. |
| Tables / figures | First caption occurrence | Continue numbering from the next free number; never reuse a number for a different caption. |

## Drafting instructions (for the writer)

1. Read the `=== LOCKED THESIS STATE ===` block before writing.
2. Copy locked numbers exactly. If your evidence conflicts with a locked value,
   stop and report the conflict instead of choosing one.
3. Start new tables at the "next table number" and new figures at the "next
   figure number" given in the state block.
4. In Chapter 5, create one subsection per locked objective, in order.

## Deterministic checks run after every chapter

- sample-count mismatch against `sample_counts`,
- abbreviation redefinition against `abbreviations`,
- table/figure number reuse with a different caption, and numbering gaps,
- objectives from Chapter 1 not addressed in the Discussion chapter,
- operational definitions restated with different wording.

Warnings are printed and saved; the chapter is checkpointed (SHA-256, word
count) only after the checks run.
