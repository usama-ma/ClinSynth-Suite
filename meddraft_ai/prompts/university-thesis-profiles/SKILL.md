---
name: university-thesis-profiles
description: Swappable university thesis profiles (YAML) that replace reliance on the hardcoded Cairo University Dentistry Thesis_guide.md. A profile declares chapter order, required front/back matter, formatting, citation style, tense rules and optional Arabic or mixed-RTL abstract routing via arabic-mixed-rtl.md.
---

# University Thesis Profiles

Thesis formatting is institution-specific. ClinSynth-Suite ships neutral
profiles under `profiles/` and loads one per project instead of hardcoding a
single university's guide. The Cairo Dentistry `Thesis_guide.md` stays blocked
unless a project sets `"enable_cairo_thesis_guide": true` in `study_spec.json`.

## Shipped profiles

| File | Use |
|---|---|
| `profiles/default_academic.yaml` | Neutral Master's/PhD template (IMRaD-style 5-chapter thesis, APA 7th). |
| `profiles/example_bilingual_arabic.yaml` | Example bilingual profile: English body plus an Arabic abstract routed through `arabic-mixed-rtl.md`. |

`python -m meddraft_ai init-project <dir> --type thesis --profile <name>` copies
the chosen profile into the project as `university_profile.yaml`; edit that copy
to match your institution's guide.

## Profile schema

```yaml
profile_id: default_academic
institution: "Generic University"
degree_levels: ["Master's", "PhD"]
citation_style: APA            # APA | Vancouver | Harvard | AMA | Nature
language:
  body: en
  abstracts: [en]              # add "ar" for an Arabic abstract
  rtl_abstract_skill: null     # "arabic-mixed-rtl" routes Arabic/mixed text
front_matter: [...]            # ordered list
chapters:                      # ordered; ids are what --chapter accepts
  - {id: chapter_1, title: Introduction, tense: present, word_target: 3000}
back_matter: [...]
formatting: {font: ..., font_size_pt: ..., line_spacing: ..., margins_cm: {...}}
rules: ["free-text institutional rules injected into every chapter prompt"]
```

## How drafting uses the profile

1. `UniversityProfile.render_prompt_context()` injects chapter order, tense,
   word target, citation style and institutional rules into each `--chapter` run.
2. When `abstracts` includes `ar` (or `rtl_abstract_skill` is set), the Arabic
   abstract is drafted with `arabic-mixed-rtl.md` loaded, so citations stay
   atomic, parentheses do not invert, and inline Latin terms and numbers keep
   their visual order inside right-to-left sentences.
3. The profile never overrides locked facts in `thesis_state.json`; it governs
   form, the thesis state governs content.
