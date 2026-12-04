"""Offline tests for Phase 4 (Stage 4 drafting packs, Stage 5 quality gates,
Pandoc + .bib exporter, project scaffold CLI, and post-humanize hard gate in main.py).
"""

from __future__ import annotations

import csv
import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import main as app_main
from meddraft_ai.agents.specialists import (
    CoreWriterSpecialist,
    DesignAuditorSpecialist,
    ObservationalStatsWriterSpecialist,
    ThesisConsistencyKeeperSpecialist,
    VivaExaminerSpecialist,
)
from meddraft_ai.cli import main as cli_main
from meddraft_ai.core.config import get_config
from meddraft_ai.core.project_scaffold import scaffold_project
from meddraft_ai.core.skill_registry import REGISTERED_PROMPT_SUBDIRS, SkillRegistry
from meddraft_ai.core.study_router import (
    DESIGN_AUDITOR_PACKS,
    DESIGN_DRAFTING_PACKS,
    POSITIVE_SKILLS_BY_TYPE,
    SUPPORTED_STUDY_TYPES,
    StudyRouter,
)
from meddraft_ai.core.thesis_state import (
    ThesisStateManager,
    list_shipped_university_profiles,
    load_university_profile,
)
from meddraft_ai.export.pandoc_bib_exporter import (
    compile_markdown_with_bib,
    export_manuscript_with_bib,
    extract_pandoc_citation_keys,
)
from meddraft_ai.extraction.template_extractor import load_extraction_template
from meddraft_ai.screening.db import ScreeningDB
from meddraft_ai.synthesis.observational_stats import (
    detect_reference_flips,
    render_stats_markdown,
    validate_observational_stats,
)
from meddraft_ai.validation.causal_linter import (
    CAUSAL_CSV_COLUMNS,
    lint_causal_language,
)
from meddraft_ai.validation.universal_fidelity import verify_universal_fidelity


# ---------------------------------------------------------------------------
# Sample payloads
# ---------------------------------------------------------------------------


def _valid_obs_stats() -> dict:
    return {
        "table1": {
            "groups": ["Cases", "Controls"],
            "group_n": {"Cases": 100, "Controls": 200},
            "variables": [
                {
                    "name": "Age (years)",
                    "type": "continuous",
                    "distribution": "normal",
                    "summary": {
                        "Cases": {"mean": 45.2, "sd": 9.8},
                        "Controls": {"mean": 43.0, "sd": 10.1},
                    },
                    "test": "t-test",
                    "p_value": 0.08,
                },
                {
                    "name": "CRP (mg/L)",
                    "type": "continuous",
                    "distribution": "skewed",
                    "summary": {
                        "Cases": {"median": 4.2, "q1": 2.1, "q3": 7.5},
                        "Controls": {"median": 1.8, "q1": 0.9, "q3": 3.2},
                    },
                    "test": "Mann-Whitney U",
                    "p_value": 0.0004,
                },
                {
                    "name": "Current Smoking",
                    "type": "categorical",
                    "levels_complete": True,
                    "levels": [
                        {
                            "level": "Yes",
                            "counts": {
                                "Cases": {"n": 40, "pct": 40.0},
                                "Controls": {"n": 30, "pct": 15.0},
                            },
                        },
                        {
                            "level": "No",
                            "counts": {
                                "Cases": {"n": 60, "pct": 60.0},
                                "Controls": {"n": 170, "pct": 85.0},
                            },
                        },
                    ],
                    "test": "chi-square",
                    "p_value": 0.0002,
                },
            ],
        },
        "regressions": [
            {
                "model": "multivariable",
                "outcome": "Periodontitis",
                "effect_measure": "aOR",
                "n": 300,
                "adjusted_for": ["Age", "Sex", "Income"],
                "terms": [
                    {
                        "variable": "Smoking",
                        "level": "Current",
                        "reference": "Never",
                        "estimate": 2.10,
                        "ci_lower": 1.31,
                        "ci_upper": 3.36,
                        "p_value": 0.002,
                        "vif": 1.4,
                    }
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# 1. Registry, StudyRouter alignment, and negative skill firewall
# ---------------------------------------------------------------------------


class TestStage4PromptAlignment:
    def test_all_study_router_packs_registered_and_loadable(self):
        prompts_dir = get_config().PROMPTS_DIR
        reg = SkillRegistry().load()

        expected_packs = {
            pack
            for packs in list(DESIGN_DRAFTING_PACKS.values()) + list(DESIGN_AUDITOR_PACKS.values())
            for pack in packs
        } | {"causal-language-linter"}
        for stype in SUPPORTED_STUDY_TYPES:
            assert any(p in POSITIVE_SKILLS_BY_TYPE[stype] for p in DESIGN_DRAFTING_PACKS[stype])

        for pack in sorted(expected_packs):
            assert (prompts_dir / pack / "SKILL.md").is_file(), f"Missing SKILL.md for {pack}"
            assert pack in REGISTERED_PROMPT_SUBDIRS, f"{pack} missing from REGISTERED_PROMPT_SUBDIRS"
            content = reg.get_skill(pack)
            assert len(content) > 100

        # Ensure non-existing module placeholders were cleaned out of prompt docs
        for pack in ("thesis-consistency-keeper", "strobe-cherries-auditor", "prisma-p-auditor"):
            text = reg.get_skill(pack)
            assert "thesis_consistency.py" not in text
            assert "checklist_scanner.py" not in text

    def test_study_router_blocks_cross_design_leakage(self):
        scoping = StudyRouter.from_spec_dict({"study_type": "scoping"})
        assert scoping.get_design_drafting_packs() == ["prisma-scr-gap-map"]
        assert scoping.is_skill_blocked("systematic-review-discussion")
        assert scoping.is_skill_blocked("grade")
        assert scoping.is_skill_blocked("prior-umbrella")
        assert scoping.is_skill_blocked("university-thesis-profiles")
        assert scoping.requires_causal_lint() is False

        cs = StudyRouter.from_spec_dict({"study_type": "cross-sectional"})
        assert cs.get_design_drafting_packs() == ["observational-stats-writer"]
        assert cs.get_design_auditor_packs() == ["strobe-cherries-auditor"]
        assert cs.requires_causal_lint() is True
        assert cs.is_skill_blocked("prisma-scr-gap-map")

        obs_thesis = StudyRouter.from_spec_dict({"study_type": "thesis", "design": "cross-sectional"})
        assert obs_thesis.requires_causal_lint() is True

    def test_core_writer_loads_design_drafting_pack(self):
        scoping_router = StudyRouter.from_spec_dict({"study_type": "scoping"})
        writer = CoreWriterSpecialist(study_router=scoping_router)
        ctx = writer.load_context("Map evidence gaps in PCC scoping review")
        assert "PRISMA-ScR" in ctx
        assert "Evidence-Gap" in ctx or "evidence-gap" in ctx.lower()

    def test_design_auditor_loads_requested_pack(self):
        auditor = DesignAuditorSpecialist("strobe-cherries-auditor")
        ctx = auditor.load_context()
        assert "CHERRIES" in ctx
        assert "Cronbach" in ctx


# ---------------------------------------------------------------------------
# 2. ObservationalStats + ObservationalStatsWriterSpecialist
# ---------------------------------------------------------------------------


class TestObservationalStats:
    def test_valid_stats_render_markdown_preserving_reference(self):
        stats = _valid_obs_stats()
        report = validate_observational_stats(stats)
        assert report.passed is True
        md = render_stats_markdown(stats)
        assert "45.20 (9.80)" in md
        assert "4.20 (2.10–7.50)" in md
        assert "Never (ref)" in md
        assert "2.10" in md

    def test_invalid_stats_abort_without_llm_call(self, tmp_path):
        bad_stats = _valid_obs_stats()
        bad_stats["regressions"][0]["model"] = "univariable"  # adjusted aOR invalid on crude model
        bad_stats["regressions"][0]["terms"][0]["ci_lower"] = 2.50  # CI excludes 2.10

        sp = ObservationalStatsWriterSpecialist()
        with patch.object(sp, "execute") as mock_exec:
            res = sp.draft_results(bad_stats, meta_dir=tmp_path / "meta")
        assert res["passed"] is False
        assert len(res["validation"]["findings"]) >= 2
        mock_exec.assert_not_called()
        assert (tmp_path / "meta" / "observational_stats_validation.json").is_file()

    def test_detect_reference_flip_in_narrative(self):
        stats = _valid_obs_stats()
        flipped_prose = (
            "In multivariable logistic regression for Smoking, never smokers had lower odds "
            "(aOR = 0.48, 95% CI [0.30, 0.76], p = .002) than current smokers."
        )
        flips = detect_reference_flips(flipped_prose, stats)
        assert len(flips) == 1
        assert flips[0]["reciprocal_found"] == "0.48"

        sp = ObservationalStatsWriterSpecialist()
        with patch.object(sp, "execute", return_value=flipped_prose):
            res = sp.draft_results(stats)
        assert res["passed"] is False
        assert len(res["reference_flips"]) == 1


# ---------------------------------------------------------------------------
# 3. University Thesis Profiles + ThesisConsistencyKeeper + VivaExaminer
# ---------------------------------------------------------------------------


class TestThesisProfilesConsistencyAndViva:
    def test_shipped_profiles_and_rtl_routing(self):
        profiles = list_shipped_university_profiles()
        assert "default_academic" in profiles
        assert "example_bilingual_arabic" in profiles

        default_prof = load_university_profile("default_academic")
        assert default_prof.requires_arabic_rtl() is False

        ar_prof = load_university_profile("example_bilingual_arabic")
        assert ar_prof.requires_arabic_rtl() is True
        ctx = ar_prof.render_prompt_context("chapter_3")
        assert "arabic-mixed-rtl.md" in ctx
        assert "Patients and Methods" in ctx

    def test_consistency_keeper_detects_table_collision_and_missing_objective(self, tmp_path):
        scaffold_project(tmp_path, "thesis", profile_name="example_bilingual_arabic", title="Test Thesis")
        keeper = ThesisConsistencyKeeperSpecialist(tmp_path)
        assert "arabic-mixed-rtl" in keeper.folder_keywords

        keeper.state_manager.lock_objective("Measure salivary MMP-8 biomarkers in stage III periodontitis.")
        keeper.state_manager.set_sample_count("total_patients", 120)
        keeper.state_manager.save()

        ch3 = tmp_path / "chapters" / "chapter_3.md"
        ch3.write_text(
            "Total enrolled total_patients n = 120.\n"
            "Matrix metalloproteinase-8 (MMP-8) was assayed.\n"
            "Table 1: Demographic baseline of the study cohort.\n",
            encoding="utf-8",
        )
        res3 = keeper.check_and_checkpoint("chapter_3", ch3.read_text(encoding="utf-8"), file_path=ch3)
        assert res3["warnings"] == []

        ch5_text = (
            "## Discussion\n"
            "For total_patients n = 99, Myeloperoxidase-8 (MMP-8) was reviewed.\n"
            "Table 1: Correlation with radiologic bone score.\n"
            "We summarize clinical implications broadly without discussing the biomarker outcome."
        )
        res5 = keeper.check_and_checkpoint("chapter_5", ch5_text)
        joined = "\n".join(res5["warnings"])
        assert "expected 120, found 99" in joined
        assert "redefined" in joined
        assert "Table 1 number collision" in joined
        assert "Locked Objective 1 appears unaddressed" in joined

    def test_viva_examiner_deterministic_and_llm_path(self, tmp_path):
        scaffold_project(tmp_path, "thesis", title="Dental AI Thesis")
        mgr = ThesisStateManager(tmp_path)
        mgr.lock_objective("Validate caries detection sensitivity.")
        mgr.save()
        ch1 = tmp_path / "chapters" / "chapter_1.md"
        ch1.write_text("Chapter 1 introduces caries detection in 120 radiographs.", encoding="utf-8")

        viva = VivaExaminerSpecialist()
        det = viva.examine(tmp_path, invoke_llm=False)
        assert det["chapter_count"] == 1
        assert det["examiner_report"] == ""
        assert any("sample_counts" in g for g in det["structural_gaps"])

        with patch.object(viva, "execute", return_value="## Likely viva questions\n### Q1") as mock_exec:
            full = viva.examine(tmp_path, num_questions=10, invoke_llm=True)
        mock_exec.assert_called_once()
        assert "Q1" in full["examiner_report"]


# ---------------------------------------------------------------------------
# 4. Stage 5 Causal-Language Linter
# ---------------------------------------------------------------------------


class TestCausalLinter:
    def test_catches_causal_verbs_and_skips_safe_contexts(self, tmp_path):
        draft = (
            "## Results\n"
            "High ultra-processed food intake causes obesity in adults.\n"
            "Sleep deprivation increases the risk of burnout among nurses.\n"
            "Vitamin D supplementation reduces systolic blood pressure in our cross-sectional sample.\n"
            "Daily caffeine intake leads to hypertension.\n"
            "The effect of income on oral hygiene was pronounced.\n"
            "This study proves smoking triggers bone loss.\n\n"
            "## Safe Background & Limitations\n"
            'A participant stated: "Coffee causes insomnia for me."\n'
            "> Blockquoted report that exercise reduces mortality.\n"
            "A prior randomized controlled trial demonstrated that statins reduce LDL cholesterol [1].\n"
            "Because this is a cross-sectional survey, our design cannot establish causality or rule out reverse causality.\n"
            "We adjusted for the survey design effect and estimated effect size via a reduced model.\n"
            "To prevent multiple entries, IP deduplication was applied.\n"
            "The results in Table 2 summarize multivariable odds ratios.\n\n"
            "## References\n"
            "1. Smith A. How smoking causes cardiovascular disease. Lancet. 2022.\n"
        )
        audit_dir = tmp_path / "audit_exports"
        report = lint_causal_language(draft, study_type="cross-sectional", audit_dir=audit_dir)
        assert report.passed is False
        assert len(report.violations) == 6
        assert report.skipped_safe_contexts >= 5

        json_path = audit_dir / "causal_lint_report.json"
        csv_path = audit_dir / "causal_lint_report.csv"
        assert json_path.is_file()
        assert csv_path.is_file()

        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == CAUSAL_CSV_COLUMNS
            rows = list(reader)
        assert len(rows) == 6
        assert all(r["human_verified"] == "0" for r in rows)

    def test_optional_llm_rewrite_mock(self):
        mock_llm = MagicMock()
        mock_llm.query.return_value = json.dumps(
            [{"finding_id": "CL-001", "original": "...", "suggestion": "Smoking was associated with periodontitis."}]
        )
        report = lint_causal_language(
            "Smoking causes periodontitis.",
            study_type="cross-sectional",
            suggest_rewrites=True,
            llm_client=mock_llm,
        )
        assert len(report.violations) == 1
        assert report.violations[0].llm_rewrite == "Smoking was associated with periodontitis."


# ---------------------------------------------------------------------------
# 5. Stage 5 Universal Fidelity Gate & Post-Humanize Hook in main.py
# ---------------------------------------------------------------------------


class TestUniversalFidelityAndMainHook:
    def test_universal_fidelity_checks_multiple_designs(self, tmp_path):
        # Systematic review: catches pooled drift + GRADE certainty mismatch; ignores DOI/PMID/NCT/year/citekeys
        sr_dir = tmp_path / "sr"
        (sr_dir / "meta").mkdir(parents=True)
        (sr_dir / "study_spec.json").write_text(json.dumps({"study_type": "systematic"}), encoding="utf-8")
        (sr_dir / "meta" / "pooled.json").write_text(
            json.dumps({"outcome": "Mortality", "rr": 0.72, "ci_low": 0.58, "ci_high": 0.89}),
            encoding="utf-8",
        )
        (sr_dir / "meta" / "grade_evidence_profile.json").write_text(
            json.dumps([{"outcome": "Mortality", "certainty": "low"}]),
            encoding="utf-8",
        )
        clean_sr = (
            "In 2024, [@Smith2024] (DOI: 10.1016/j.compbiomed.2024.108999, PMID: 38491234, NCT04368728) "
            "showed Mortality RR = 0.72 (95% CI [0.58, 0.89]) with low certainty."
        )
        assert verify_universal_fidelity(clean_sr, project_dir=sr_dir).passed is True

        drifted_sr = "Mortality RR = 0.55 (95% CI [0.58, 0.89]) showed high certainty."
        bad_sr = verify_universal_fidelity(drifted_sr, project_dir=sr_dir)
        assert bad_sr.passed is False
        assert any(u["value"] == "0.55" for u in bad_sr.unmatched_tokens)
        assert any(k["code"] == "GRADE_CERTAINTY_MISMATCH" for k in bad_sr.key_fact_violations)

        # Umbrella review: CCA percentage drift
        umb_dir = tmp_path / "umb"
        (umb_dir / "meta").mkdir(parents=True)
        (umb_dir / "study_spec.json").write_text(json.dumps({"study_type": "umbrella"}), encoding="utf-8")
        (umb_dir / "meta" / "overlap_cca.json").write_text(
            json.dumps({"overall_cca_percent": 12.5, "pairwise": [{"cca_percent": 18.0}]}),
            encoding="utf-8",
        )
        assert verify_universal_fidelity("Overall CCA = 12.50%.", project_dir=umb_dir).passed is True
        umb_bad = verify_universal_fidelity("Overall CCA = 44.0%.", project_dir=umb_dir)
        assert umb_bad.passed is False
        assert any(k["code"] == "CCA_PERCENT_MISMATCH" for k in umb_bad.key_fact_violations)

        # Scoping review: disallowed GRADE + unmatched study count
        scp_dir = tmp_path / "scp"
        (scp_dir / "meta").mkdir(parents=True)
        (scp_dir / "study_spec.json").write_text(json.dumps({"study_type": "scoping"}), encoding="utf-8")
        (scp_dir / "meta" / "chart.json").write_text(json.dumps({"total_sources": 42}), encoding="utf-8")
        scp_bad = verify_universal_fidelity(
            "We included N = 99 sources and rated high certainty of evidence via GRADE.",
            project_dir=scp_dir,
        )
        assert scp_bad.passed is False
        assert any(u["value"] == "99" for u in scp_bad.unmatched_tokens)
        assert any(k["code"] == "GRADE_DISALLOWED_BY_DESIGN" for k in scp_bad.key_fact_violations)

        # Cross-sectional: reference flip & rounding mismatch while allowing exact trailing-zero 2.1 == 2.10
        cs_stats = _valid_obs_stats()
        assert verify_universal_fidelity("Smoking aOR = 2.10.", study_type="cross-sectional", stats_json=cs_stats).passed is True
        cs_flip = verify_universal_fidelity(
            "Smoking reference flipped to 0.48.", study_type="cross-sectional", stats_json=cs_stats
        )
        assert cs_flip.passed is False
        assert len(cs_flip.reference_flips) == 1

    def test_main_executes_gates_strictly_after_humanize_and_blocks_drift(self, tmp_path):
        proj = tmp_path / "cs_proj"
        (proj / "meta").mkdir(parents=True)
        (proj / "audit_exports").mkdir()
        (proj / "study_spec.json").write_text(
            json.dumps({"study_type": "cross-sectional", "title": "Oral Health KAP"}),
            encoding="utf-8",
        )
        stats_path = proj / "meta" / "stats.json"
        stats_path.write_text(json.dumps(_valid_obs_stats()), encoding="utf-8")
        out_dir = tmp_path / "out"

        call_order: list[str] = []
        real_fidelity = app_main.verify_universal_fidelity
        real_causal = app_main.lint_causal_language

        def spy_fidelity(*args, **kwargs):
            call_order.append("fidelity")
            return real_fidelity(*args, **kwargs)

        def spy_causal(*args, **kwargs):
            call_order.append("causal")
            return real_causal(*args, **kwargs)

        def fake_humanize(self, text: str) -> str:
            call_order.append("humanize")
            # Humanizer hallucinates a number AND introduces a causal claim
            return text + "\n\nSmoking causes bone loss with invented OR = 9.99."

        def fake_refs(*args, **kwargs):
            call_order.append("refs")
            return (1, [])

        runner = CliRunner()
        with patch.object(app_main.ObservationalStatsWriterSpecialist, "execute", return_value="Current smokers had higher adjusted odds (aOR = 2.10, 95% CI [1.31, 3.36], p = .002)."), \
             patch.object(app_main.CoreWriterSpecialist, "execute", return_value="Discussion section text."), \
             patch.object(app_main.ProofReaderSpecialist, "execute", side_effect=lambda p: "Clean associational Results.\nCurrent smokers had higher odds (aOR = 2.10)."), \
             patch.object(app_main.HumanizerSpecialist, "humanize", fake_humanize), \
             patch.object(app_main, "verify_universal_fidelity", side_effect=spy_fidelity), \
             patch.object(app_main, "lint_causal_language", side_effect=spy_causal), \
             patch.object(app_main, "verify_and_report_references", side_effect=fake_refs), \
             patch.object(app_main, "convert_markdown_to_docx") as mock_docx:
            res = runner.invoke(
                app_main.main,
                [
                    "--topic", "Oral Health KAP",
                    "--project-dir", str(proj),
                    "--sections", "Methodology,Results",
                    "--data-file", str(stats_path),
                    "--output-dir", str(out_dir),
                    "--output-format", "both",
                    "--humanize",
                    "--strict-gates",
                ],
            )

        # Must run strictly AFTER humanize and fail with exit code 1 under --strict-gates
        assert call_order == ["humanize", "fidelity", "causal", "refs"]
        assert res.exit_code == 1
        mock_docx.assert_not_called()

        fid_json = json.loads((out_dir / "universal_fidelity_report.json").read_text(encoding="utf-8"))
        assert fid_json["passed"] is False
        assert any(u["value"] == "9.99" for u in fid_json["unmatched_tokens"])

        causal_json = json.loads((out_dir / "causal_lint_report.json").read_text(encoding="utf-8"))
        assert causal_json["passed"] is False
        assert causal_json["violation_count"] >= 1


# ---------------------------------------------------------------------------
# 6. Pandoc + .bib Citation Exporter
# ---------------------------------------------------------------------------


class TestPandocBibExporter:
    def test_bib_generation_key_preservation_and_fallback(self, tmp_path):
        db_path = tmp_path / "screening.db"
        db = ScreeningDB(db_path)
        db.insert_records(
            [
                {
                    "title": "SGLT2 inhibitors in HFpEF",
                    "authors": ["Smith, Jane", "Doe, John"],
                    "year": "2024",
                    "journal": "NEJM",
                    "doi": "10.1056/nejmoa2024001",
                    "r1_decision": "INCLUDE",
                    "r2_decision": "INCLUDE",
                    "ft_sought": 1,
                    "ft_decision": "INCLUDE",
                }
            ]
        )
        # Recompute to INCLUDED
        recs = db.get_all_records()
        db.record_fulltext_decision(recs[0]["record_id"], decision="INCLUDE", retrieval_status="RETRIEVED")

        zotero_bib = tmp_path / "zotero.bib"
        zotero_bib.write_text(
            "@article{Patel2023,\n"
            "  author = {Patel, Priya},\n"
            "  title = {Microbiome Review},\n"
            "  journal = {Gut},\n"
            "  year = {2023},\n"
            "  doi = {10.1136/gutjnl-2023-0001}\n"
            "}\n",
            encoding="utf-8",
        )
        ref_report = tmp_path / "refs.json"
        ref_report.write_text(
            json.dumps(
                {
                    "verified": [
                        {
                            "citekey": "Lee2022",
                            "authors": ["Lee, Chris"],
                            "title": "Trial Registry Outcomes",
                            "journal": "JAMA",
                            "year": 2022,
                            "doi": "10.1001/jama.2022.9999",
                            "verified": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        draft_md = tmp_path / "paper.md"
        draft_text = (
            "# Title\n\nEvidence shows benefit [@Smith2024; @Patel2023], "
            "corroborated by [@Lee2022] and missing [@Ghost2025].\n"
        )
        draft_md.write_text(draft_text, encoding="utf-8")

        out_dir = tmp_path / "exported"
        with patch("meddraft_ai.export.pandoc_bib_exporter.shutil.which", return_value=None):
            res = export_manuscript_with_bib(
                draft_md,
                out_dir,
                db_path=db_path,
                zotero_bib=zotero_bib,
                reference_report=ref_report,
            )

        assert res["entry_count"] == 3
        assert res["resolved_keys"] == ["Smith2024", "Patel2023", "Lee2022"]
        assert res["missing_keys"] == ["Ghost2025"]
        assert res["compile"]["fallback_used"] is True
        assert (out_dir / "paper.md").read_text(encoding="utf-8") == draft_text
        bib_content = (out_dir / "paper.bib").read_text(encoding="utf-8")
        assert "@article{Smith2024," in bib_content
        assert "@article{Patel2023," in bib_content
        assert "@article{Lee2022," in bib_content
        assert (out_dir / "paper.docx").is_file()

    def test_compile_markdown_with_pandoc_passes_csl_and_citeproc(self, tmp_path):
        md = tmp_path / "doc.md"
        bib = tmp_path / "refs.bib"
        csl = tmp_path / "apa.csl"
        out_docx = tmp_path / "doc.docx"
        md.write_text("# H1\n\nBody [@Smith2024].", encoding="utf-8")
        bib.write_text("@article{Smith2024, title={T}, year={2024}}", encoding="utf-8")
        csl.write_text("<style/>", encoding="utf-8")

        def _fake_run(cmd, **kwargs):
            out_docx.write_bytes(b"PK-fake-docx")
            return MagicMock(returncode=0)

        with patch("meddraft_ai.export.pandoc_bib_exporter.shutil.which", return_value="/usr/bin/pandoc"), \
             patch("meddraft_ai.export.pandoc_bib_exporter.subprocess.run", side_effect=_fake_run) as mock_sub, \
             patch("meddraft_ai.export.pandoc_bib_exporter._apply_manuscript_style"):
            res = compile_markdown_with_bib(md, bib, out_docx, csl_path=csl)

        assert res["engine"] == "pandoc"
        assert res["fallback_used"] is False
        invoked_cmd = mock_sub.call_args[0][0]
        assert "--citeproc" in invoked_cmd
        assert f"--bibliography={bib}" in invoked_cmd
        assert f"--csl={csl}" in invoked_cmd
        assert extract_pandoc_citation_keys("contact@example.com [@Smith2024; -@Doe2023]") == [
            "Smith2024",
            "Doe2023",
        ]


# ---------------------------------------------------------------------------
# 7. Project Scaffold & Stage 5 CLI Commands
# ---------------------------------------------------------------------------


class TestScaffoldAndStage5CLI:
    @pytest.mark.parametrize("study_type", SUPPORTED_STUDY_TYPES)
    def test_init_project_all_six_study_types(self, tmp_path, study_type, capsys):
        proj = tmp_path / f"proj_{study_type}"
        rc = cli_main(
            [
                "init-project",
                str(proj),
                "--type",
                study_type,
                "--title",
                f"Test {study_type} project",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["study_type"] == study_type

        for folder in ("protocol", "included studies", "meta", "audit_exports"):
            assert (proj / folder).is_dir()

        router = StudyRouter.from_project_dir(proj)
        assert router.spec.study_type == study_type
        template = load_extraction_template(proj / "extraction_template.yaml")
        assert len(template.fields) >= 2

        if study_type == "thesis":
            assert (proj / "thesis_state.json").is_file()
            assert (proj / "university_profile.yaml").is_file()
            assert (proj / "chapters").is_dir()

    def test_stage5_cli_roundtrips(self, tmp_path, capsys):
        proj = tmp_path / "cs_cli"
        cli_main(["init-project", str(proj), "--type", "cross-sectional", "--title", "KAP Study"])
        capsys.readouterr()

        stats_file = proj / "meta" / "stats.json"
        stats_file.write_text(json.dumps(_valid_obs_stats()), encoding="utf-8")

        bad_draft = proj / "draft.md"
        bad_draft.write_text("Smoking causes hypertension with OR = 8.88.", encoding="utf-8")

        rc_lint = cli_main(["lint-causal", "--draft", str(bad_draft), "--project-dir", str(proj), "--json"])
        assert rc_lint == 1
        lint_out = json.loads(capsys.readouterr().out)
        assert lint_out["passed"] is False
        assert (proj / "audit_exports" / "causal_lint_report.csv").is_file()

        rc_fid = cli_main(["verify-fidelity", "--draft", str(bad_draft), "--project-dir", str(proj), "--json"])
        assert rc_fid == 1
        fid_out = json.loads(capsys.readouterr().out)
        assert fid_out["passed"] is False

        # Export-bib CLI test
        good_draft = proj / "clean.md"
        good_draft.write_text("Smoking was associated with periodontitis [@Doe2024].", encoding="utf-8")
        zot = proj / "refs.bib"
        zot.write_text("@article{Doe2024, author={Doe, J.}, title={Obs}, year={2024}}", encoding="utf-8")
        rc_bib = cli_main(
            [
                "export-bib",
                "--draft",
                str(good_draft),
                "--out-dir",
                str(proj / "out_bib"),
                "--zotero-bib",
                str(zot),
                "--no-docx",
            ]
        )
        assert rc_bib == 0
        bib_out = json.loads(capsys.readouterr().out)
        assert bib_out["resolved_keys"] == ["Doe2024"]

        # Viva-check deterministic CLI test
        thesis_dir = tmp_path / "thesis_cli"
        cli_main(["init-project", str(thesis_dir), "--type", "thesis", "--profile", "example_bilingual_arabic"])
        capsys.readouterr()
        rc_viva = cli_main(
            [
                "viva-check",
                "--project-dir",
                str(thesis_dir),
                "--deterministic-only",
                "--out",
                str(thesis_dir / "viva.md"),
            ]
        )
        assert rc_viva == 0
        viva_out = json.loads(capsys.readouterr().out)
        assert viva_out["profile_id"] == "example_bilingual_arabic"
        assert (thesis_dir / "viva.md").is_file()
