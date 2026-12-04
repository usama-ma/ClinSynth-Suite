"""Unit tests for Phase 1 Core Control Layer:
- model_router (Gemini Tier 1 two-tier routing + SIMPLE_MODEL fallback)
- study_router (6 study formats, positive/negative skill firewall, neutral humanizer default, section-level search lock)
- thesis_state (--chapter checkpointing, thesis_state.json, consistency checks)
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from meddraft_ai.agents.specialists import (
    CoreWriterSpecialist,
    HumanizerSpecialist,
)
from meddraft_ai.core.config import Config
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.model_router import (
    DEFAULT_EXTRACTION_MODEL,
    DEFAULT_WRITING_MODEL,
    ModelRouter,
)
from meddraft_ai.core.provider_router import ProviderRouter
from meddraft_ai.core.skill_registry import SkillRegistry
from meddraft_ai.core.study_router import (
    SUPPORTED_STUDY_TYPES,
    StudyRouter,
    normalize_study_type,
)
from meddraft_ai.core.thesis_state import ThesisStateManager


# ---------------------------------------------------------------------------
# 1. ModelRouter & LLMClient stage routing
# ---------------------------------------------------------------------------

class TestModelRouter:
    def test_defaults_route_extraction_and_writing_tiers(self, monkeypatch):
        monkeypatch.delenv("EXTRACTION_MODEL", raising=False)
        monkeypatch.delenv("WRITING_MODEL", raising=False)
        cfg = Config(SIMPLE_MODEL="fallback-model")
        router = ModelRouter(cfg)

        assert router.select_model("screening") == DEFAULT_EXTRACTION_MODEL
        assert router.select_model("pdf_extraction") == DEFAULT_EXTRACTION_MODEL
        assert router.select_model("appraisal") == DEFAULT_EXTRACTION_MODEL
        assert router.select_model("signaling") == DEFAULT_EXTRACTION_MODEL
        assert router.select_model("retry") == DEFAULT_EXTRACTION_MODEL

        assert router.select_model("imrad") == DEFAULT_WRITING_MODEL
        assert router.select_model("discussion") == DEFAULT_WRITING_MODEL
        assert router.select_model("rebuttal") == DEFAULT_WRITING_MODEL
        assert router.select_model("final_audit") == DEFAULT_WRITING_MODEL

        # Unspecified stage falls back to SIMPLE_MODEL
        assert router.select_model(None) == "fallback-model"

    def test_optional_hydrogen_override_and_simple_model_fallback(self):
        cfg = Config(
            EXTRACTION_MODEL="gemini-4-hydrogen",
            WRITING_MODEL="",
            SIMPLE_MODEL="gemini-fallback",
        )
        router = ModelRouter(cfg)
        assert router.select_model("screening") == "gemini-4-hydrogen"
        assert router.select_model("discussion") == "gemini-fallback"
        assert router.select_model("screening", override_model="custom-model") == "custom-model"

    def test_strict_stage_rejects_unknown_stage(self):
        router = ModelRouter(Config())
        with pytest.raises(ValueError, match="Unknown pipeline stage"):
            router.classify_stage("unknown_stage_xyz", strict=True)

    def test_provider_router_and_llm_client_use_stage(self):
        cfg = Config(
            LLM_PROVIDER="simple",
            SIMPLE_API_KEY="test-key",
            SIMPLE_MODEL="legacy-simple",
            EXTRACTION_MODEL="gemini-3.8-flash",
            WRITING_MODEL="gemini-4-neon",
        )
        pr = ProviderRouter()
        pr.config = cfg
        pr.model_router = ModelRouter(cfg)

        ext_route = pr.route("extract p values", stage="pdf_extraction")
        wrt_route = pr.route("draft discussion", stage="discussion")
        assert ext_route["model"] == "gemini-3.8-flash"
        assert ext_route["tier"] == "extraction"
        assert wrt_route["model"] == "gemini-4-neon"
        assert wrt_route["tier"] == "writing"

        client = LLMClient.__new__(LLMClient)
        client.config = cfg
        client.router = pr
        client.model_router = pr.model_router
        client.default_stage = None
        client.api_type = "simple"

        captured_routes = []

        def fake_query(sys_p, usr_p, route_info):
            captured_routes.append(route_info)
            return '{"ok": true}'

        client._query_openai_compatible = fake_query
        client.query("sys", "usr", stage="screening")
        client.query("sys", "usr", stage="discussion")
        assert [r["model"] for r in captured_routes] == [
            "gemini-3.8-flash",
            "gemini-4-neon",
        ]


# ---------------------------------------------------------------------------
# 2. StudyRouter — 6 study types, positive/negative routing, search lock
# ---------------------------------------------------------------------------

class TestStudyRouter:
    @pytest.mark.parametrize("study_type", SUPPORTED_STUDY_TYPES)
    def test_supports_all_six_study_formats(self, tmp_path, study_type):
        spec_file = tmp_path / "study_spec.json"
        spec_file.write_text(
            json.dumps({"study_type": study_type, "title": f"Test {study_type}"}),
            encoding="utf-8",
        )
        router = StudyRouter.from_project_dir(tmp_path)
        assert router.spec.study_type == study_type
        assert router.spec.reporting_guideline != ""

    def test_invalid_study_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported study_type"):
            normalize_study_type("randomized-unicorn-design")

    def test_cairo_thesis_guide_blocked_unless_explicitly_enabled(self):
        thesis_router = StudyRouter.from_spec_dict({"study_type": "thesis"})
        assert thesis_router.is_skill_blocked("Thesis_guide.md") is True
        assert thesis_router.is_skill_blocked("thesis-master-guide") is True
        assert thesis_router.is_skill_allowed("thesis-discussion-writer") is True

        enabled_router = StudyRouter.from_spec_dict(
            {"study_type": "thesis", "enable_cairo_thesis_guide": True}
        )
        assert enabled_router.is_skill_blocked("Thesis_guide.md") is False
        assert enabled_router.is_skill_allowed("thesis-master-guide") is True

    def test_scoping_and_cross_sectional_block_sr_discussion_and_grade(self):
        for stype in ("scoping", "cross-sectional", "narrative"):
            r = StudyRouter.from_spec_dict({"study_type": stype})
            assert r.is_skill_blocked("systematic-review-discussion") is True
            assert r.is_skill_blocked("grade") is True
            assert r.allows_grade() is False

        sr = StudyRouter.from_spec_dict({"study_type": "systematic"})
        umb = StudyRouter.from_spec_dict({"study_type": "umbrella"})
        assert sr.is_skill_allowed("systematic-review-discussion") is True
        assert sr.allows_grade() is True
        assert umb.allows_grade() is True

    def test_humanizer_defaults_to_general_unless_noora_opted_in(self):
        default_router = StudyRouter.from_spec_dict({"study_type": "systematic"})
        assert default_router.spec.humanizer_profile == "general"
        assert default_router.resolve_humanizer_keywords() == ["humanizer_general"]
        assert default_router.is_skill_blocked("humanizer_noora") is True

        hum_default = HumanizerSpecialist()
        assert hum_default.folder_keywords == ["humanizer_general"]
        ctx_default = hum_default.load_context()
        assert "humanizer" in ctx_default.lower()
        assert "Humanizer-Noora" not in ctx_default

        noora_router = StudyRouter.from_spec_dict(
            {"study_type": "systematic", "humanizer_profile": "noora"}
        )
        assert noora_router.is_skill_blocked("humanizer_noora") is False
        assert "humanizer_noora" in noora_router.resolve_humanizer_keywords()
        hum_noora = HumanizerSpecialist(study_router=noora_router)
        assert "humanizer_noora" in hum_noora.folder_keywords

    def test_skill_registry_respects_blocked_skills(self):
        reg = SkillRegistry().load()
        scoping = StudyRouter.from_spec_dict({"study_type": "scoping"})
        matched = reg.match_skill_for_task(
            "Write the Discussion for my systematic review and meta-analysis with GRADE certainty",
            blocked_skills=scoping.get_blocked_skills(),
        )
        assert matched != "systematic-review-discussion"

    def test_specialist_load_context_excludes_blocked_skills(self):
        router = StudyRouter.from_spec_dict(
            {
                "study_type": "scoping",
                "blocked_skills": ["results-section-revision"],
            }
        )
        sp = CoreWriterSpecialist(study_router=router)
        ctx = sp.load_context("Revise my Results section, it reads like stitched figure captions")
        assert "name: results-section-revision" not in ctx

    @pytest.mark.parametrize(
        "study_type",
        ["systematic", "umbrella", "scoping", "cross-sectional", "thesis"],
    )
    def test_section_level_search_lock_enforced_on_structured_designs(self, study_type):
        router = StudyRouter.from_spec_dict({"study_type": study_type})
        assert router.is_web_search_allowed("Methods") is False
        assert router.is_web_search_allowed("Methodology") is False
        assert router.is_web_search_allowed("Material and Methods") is False
        assert router.is_web_search_allowed("Results") is False
        assert router.is_web_search_allowed("Title and Abstract") is False
        assert router.is_web_search_allowed("References") is False

        assert router.is_web_search_allowed("Introduction") is True
        assert router.is_web_search_allowed("Literature Review") is True
        assert router.is_web_search_allowed("Discussion") is True

    def test_narrative_allows_web_search_everywhere(self):
        router = StudyRouter.from_spec_dict({"study_type": "narrative"})
        assert router.is_web_search_allowed("Methods") is True
        assert router.is_web_search_allowed("Results") is True
        assert router.is_web_search_allowed("Discussion") is True

    def test_main_cli_enforces_search_lock_on_methods_and_results(self, tmp_path):
        import main as app_main

        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "study_spec.json").write_text(
            json.dumps({"study_type": "cross-sectional", "title": "Cross Sectional Study"}),
            encoding="utf-8",
        )
        (proj / "notes.md").write_text("N = 120 patients.", encoding="utf-8")
        out_dir = tmp_path / "out"

        runner = CliRunner()
        with patch.object(app_main.ResearchOrchestrator, "deep_search") as mock_search, \
             patch.object(app_main.CoreWriterSpecialist, "execute", return_value="Drafted text."), \
             patch.object(app_main.ProofReaderSpecialist, "execute", return_value="Audited text."), \
             patch.object(app_main, "verify_and_report_references", return_value=(0, [])), \
             patch.object(app_main, "convert_markdown_to_docx"):
            res = runner.invoke(
                app_main.main,
                [
                    "--topic", "Cross sectional study",
                    "--project-dir", str(proj),
                    "--sections", "Methodology,Results",
                    "--output-dir", str(out_dir),
                    "--output-format", "md",
                ],
            )
        assert res.exit_code == 0, res.output
        mock_search.assert_not_called()
        assert "Section-Level Search Lock" in res.output


# ---------------------------------------------------------------------------
# 3. ThesisStateManager (--chapter checkpointing)
# ---------------------------------------------------------------------------

class TestThesisStateManager:
    def test_chapter_checkpoint_and_consistency_checks(self, tmp_path):
        mgr = ThesisStateManager(tmp_path, thesis_title="Biomarkers in Periodontitis")
        mgr.lock_objective("Evaluate salivary MMP-8 levels across stage III periodontitis.")
        mgr.set_operational_definition("CAL", "Clinical attachment loss measured at 6 sites.")
        mgr.set_sample_count("total_patients", 120)
        mgr.save()

        chap_text = (
            "## Material and Methods\n"
            "We enrolled total_patients n = 120 adults. "
            "Matrix metalloproteinase-8 (MMP-8) was quantified via ELISA.\n"
            "Table 1: Baseline demographics.\n"
            "Figure 1: Study flowchart.\n"
        )
        entry = mgr.checkpoint_chapter("Material and Methods", chap_text, file_path=tmp_path / "ch3.md")
        assert entry["word_count"] > 10
        assert (tmp_path / "thesis_state.json").is_file()

        reloaded = ThesisStateManager(tmp_path)
        assert reloaded.state.sample_counts["total_patients"] == 120
        assert reloaded.state.abbreviations["MMP-8"] == "Matrix metalloproteinase-8"
        assert len(reloaded.state.table_registry) == 1
        assert len(reloaded.state.figure_registry) == 1
        assert "Material and Methods" in reloaded.state.chapters

        drifted_results = (
            "In total_patients n = 98, Myeloperoxidase-8 (MMP-8) increased."
        )
        warnings = reloaded.check_consistency("Results", drifted_results)
        assert any("expected 120, found 98" in w for w in warnings)
        assert any("redefined" in w for w in warnings)

        prompt_ctx = reloaded.to_prompt_context()
        assert "total_patients: 120" in prompt_ctx
        assert "MMP-8: Matrix metalloproteinase-8" in prompt_ctx
