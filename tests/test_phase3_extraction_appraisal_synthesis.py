"""Offline unit and integration tests for Phase 3 (Extraction, Appraisal, Synthesis) + Carryover Upgrades."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from meddraft_ai import cli
from meddraft_ai.appraisal.amstar2_robis import (
    AMSTAR2_CRITICAL_ITEMS,
    AMSTAR2ROBISAssessor,
    ReviewAppraisalInput,
    compute_amstar2_from_signaling,
    compute_robis_from_signaling,
    export_amstar2_robis_outputs,
)
from meddraft_ai.appraisal.common import SignalingAnswer, SignalingBatchResponse
from meddraft_ai.appraisal.inspect_sr import (
    InspectSREngine,
    InspectSRStudyInput,
    check_crossref_and_pubmed_notices,
    check_trial_registration_timing,
    compute_welch_p_value,
    export_inspect_sr_outputs,
    run_baseline_sanity_checks,
)
from meddraft_ai.appraisal.jbi_nos import (
    JBINOSAssessor,
    JBINOSStudyInput,
    compute_jbi_from_signaling,
    compute_nos_from_signaling,
    export_jbi_nos_outputs,
)
from meddraft_ai.appraisal.rob2 import (
    RoB2Assessor,
    RoB2StudyInput,
    compute_rob2_from_signaling,
    export_rob2_outputs,
    score_rob2_domain1,
    score_rob2_domain2,
)
from meddraft_ai.appraisal.robins_i import (
    RobinsIAssessor,
    RobinsIStudyInput,
    compute_robins_i_from_signaling,
    export_robins_i_outputs,
)
from meddraft_ai.core.async_runner import run_bounded_async, run_coro_sync
from meddraft_ai.core.config import Config
from meddraft_ai.core.skill_registry import REGISTERED_PROMPT_SUBDIRS, SkillRegistry
from meddraft_ai.core.study_router import StudyRouter
from meddraft_ai.extraction.parse_cache import DoclingParseCache, compute_pdf_sha256
from meddraft_ai.extraction.template_extractor import (
    NOT_REPORTED,
    TemplateExtractorSpecialist,
    export_extraction_review_csv,
    load_extraction_template,
    save_extracted_studies_meta,
)
from meddraft_ai.screening.active_screener import AIBatchScreener, AIScreeningResponse
from meddraft_ai.screening.audit_sync import sync_audit_directory, sync_csv_file
from meddraft_ai.screening.db import ScreeningDB
from meddraft_ai.synthesis.cca_overlap import (
    DiscordanceWriter,
    ReviewMetadataForCCA,
    compute_cca_overlap,
    export_cca_outputs,
    pieper_cca_band,
)
from meddraft_ai.synthesis.grade_engine import (
    GRADEEngine,
    GRADEOutcomeInput,
    compute_grade_profile,
    export_grade_outputs,
)


def _write_dummy_pdf(path: Path, body: str = "%PDF-1.4\n% Dummy PDF\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body.encode("utf-8"))
    return path


def _fake_parser_factory(page_map: dict[int, str], calls_counter: list[str] | None = None):
    def _parse(pdf_path: Path) -> dict[str, Any]:
        if calls_counter is not None:
            calls_counter.append(str(pdf_path))
        return {
            "page_texts": page_map,
            "tables_data": [],
            "metadata": {"study_id": pdf_path.stem},
            "parser_backend": "test_mock_docling",
        }

    return _parse


# ---------------------------------------------------------------------------
# 1. Carryover Upgrades: Config, requirements, SHA-256 Parse Cache & Semaphore
# ---------------------------------------------------------------------------

def test_requirements_and_config_carryover(tmp_path: Path):
    req_text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
    assert "asreview>=2.0.0" in req_text
    assert Config().LLM_MAX_CONCURRENCY >= 1


def test_docling_sha256_parse_cache_hit_and_miss(tmp_path: Path):
    pdf_a = _write_dummy_pdf(tmp_path / "study_a.pdf", "PDF-A-CONTENT")
    pdf_a_copy = _write_dummy_pdf(tmp_path / "study_a_copy.pdf", "PDF-A-CONTENT")
    pdf_b = _write_dummy_pdf(tmp_path / "study_b.pdf", "PDF-B-DIFFERENT")

    cache = DoclingParseCache(tmp_path / "cache" / "docling_cache.db")
    calls: list[str] = []
    parser = _fake_parser_factory(
        {
            1: "Abstract\nRandomized trial in Periodontitis. Methods\nConfounders: smoking, age.",
            2: "Results\nMean CAL gain was 1.8 mm (n=40). Ethics approved IRB-2024-01.",
        },
        calls,
    )

    first = cache.get_or_parse(pdf_a, parser_fn=parser)
    assert first.cache_hit is False
    assert first.pdf_hash == compute_pdf_sha256(pdf_a)
    assert "methods" in first.imrad_chunks
    assert len(calls) == 1

    # Same file AND byte-identical copy hit cache without re-parsing
    second = cache.get_or_parse(pdf_a, parser_fn=parser)
    third = cache.get_or_parse(pdf_a_copy, parser_fn=parser)
    assert second.cache_hit is True
    assert third.cache_hit is True
    assert len(calls) == 1

    # Different PDF hashes cleanly and misses once
    fourth = cache.get_or_parse(pdf_b, parser_fn=parser)
    assert fourth.cache_hit is False
    assert len(calls) == 2
    assert cache.count() == 2


def test_bounded_async_concurrency_respects_semaphore_cap():
    active = 0
    peak = 0

    async def _work(item: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return item * 2

    results = run_coro_sync(run_bounded_async(list(range(10)), _work, max_concurrency=3))
    assert results == [i * 2 for i in range(10)]
    assert peak <= 3
    assert peak >= 2


def test_ai_batch_screener_bounded_async_updates_db(tmp_path: Path):
    db = ScreeningDB(tmp_path / "screening.db")
    db.insert_records(
        [
            {
                "title": f"Randomized Trial {i}",
                "abstract": "Patients with Stage III periodontitis treated with scaling and root planing.",
                "year": 2024,
            }
            for i in range(5)
        ]
    )

    class _MockScreeningLLM:
        def __init__(self) -> None:
            self.stages: list[str] = []

        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            self.stages.append(str(stage))
            await asyncio.sleep(0.005)
            return AIScreeningResponse(
                decision="INCLUDE",
                exclusion_code="",
                ai_confidence=0.92,
                verbatim_abstract_quote="Patients with Stage III periodontitis",
            )

    llm = _MockScreeningLLM()
    screener = AIBatchScreener("Periodontitis SRP PICO", llm_client=llm)  # type: ignore[arg-type]
    out = screener.screen_db(db, mode="ai_reviewer_2", max_concurrency=2)
    assert len(out) == 5
    assert all(s == "screening" for s in llm.stages)
    assert all(r["decision"] == "INCLUDE" for r in out)


# ---------------------------------------------------------------------------
# 2. Stage 1: Template-Driven Data Extraction + Strict NOT_REPORTED + Sync
# ---------------------------------------------------------------------------

def test_template_extractor_yaml_json_not_reported_and_sync_overrides(tmp_path: Path):
    template_yaml = tmp_path / "extraction_template.yaml"
    template_yaml.write_text(
        """
template_name: perio_rct_template
fields:
  - field: sample_size
    type: number
    help_text: Total randomized participants
    required_anchor: true
    target_section: Methods
  - field: study_design
    type: enum
    allowed_values: [RCT, Cohort, Cross-Sectional]
    required_anchor: true
    target_section: Methods
  - field: blinding_reported
    type: boolean
    required_anchor: true
  - field: primary_outcome_unit
    type: string
    required_anchor: true
  - field: follow_up_timepoints
    type: list
    required_anchor: false
""",
        encoding="utf-8",
    )
    tpl = load_extraction_template(template_yaml)
    assert tpl.template_name == "perio_rct_template"
    assert len(tpl.fields) == 5

    pdf1 = _write_dummy_pdf(tmp_path / "trial1.pdf", "TRIAL1-DATA")
    parser = _fake_parser_factory(
        {
            1: "Methods\nThis parallel RCT randomized 84 patients across two arms. Assessments at 3 months; 6 months.",
            2: "Results\nProbing depth reduction measured in mm. Allocation was open-label without blinding.",
        }
    )

    class _MockExtractionLLM:
        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            assert stage == "extraction"
            return response_model.model_validate(
                {
                    "cells": [
                        {
                            "field": "sample_size",
                            "value": 84,
                            "verbatim_quote": "randomized 84 patients across two arms",
                            "page": 1,
                            "section": "Methods",
                        },
                        {
                            "field": "study_design",
                            "value": "RCT",
                            "verbatim_quote": "This parallel RCT randomized 84 patients",
                            "page": 1,
                            "section": "Methods",
                        },
                        {
                            "field": "blinding_reported",
                            "value": "N/A",  # Must normalize strictly to NOT_REPORTED
                            "verbatim_quote": "",
                            "page": None,
                            "section": "Methods",
                        },
                        {
                            "field": "primary_outcome_unit",
                            "value": "mm",
                            "verbatim_quote": "hallucinated non-existent text snippet",
                            "page": 2,
                            "section": "Results",
                        },
                        {
                            "field": "follow_up_timepoints",
                            "value": ["3 months", "6 months"],
                            "verbatim_quote": "3 months; 6 months",
                            "page": 1,
                            "section": "Methods",
                        },
                    ]
                }
            )

    extractor = TemplateExtractorSpecialist(
        tpl,
        llm_client=_MockExtractionLLM(),  # type: ignore[arg-type]
        project_dir=tmp_path,
        parser_fn=parser,
    )
    res = extractor.extract_batch([("Smith2024", pdf1)], max_concurrency=2)
    assert len(res) == 1
    cells = res[0].cell_dict()
    assert cells["sample_size"].value == 84
    assert cells["sample_size"].verification_status == "VERIFIED"
    assert cells["study_design"].value == "RCT"
    assert cells["study_design"].verification_status == "VERIFIED"
    assert cells["blinding_reported"].value == NOT_REPORTED
    assert cells["blinding_reported"].verification_status == "NOT_REPORTED"
    assert cells["primary_outcome_unit"].verification_status == "UNVERIFIED_QUOTE"
    assert cells["follow_up_timepoints"].value == ["3 months", "6 months"]

    meta_p = save_extracted_studies_meta(res, tmp_path / "meta" / "extracted_studies.json")
    csv_p = export_extraction_review_csv(
        res, tmp_path / "audit_exports" / "extraction_review.csv", template=tpl
    )
    assert json.loads(meta_p.read_text(encoding="utf-8"))["locked"] is False

    # Simulate human editing human_override & human_verified in extraction_review.csv
    rows = list(csv.DictReader(csv_p.read_text(encoding="utf-8").splitlines()))
    for r in rows:
        r["human_verified"] = "true"
        if r["field"] == "blinding_reported":
            r["human_override"] = "false"
        elif r["field"] == "sample_size":
            r["human_override"] = "86"
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sync_rep = sync_csv_file(None, csv_p, require_human_verified=True)
    assert sync_rep.downstream_ready is True
    locked_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert locked_meta["locked"] is True
    cell_vals = {c["field"]: c for c in locked_meta["studies"][0]["cells"]}
    assert cell_vals["sample_size"]["value"] == 86
    assert cell_vals["sample_size"]["verification_status"] == "HUMAN_OVERRIDDEN"
    assert cell_vals["blinding_reported"]["value"] is False
    assert cell_vals["blinding_reported"]["verification_status"] == "HUMAN_OVERRIDDEN"


# ---------------------------------------------------------------------------
# 3. Stage 2: INSPECT-SR, RoB 2, ROBINS-I, JBI/NOS, AMSTAR 2 / ROBIS
# ---------------------------------------------------------------------------

def test_inspect_sr_hybrid_stats_api_and_quarantine(tmp_path: Path):
    # Deterministic statistical sanity checks
    flags = run_baseline_sanity_checks(
        {
            "total_n": 100,
            "arm_ns": [45, 45],  # sum=90 != 100
            "percentages": [{"label": "Male %", "count": 20, "denom": 50, "reported_pct": 105.0}],
            "continuous_vars": [
                {
                    "name": "Age",
                    "arms": [
                        {"name": "Tx", "n": 50, "mean": 45.0, "sd": 5.0},
                        {"name": "Ctrl", "n": 50, "mean": 45.0, "sd": 5.0},
                    ],
                },
                {
                    "name": "Baseline CAL",
                    "arms": [
                        {"name": "Tx", "n": 50, "mean": 5.5, "sd": 0.8},
                        {"name": "Ctrl", "n": 50, "mean": 3.5, "sd": 0.8},
                    ],
                    "reported_p": 0.82,  # Actual Welch p is < 0.0001
                },
            ],
        }
    )
    codes = {f.code for f in flags}
    assert "STAT_SAMPLE_SUM_MISMATCH" in codes
    assert "STAT_IMPOSSIBLE_PERCENTAGE" in codes
    assert "STAT_PVALUE_INCONSISTENCY" in codes

    t_stat, welch_p = compute_welch_p_value(50, 5.5, 0.8, 50, 3.5, 0.8)
    assert t_stat > 10.0
    assert welch_p < 0.001

    # Registration timing check (retrospective > 30 days)
    reg_status, reg_flags, _ = check_trial_registration_timing(
        "NCT01234567",
        ctg_fetcher=lambda _nct: {
            "protocolSection": {
                "statusModule": {
                    "startDateStruct": {"date": "2022-01-01"},
                    "studyFirstPostDateStruct": {"date": "2022-06-01"},
                }
            }
        },
    )
    assert reg_status == "retrospective"
    assert reg_flags and reg_flags[0].code == "REG_RETROSPECTIVE"

    # CrossRef retraction check
    ret_status, pub_flags, _ = check_crossref_and_pubmed_notices(
        doi="10.1000/fake-retracted",
        http_get_json=lambda _u: {
            "message": {"update-to": [{"type": "retraction", "label": "Retracted"}]}
        },
    )
    assert ret_status == "retracted"
    assert pub_flags[0].severity == "CRITICAL"

    # Full engine batch run + CSV -> sync-overrides
    pdf = _write_dummy_pdf(tmp_path / "rct_bad.pdf", "BAD-TRIAL")
    parser = _fake_parser_factory(
        {1: "Approved by University IRB-2023. All patients gave written informed consent."}
    )

    class _MockInspectLLM:
        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            return SignalingBatchResponse(
                answers=[
                    SignalingAnswer(
                        question_id="INSP_ETHICS",
                        answer="YES",
                        verbatim_quote="Approved by University IRB-2023",
                        page=1,
                    ),
                    SignalingAnswer(
                        question_id="INSP_CONSENT",
                        answer="YES",
                        verbatim_quote="All patients gave written informed consent",
                        page=1,
                    ),
                ]
            )

    engine = InspectSREngine(
        llm_client=_MockInspectLLM(),  # type: ignore[arg-type]
        project_dir=tmp_path,
        ctg_fetcher=lambda _nct: {
            "protocolSection": {
                "statusModule": {
                    "startDateStruct": {"date": "2022-01-01"},
                    "studyFirstPostDateStruct": {"date": "2021-12-01"},
                }
            }
        },
        http_get_json=lambda _u: {"message": {"update-to": [{"type": "retraction"}]}},
        parser_fn=parser,
    )
    res = engine.evaluate_batch(
        [InspectSRStudyInput(study_id="BadRCT", pdf_path=str(pdf), doi="10.1000/x", nct_id="NCT99999999")]
    )
    assert res[0].status == "QUARANTINE"
    assert res[0].exclude_in_primary_sensitivity is True

    meta_p, csv_p = export_inspect_sr_outputs(
        res,
        meta_path=tmp_path / "meta" / "inspect_sr_results.json",
        csv_path=tmp_path / "audit_exports" / "inspect_sr_review.csv",
    )
    # Human overrides QUARANTINE -> CONCERN in CSV
    rows = list(csv.DictReader(csv_p.read_text(encoding="utf-8").splitlines()))
    rows[0]["human_verified"] = "true"
    rows[0]["human_override"] = "CONCERN"
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sync_csv_file(None, csv_p, meta_dir=tmp_path / "meta", require_human_verified=True)
    updated_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert updated_meta["locked"] is True
    assert updated_meta["results"][0]["status"] == "CONCERN"


def test_rob2_official_decision_trees_and_protocol_linking(tmp_path: Path):
    # Official rule: unconcealed allocation (1.2=N) -> Domain 1 High regardless of 1.1/1.3
    assert score_rob2_domain1({"1.1": "Y", "1.2": "N", "1.3": "N"}) == "High"
    assert score_rob2_domain1({"1.1": "Y", "1.2": "Y", "1.3": "N"}) == "Low"
    assert score_rob2_domain2(
        {"2.1": "Y", "2.2": "Y", "2.3": "N", "2.4": "NI", "2.5": "NI", "2.6": "Y", "2.7": "NI"}
    ) == "Low"

    all_low_answers = [
        SignalingAnswer(question_id="1.1", answer="Y", verbatim_quote="computer random number generator", page=1),
        SignalingAnswer(question_id="1.2", answer="Y", verbatim_quote="opaque sealed envelopes", page=1),
        SignalingAnswer(question_id="1.3", answer="N", verbatim_quote="groups balanced at baseline", page=1),
        SignalingAnswer(question_id="2.1", answer="N"),
        SignalingAnswer(question_id="2.2", answer="N"),
        SignalingAnswer(question_id="2.3", answer="N"),
        SignalingAnswer(question_id="2.6", answer="Y"),
        SignalingAnswer(question_id="3.1", answer="Y"),
        SignalingAnswer(question_id="4.1", answer="N"),
        SignalingAnswer(question_id="4.2", answer="N"),
        SignalingAnswer(question_id="4.3", answer="N"),
        SignalingAnswer(question_id="5.1", answer="Y"),
        SignalingAnswer(question_id="5.2", answer="N"),
        SignalingAnswer(question_id="5.3", answer="N"),
    ]
    det = compute_rob2_from_signaling(all_low_answers, study_id="RCT1", outcome="CAL Gain")
    assert det.overall_rating == "Low"

    pdf = _write_dummy_pdf(tmp_path / "rob2_study.pdf", "ROB2")
    captured_prompts: list[str] = []

    class _MockRoB2LLM:
        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            captured_prompts.append(user_prompt)
            return SignalingBatchResponse(answers=all_low_answers)

    assessor = RoB2Assessor(
        llm_client=_MockRoB2LLM(),  # type: ignore[arg-type]
        project_dir=tmp_path,
        ctg_fetcher=lambda _nct: {
            "protocolSection": {
                "outcomesModule": {"primaryOutcomes": [{"measure": "CAL Gain at 6 months"}]},
                "designModule": {"designInfo": {"allocation": "RANDOMIZED"}},
            }
        },
        parser_fn=_fake_parser_factory({1: "computer random number generator and opaque sealed envelopes"}),
    )
    batch_res = assessor.assess_batch(
        [RoB2StudyInput(study_id="RCT1", outcome="CAL Gain", pdf_path=str(pdf), nct_id="NCT00011122")]
    )
    assert batch_res[0].protocol_linked is True
    assert "CAL Gain at 6 months" in captured_prompts[0]
    assert batch_res[0].overall_rating == "Low"

    meta_p, csv_p = export_rob2_outputs(
        batch_res,
        meta_path=tmp_path / "meta" / "rob2_results.json",
        csv_path=tmp_path / "audit_exports" / "rob2_review.csv",
    )
    # Human overrides Domain 1 -> High in CSV; sync-overrides must recompute overall_rating = High!
    rows = list(csv.DictReader(csv_p.read_text(encoding="utf-8").splitlines()))
    for r in rows:
        r["human_verified"] = "true"
        if r["domain_or_item"] == "D1_randomization":
            r["human_override"] = "High"
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sync_csv_file(None, csv_p, meta_dir=tmp_path / "meta", require_human_verified=True)
    recomputed = json.loads(meta_p.read_text(encoding="utf-8"))
    assert recomputed["results"][0]["overall_rating"] == "High"


def test_robins_i_injects_studyspec_confounders_and_cointerventions(tmp_path: Path):
    spec_path = tmp_path / "study_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "study_type": "systematic",
                "title": "NRSI Review",
                "pre_specified_confounders": ["smoking status", "baseline HbA1c"],
                "co_interventions": ["chlorhexidine rinse", "systemic antibiotics"],
            }
        ),
        encoding="utf-8",
    )
    router = StudyRouter.from_project_dir(tmp_path)
    pdf = _write_dummy_pdf(tmp_path / "nrsi.pdf", "NRSI")
    prompts_seen: list[str] = []

    class _MockRobinsLLM:
        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            prompts_seen.append(user_prompt)
            return SignalingBatchResponse(
                answers=[
                    SignalingAnswer(question_id="1.1", answer="Y", verbatim_quote="observational cohort", page=1),
                    SignalingAnswer(question_id="1.4", answer="N", verbatim_quote="unadjusted analysis", page=1),
                    SignalingAnswer(question_id="1.6", answer="N"),
                    SignalingAnswer(question_id="2.1", answer="N"),
                    SignalingAnswer(question_id="2.4", answer="Y"),
                    SignalingAnswer(question_id="3.1", answer="Y"),
                    SignalingAnswer(question_id="3.2", answer="Y"),
                    SignalingAnswer(question_id="3.3", answer="N"),
                    SignalingAnswer(question_id="4.1", answer="N"),
                    SignalingAnswer(question_id="4.3", answer="Y"),
                    SignalingAnswer(question_id="5.1", answer="Y"),
                    SignalingAnswer(question_id="5.3", answer="N"),
                    SignalingAnswer(question_id="6.1", answer="N"),
                    SignalingAnswer(question_id="6.3", answer="Y"),
                    SignalingAnswer(question_id="7.1", answer="N"),
                    SignalingAnswer(question_id="7.2", answer="N"),
                    SignalingAnswer(question_id="7.3", answer="N"),
                ]
            )

    assessor = RobinsIAssessor(
        llm_client=_MockRobinsLLM(),  # type: ignore[arg-type]
        project_dir=tmp_path,
        study_spec=router.spec,
        parser_fn=_fake_parser_factory({1: "observational cohort with unadjusted analysis"}),
    )
    res = assessor.assess_batch([RobinsIStudyInput(study_id="Cohort1", pdf_path=str(pdf))])
    assert "smoking status" in prompts_seen[0]
    assert "baseline HbA1c" in prompts_seen[0]
    assert "chlorhexidine rinse" in prompts_seen[0]
    assert res[0].domains["D1_confounding"].rating == "Serious"
    assert res[0].overall_rating == "Serious"
    meta_p, csv_p = export_robins_i_outputs(
        res,
        meta_path=tmp_path / "meta" / "robins_i_results.json",
        csv_path=tmp_path / "audit_exports" / "robins_i_review.csv",
    )
    assert meta_p.is_file() and csv_p.is_file()


def test_jbi_nos_and_amstar2_robis_deterministic_scoring(tmp_path: Path):
    # JBI Cross-sectional: 6 YES / 8 applicable = 75% -> High quality (Low RoB)
    jbi_ans = [
        SignalingAnswer(question_id=f"JBI_CS_{i}", answer="YES" if i <= 6 else "NO")
        for i in range(1, 9)
    ]
    jbi_res = compute_jbi_from_signaling(jbi_ans, study_id="CS1", tool="jbi_cross_sectional")
    assert jbi_res.score_value == 6.0
    assert jbi_res.percentage == 75.0
    assert "Low risk" in jbi_res.overall_rating

    # NOS Cohort: Selection=4, Comparability=2, Outcome=2 -> 8/9 stars -> Good
    nos_ans = [
        SignalingAnswer(question_id="NOS_COH_S1", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_S2", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_S3", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_S4", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_C1", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_C2", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_O1", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_O2", answer="YES"),
        SignalingAnswer(question_id="NOS_COH_O3", answer="NO"),
    ]
    nos_res = compute_nos_from_signaling(nos_ans, study_id="COH1", tool="nos_cohort")
    assert nos_res.score_value == 8.0
    assert nos_res.subscale_scores["Comparability"] == 2
    assert nos_res.overall_rating == "Good"

    # AMSTAR 2: Critical vs Non-Critical & PARTIAL_YES rule
    assert AMSTAR2_CRITICAL_ITEMS == frozenset({2, 4, 7, 9, 11, 13, 15})
    # Case A: PARTIAL_YES on critical items 2 & 4, NO on 2 non-critical items (10, 16) -> Moderate
    base_yes = [
        SignalingAnswer(
            question_id=f"AMSTAR2_{i}",
            answer=("PARTIAL_YES" if i in {2, 4} else ("NO" if i in {10, 16} else "YES")),
        )
        for i in range(1, 17)
    ]
    am_mod = compute_amstar2_from_signaling(base_yes, review_id="SR_Mod")
    assert am_mod.critical_flaws == []
    assert am_mod.non_critical_weaknesses == [10, 16]
    assert am_mod.overall_confidence == "Moderate"

    # Case B: 1 critical flaw (Item 7=NO) -> Low
    crit1 = compute_amstar2_from_signaling(
        [SignalingAnswer(question_id=f"AMSTAR2_{i}", answer=("NO" if i == 7 else "YES")) for i in range(1, 17)],
        review_id="SR_Low",
    )
    assert crit1.critical_flaws == [7]
    assert crit1.overall_confidence == "Low"

    # Case C: 2 critical flaws (Items 2 & 13 = NO) -> Critically Low
    crit2 = compute_amstar2_from_signaling(
        [SignalingAnswer(question_id=f"AMSTAR2_{i}", answer=("NO" if i in {2, 13} else "YES")) for i in range(1, 17)],
        review_id="SR_CLow",
    )
    assert crit2.overall_confidence == "Critically Low"

    # ROBIS: All Y -> Low risk
    robis_all_y = compute_robis_from_signaling(
        [
            SignalingAnswer(question_id=qid, answer="Y")
            for qid, _dom, _qt in [
                ("ROBIS_1.1", "", ""), ("ROBIS_1.2", "", ""), ("ROBIS_1.3", "", ""), ("ROBIS_1.4", "", ""), ("ROBIS_1.5", "", ""),
                ("ROBIS_2.1", "", ""), ("ROBIS_2.2", "", ""), ("ROBIS_2.3", "", ""), ("ROBIS_2.4", "", ""), ("ROBIS_2.5", "", ""),
                ("ROBIS_3.1", "", ""), ("ROBIS_3.2", "", ""), ("ROBIS_3.3", "", ""), ("ROBIS_3.4", "", ""), ("ROBIS_3.5", "", ""),
                ("ROBIS_4.1", "", ""), ("ROBIS_4.2", "", ""), ("ROBIS_4.3", "", ""), ("ROBIS_4.4", "", ""), ("ROBIS_4.5", "", ""), ("ROBIS_4.6", "", ""),
                ("ROBIS_P3_A", "", ""), ("ROBIS_P3_B", "", ""), ("ROBIS_P3_C", "", ""),
            ]
        ],
        review_id="SR_Clean",
    )
    assert robis_all_y.overall_risk == "Low"

    # Exercise JBINOSAssessor + AMSTAR2ROBISAssessor batch + CSV export + sync-overrides
    pdf = _write_dummy_pdf(tmp_path / "obs_sr.pdf", "OBS-AND-SR")
    parser = _fake_parser_factory({1: "Cohort included consecutively with blinded outcome assessment."})

    class _MockObsSrLLM:
        async def aquery_structured(self, system_prompt, user_prompt, response_model, temperature=0.0, stage=None, **_kw):
            if "JBI_CS_" in user_prompt or "JBI_" in user_prompt:
                return SignalingBatchResponse(answers=jbi_ans)
            return SignalingBatchResponse(answers=base_yes)

    jbi_assessor = JBINOSAssessor(llm_client=_MockObsSrLLM(), project_dir=tmp_path, parser_fn=parser)  # type: ignore[arg-type]
    jbi_batch = jbi_assessor.assess_batch([JBINOSStudyInput(study_id="CS1", tool="jbi_cross_sectional", pdf_path=str(pdf))])
    _, jbi_csv = export_jbi_nos_outputs(
        jbi_batch,
        meta_path=tmp_path / "meta" / "jbi_nos_results.json",
        csv_path=tmp_path / "audit_exports" / "jbi_nos_review.csv",
    )
    am_assessor = AMSTAR2ROBISAssessor(llm_client=_MockObsSrLLM(), project_dir=tmp_path, parser_fn=parser)  # type: ignore[arg-type]
    am_batch = am_assessor.assess_batch([ReviewAppraisalInput(review_id="SR_Mod", mode="amstar2", pdf_path=str(pdf))])
    _, am_csv = export_amstar2_robis_outputs(
        am_batch,
        meta_path=tmp_path / "meta" / "amstar2_robis_results.json",
        csv_path=tmp_path / "audit_exports" / "amstar2_robis_review.csv",
    )
    assert sync_csv_file(None, jbi_csv, meta_dir=tmp_path / "meta").downstream_ready is True
    assert sync_csv_file(None, am_csv, meta_dir=tmp_path / "meta").downstream_ready is True

    # Direct compute_robins_i_from_signaling deterministic sanity check
    ri_direct = compute_robins_i_from_signaling(
        [SignalingAnswer(question_id="1.1", answer="N"), SignalingAnswer(question_id="1.6", answer="N")],
        study_id="NRSI_Clean",
        pre_specified_confounders=["age"],
    )
    assert ri_direct.pre_specified_confounders == ["age"]
    assert ri_direct.domains["D1_confounding"].rating == "Low"


# ---------------------------------------------------------------------------
# 4. Stage 3: CCA Overlap + DiscordanceWriter & GRADE Engine
# ---------------------------------------------------------------------------

def test_cca_overlap_math_pairwise_bands_and_discordance_writer(tmp_path: Path):
    # r = 4 primary studies across c = 3 reviews:
    # R1: {S1, S2, S3}, R2: {S2, S3, S4}, R3: {S1, S3} -> N = 3 + 3 + 2 = 8
    # Overall CCA = (8 - 4) / (4*3 - 4) = 4 / 8 = 0.50 -> 50.0% ("very high")
    cca = compute_cca_overlap(
        {
            "Review_2022": ["Smith 2018", "Lee 2019", "Khan 2020"],
            "Review_2023": ["Lee 2019", "Khan 2020", "Patel 2021"],
            "Review_2024": ["Smith 2018", "Khan 2020"],
        }
    )
    assert cca.c_reviews == 3
    assert cca.r_unique_primary_studies == 4
    assert cca.n_total_occurrences == 8
    assert cca.overall_cca == pytest.approx(0.5)
    assert cca.overall_cca_percent == 50.0
    assert cca.overall_band == "very high"
    assert len(cca.pairwise_cca) == 3

    # Verify Pieper bands boundaries
    assert pieper_cca_band(0.02) == "slight"
    assert pieper_cca_band(0.07) == "moderate"
    assert pieper_cca_band(0.12) == "high"
    assert pieper_cca_band(0.18) == "very high"

    # DiscordanceWriter calls WRITING_MODEL only when review directions diverge
    reviews_meta = [
        ReviewMetadataForCCA(
            review_id="Review_2022",
            search_date="2022-01",
            amstar2_rating="High",
            conclusion_direction="Positive",
            primary_studies=["Smith 2018", "Lee 2019", "Khan 2020"],
        ),
        ReviewMetadataForCCA(
            review_id="Review_2024",
            search_date="2024-06",
            amstar2_rating="Low",
            conclusion_direction="Null",
            primary_studies=["Smith 2018", "Khan 2020"],
        ),
    ]

    class _MockWritingLLM:
        def query(self, system_prompt, user_prompt, stage=None, **_kw):
            assert stage == "writing"
            assert "Overall CCA = 50.00%" in user_prompt
            return "Discordance arises from differing search cutoffs (2022-01 vs 2024-06) and AMSTAR 2 quality."

    writer = DiscordanceWriter(llm_client=_MockWritingLLM())  # type: ignore[arg-type]
    assert writer.has_discordance(reviews_meta) is True
    cca.discordance_narrative = writer.draft_discordance_explanation(cca, reviews_meta)

    json_p, md_p, csv_p = export_cca_outputs(
        cca,
        meta_json_path=tmp_path / "meta" / "overlap_cca.json",
        meta_md_path=tmp_path / "meta" / "overlap_cca.md",
        csv_path=tmp_path / "audit_exports" / "overlap_matrix.csv",
        reviews=reviews_meta,
    )
    assert json_p.is_file()
    assert "Overall Corrected Covered Area (CCA):** 50.00%" in md_p.read_text(encoding="utf-8")
    assert csv_p.is_file()


def test_grade_engine_reads_locked_meta_and_inspect_sr(tmp_path: Path):
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    # Create locked RoB 2 + INSPECT-SR meta files
    (meta_dir / "rob2_results.json").write_text(
        json.dumps(
            {
                "locked": True,
                "results": [
                    {"study_id": "S1", "outcome": "CAL Gain", "overall_rating": "High"},
                    {"study_id": "S2", "outcome": "CAL Gain", "overall_rating": "Low"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "inspect_sr_results.json").write_text(
        json.dumps(
            {
                "locked": True,
                "results": [
                    {"study_id": "S1", "status": "QUARANTINE", "exclude_in_primary_sensitivity": True},
                    {"study_id": "S2", "status": "PASS", "exclude_in_primary_sensitivity": False},
                ],
            }
        ),
        encoding="utf-8",
    )

    profile = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="CAL Gain",
            study_design="rct",
            num_studies=2,
            total_participants=140,
            study_ids=["S1", "S2"],
            effect_measure="MD",
            effect_estimate=0.85,
            ci_lower=-0.10,
            ci_upper=1.80,  # crosses null 0.0 -> imprecision -1
            i2_percent=30.0,
            sensitivity_excludes_change_conclusion=True,
        ),
        meta_dir=meta_dir,
    )
    assert profile.starting_certainty == "High"
    assert profile.downgrades["risk_of_bias"].adjustment == -2  # High RoB -1 + sensitivity escalation -> -2
    assert profile.downgrades["imprecision"].adjustment == -1
    assert profile.final_score == 1  # 4 - 2 - 1 = 1
    assert profile.certainty == "Very Low"
    assert profile.inspect_sr_quarantined_studies == ["S1"]

    # Observational upgrade path (+1 large magnitude +1 dose-response when 0 downgrades)
    obs_up = compute_grade_profile(
        GRADEOutcomeInput(
            outcome="Mortality Reduction",
            study_design="observational",
            num_studies=6,
            total_participants=4200,
            effect_measure="RR",
            effect_estimate=0.35,
            ci_lower=0.22,
            ci_upper=0.55,
            i2_percent=18.0,
            dose_response_gradient=True,
            rob_ratings_override=["Low", "Low"],
            inspect_statuses_override=["PASS", "PASS"],
        )
    )
    assert obs_up.starting_certainty == "Low"
    assert obs_up.upgrades["large_magnitude"].adjustment == 1
    assert obs_up.upgrades["dose_response"].adjustment == 1
    assert obs_up.certainty == "High"  # 2 + 2 = 4 (High)

    class _MockSoFLLM:
        def query(self, sys_p, usr_p, stage=None, **_kw):
            assert stage == "writing"
            return "Downgraded twice for serious Risk of Bias (with INSPECT-SR sensitivity shift) and once for imprecision."

    g_engine = GRADEEngine(llm_client=_MockSoFLLM(), meta_dir=meta_dir)  # type: ignore[arg-type]
    profiles = g_engine.evaluate_all(
        [
            GRADEOutcomeInput(
                outcome="CAL Gain",
                study_design="rct",
                num_studies=2,
                total_participants=140,
                study_ids=["S1", "S2"],
                effect_measure="MD",
                effect_estimate=0.85,
                ci_lower=-0.10,
                ci_upper=1.80,
                sensitivity_excludes_change_conclusion=True,
            )
        ]
    )
    meta_out, csv_out = export_grade_outputs(
        profiles,
        meta_path=meta_dir / "grade_evidence_profile.json",
        csv_path=tmp_path / "audit_exports" / "grade_review.csv",
    )
    assert meta_out.is_file() and csv_out.is_file()
    sync_rep = sync_audit_directory(None, tmp_path / "audit_exports", meta_dir=meta_dir)
    assert "grade_review.csv" in sync_rep.files_synced


# ---------------------------------------------------------------------------
# 5. Skill Registry & End-to-End CLI Dispatch Tests
# ---------------------------------------------------------------------------


def test_phase3_prompts_registered_in_skill_registry():
    registry = SkillRegistry().load()
    expected = {
        "template-extractor",
        "inspect-sr-appraisal",
        "rob2-appraisal",
        "robins-i-appraisal",
        "jbi-nos-appraisal",
        "amstar2-robis-appraisal",
        "discordance-writer",
        "grade-sof-writer",
    }
    assert expected.issubset(set(REGISTERED_PROMPT_SUBDIRS))
    rel_prefixes = {Path(s["rel_path"]).parts[0] for s in registry.skills if Path(s["rel_path"]).parts}
    assert expected.issubset(rel_prefixes)
    for skill_name in expected:
        content = registry.get_skill(skill_name)
        assert f"name: {skill_name}" in content


def test_cli_cca_grade_and_sync_overrides_end_to_end(tmp_path: Path, capsys):
    proj = tmp_path / "umbrella_proj"
    proj.mkdir()

    cca_in = proj / "cca_input.json"
    cca_in.write_text(
        json.dumps(
            {
                "RevA": ["Study1", "Study2"],
                "RevB": ["Study2", "Study3"],
            }
        ),
        encoding="utf-8",
    )
    rc_cca = cli.main(["cca", "--project-dir", str(proj), "--input-json", str(cca_in)])
    assert rc_cca == 0
    out_cca = json.loads(capsys.readouterr().out)
    assert out_cca["success"] is True
    assert out_cca["overall_cca_percent"] == 33.33
    assert out_cca["overall_band"] == "very high"

    grade_in = proj / "grade_input.json"
    grade_in.write_text(
        json.dumps(
            {
                "outcome": "Tooth Survival",
                "study_design": "rct",
                "num_studies": 4,
                "total_participants": 500,
                "effect_measure": "RR",
                "effect_estimate": 1.35,
                "ci_lower": 1.12,
                "ci_upper": 1.62,
                "i2_percent": 15.0,
            }
        ),
        encoding="utf-8",
    )
    rc_grade = cli.main(["grade", "--project-dir", str(proj), "--input-json", str(grade_in)])
    assert rc_grade == 0
    out_grade = json.loads(capsys.readouterr().out)
    assert out_grade["success"] is True
    assert out_grade["profiles"][0]["certainty"] == "High"

    # Update grade_review.csv human_verified=true and sync via top-level `sync-overrides --project-dir`
    grade_csv = proj / "audit_exports" / "grade_review.csv"
    rows = list(csv.DictReader(grade_csv.read_text(encoding="utf-8").splitlines()))
    rows[0]["human_verified"] = "true"
    with grade_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rc_sync = cli.main(["sync-overrides", "--project-dir", str(proj), "--strict-verified"])
    assert rc_sync == 0
    out_sync = json.loads(capsys.readouterr().out)
    assert out_sync["downstream_ready"] is True
    assert json.loads((proj / "meta" / "grade_evidence_profile.json").read_text(encoding="utf-8"))["locked"] is True


def test_cli_extract_template_and_appraise_with_mocked_llm(tmp_path: Path, capsys):
    proj = tmp_path / "sys_proj"
    proj.mkdir()
    (proj / "study_spec.json").write_text(
        json.dumps(
            {
                "study_type": "systematic",
                "pre_specified_confounders": ["age", "smoking"],
                "co_interventions": ["analgesics"],
            }
        ),
        encoding="utf-8",
    )
    pdf = _write_dummy_pdf(proj / "study1.pdf", "STUDY1")
    tpl = proj / "tpl.json"
    tpl.write_text(
        json.dumps(
            {
                "template_name": "cli_tpl",
                "fields": [{"field": "n_total", "type": "number", "required_anchor": True}],
            }
        ),
        encoding="utf-8",
    )
    robins_in = proj / "robins_in.json"
    robins_in.write_text(json.dumps([{"study_id": "S1", "pdf_path": str(pdf)}]), encoding="utf-8")

    class _MockCliExtractLLM:
        async def aquery_structured(self, *args, **kwargs):
            resp_model = args[2]
            if resp_model.__name__ == "_LLMStudyExtractionBatch":
                return resp_model.model_validate(
                    {
                        "cells": [
                            {
                                "field": "n_total",
                                "value": 42,
                                "verbatim_quote": "enrolled 42 patients",
                                "page": 1,
                                "section": "Methods",
                            }
                        ]
                    }
                )
            return SignalingBatchResponse(
                answers=[SignalingAnswer(question_id="1.1", answer="N"), SignalingAnswer(question_id="1.6", answer="N")]
            )

    with (
        patch("meddraft_ai.extraction.template_extractor.LLMClient", return_value=_MockCliExtractLLM()),
        patch("meddraft_ai.appraisal.robins_i.LLMClient", return_value=_MockCliExtractLLM()),
        patch(
            "meddraft_ai.extraction.parse_cache.PDFReader.read_pages_dict",
            return_value={1: "Methods\nWe enrolled 42 patients cleanly."},
        ),
    ):
        rc1 = cli.main(
            ["extract-template", "--project-dir", str(proj), "--template", str(tpl), "--pdfs", str(pdf)]
        )
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["success"] is True

        rc2 = cli.main(
            ["appraise", "--project-dir", str(proj), "--tool", "robins-i", "--input-json", str(robins_in)]
        )
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["success"] is True
        saved_ri = json.loads((proj / "meta" / "robins_i_results.json").read_text(encoding="utf-8"))
        assert saved_ri["results"][0]["pre_specified_confounders"] == ["age", "smoking"]
