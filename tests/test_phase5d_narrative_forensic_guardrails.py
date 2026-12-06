"""Phase 5D Narrative-Review & Manuscript Forensic Hardening regression tests (offline, synthetic fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from meddraft_ai.cli import main as cli_main
from meddraft_ai.core import (
    diff_entities_and_pvalues,
    safe_renumber_citations,
    sub_once,
)
from meddraft_ai.validation import (
    PREPRINT_DOI_PREFIXES,
    REPORTING_STANDARDS_REGISTRY,
    AuditReplyItem,
    ClaimLedger,
    ClaimRecord,
    DerivedNumberSpec,
    InstructionRegistry,
    InstructionRule,
    ReadDepthLog,
    RetiredClaim,
    StateEntry,
    SupersessionLedger,
    adjudicate_integrity_findings,
    audit_bibliographic_identity,
    audit_corpus_hygiene,
    audit_figure_labels_against_text,
    audit_manuscript_integrity,
    audit_markdown_table_tallies,
    audit_retired_phrases,
    audit_single_manuscript_cross_section_drift,
    check_citation_clusters,
    check_citation_placement,
    check_first_appearance_order,
    check_pre_deletion_guard,
    check_unresolved_placeholders,
    check_urls_validated,
    generate_ledger_declarations,
    lint_claims,
    lint_negative_claim_sentence,
    run_domain_control_check,
    split_manuscript_into_sections,
    split_prompt_batches,
    triage_audit_replies,
    validate_batch_partition_ledger,
    validate_claim_provenance,
    validate_prompt_batch_header,
    verify_derived_numbers,
    verify_doi_from_entry_only,
    verify_unaccessible_refs_against_pubmed,
)


# ---------------------------------------------------------------------------
# Guardrail 1: Entity-Safe Text Editing & Renumbering
# ---------------------------------------------------------------------------


def test_guardrail1_entity_drift_and_safe_renumbering() -> None:
    baseline = (
        "Carrier status for CYP2C9 [12], MMP9 expression, and ABCB1 polymorphisms "
        "altered warfarin clearance (p = 0.014) [4]. Follow-up cohorts confirmed TP53 "
        "and IL6R shifts (p < 1e-4) [12]."
    )

    # Atomic simultaneous swap must swap [12] <-> [4] without colliding on CYP2C9, MMP9, or TP53
    renumbered = safe_renumber_citations(baseline, {12: 4, 4: 12}, citation_style="bracket")
    assert "CYP2C9 [4]" in renumbered
    assert "clearance (p = 0.014) [12]" in renumbered
    assert "MMP9 expression" in renumbered
    assert "TP53" in renumbered

    # Superscript mode preserves gene symbols and P-values too
    sup_src = "Warfarin exposure correlated with CYP2C9<sup>12</sup> and MMP9 (p = 0.014)<sup>4</sup>."
    sup_swapped = safe_renumber_citations(sup_src, {12: 4, 4: 12}, citation_style="superscript")
    assert "CYP2C9<sup>4</sup>" in sup_swapped
    assert "<sup>12</sup>" in sup_swapped

    # Corrupting a gene digit or P-value triggers FAIL in diff_entities_and_pvalues
    corrupted = baseline.replace("MMP9", "MMP4").replace("p = 0.014", "p = 0.044")
    drift = diff_entities_and_pvalues(baseline, corrupted)
    assert drift.verdict == "FAIL"
    assert drift.passed is False
    assert "MMP9" in drift.lost_entities
    assert "MMP4" in drift.spurious_entities
    assert "p=0.014" in drift.lost_pvalues
    assert "p=0.044" in drift.spurious_pvalues

    # NBSP-tolerant single-match anchor replacement
    nbsp_doc = "Section header:\u00a0CYP2C9 genotype\u202fdistribution."
    assert (
        sub_once(nbsp_doc, "header: CYP2C9 genotype distribution", "header: CYP2C9*3 distribution", nbsp_tolerant=True)
        == "Section header: CYP2C9*3 distribution."
    )
    with pytest.raises(ValueError):
        sub_once("item x and item x", "item x", "item y")


# ---------------------------------------------------------------------------
# Guardrail 2: Claim-Evidence Ledger, Provenance & Supersession
# ---------------------------------------------------------------------------


def test_guardrail2_claim_provenance_supersession_and_declarations(tmp_path: Path) -> None:
    src_file = tmp_path / "source_paper.txt"
    full_source_text = (
        "Methods: Genotyping of CYP2C9 was performed via TaqMan assay. "
        "Results: Carriers exhibited a 2.4-fold reduction in S-warfarin oral clearance (p = 0.002)."
    )
    src_file.write_text(full_source_text, encoding="utf-8")
    digest = ClaimLedger.compute_file_sha256(src_file)

    # 1. Valid active ledger + supersession chain
    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="CL_OLD",
            key="clearance_ratio",
            value=2.1,
            source_path=str(src_file),
            source_sha256=digest,
            source_level="tool_only",
            status="COMPUTED",
            execution_id="run-1",
        )
    )
    ledger.register(
        ClaimRecord(
            claim_id="CL_NEW",
            key="clearance_ratio",
            value=2.4,
            source_path=str(src_file),
            source_sha256=digest,
            source_level="full_text",
            ref_id="Ref1",
            locator={"section": "Results", "paragraph": 1},
            quote="Carriers exhibited a 2.4-fold reduction in S-warfarin oral clearance",
            retrieval_method="docling_fulltext",
            verified_by="reviewer_1",
            direction="decreased",
            glossary={"responder": "INR 2.0-3.0 within 14 days"},
            primary_endpoint=True,
            supersedes="CL_OLD",
            status="READ_FROM_SOURCE",
            execution_id="run-2",
        )
    )
    assert [r.claim_id for r in ledger.active_records()] == ["CL_NEW"]
    assert ledger.get("CL_OLD").superseded_by == "CL_NEW"

    prov_ok = validate_claim_provenance(ledger, retrieved_texts={"Ref1": full_source_text})
    assert prov_ok["verdict"] == "PASS"
    assert prov_ok["counts_by_source_level"]["full_text"] == 1

    # 2. Mixed provenance produces truthful non-exaggerated declaration
    ledger_mixed = ClaimLedger()
    ledger_mixed.register(
        ClaimRecord(
            claim_id="M1",
            key="endpoint_a",
            value=1.8,
            source_level="full_text",
            ref_id="R1",
            locator={"section": "Results"},
            quote="exact full-text finding",
            glossary={"PM": "poor metabolizer (two null alleles)"},
            status="READ_FROM_SOURCE",
        )
    )
    ledger_mixed.register(
        ClaimRecord(
            claim_id="M2",
            key="endpoint_b",
            value=0.9,
            source_level="abstract",
            ref_id="R1",
            locator={"section": "Abstract"},
            quote="abstract summary text",
            glossary={"PM": "partial metabolizer"},  # Conflicting definition within R1
            status="READ_FROM_SOURCE",
        )
    )
    ledger_mixed.register(
        ClaimRecord(
            claim_id="M3",
            key="endpoint_c",
            value=4.5,
            source_level="tool_only",
            ref_id="R2",
            quote="unverified snippet",  # Also missing locator.section!
            status="INFERRED",
        )
    )
    decl = generate_ledger_declarations(ledger_mixed)
    assert decl["all_full_text"] is False
    assert "1 were verified against full-text" in decl["statement"]
    assert "1 at abstract level" in decl["statement"]
    assert "1 from secondary tool summaries" in decl["statement"]

    prov_fail = validate_claim_provenance(
        ledger_mixed,
        retrieved_texts={"R1": "exact full-text finding only"},
        block_non_primary=True,
    )
    assert prov_fail["verdict"] == "FAIL"
    codes = {f["code"] for f in prov_fail["findings"]}
    assert {
        "PROVENANCE_BLOCKED",
        "MISSING_LOCATOR_SECTION",
        "QUOTE_NOT_IN_RETRIEVED_TEXT",
        "GLOSSARY_TERM_CONFLICT",
    }.issubset(codes)


# ---------------------------------------------------------------------------
# Guardrail 3: Single-Manuscript Cross-Section Drift, Retired Phrases & Tables
# ---------------------------------------------------------------------------


def test_guardrail3_retired_phrases_figure_labels_table_tallies_and_drift() -> None:
    manuscript = (
        "# Abstract\n"
        "We evaluated 14 studies of statin myopathy. No myopathy signal reached statistical significance.\n\n"
        "# Results\n"
        "In primary synthesis of 14 studies, SLCO1B1 variants elevated risk (OR = 2.6, 95% CI 1.7-3.9).\n\n"
        "Table 1. Summary of flagged pharmacogenomic studies.\n"
        "Total: 14 flagged studies identified across databases.\n\n"
        "| Subgroup | Count | Direction |\n"
        "| --- | --- | --- |\n"
        "| European | 6 | Increased |\n"
        "| East Asian | 5 | Increased |\n\n"
        "**Note:** Legacy cohort-level composite AUC remained unvalidated.\n\n"
        "# Limitations\n"
        "All cited sources were appraised in primary published form, though several records were abstract-level appraisals.\n"
    )

    sections = split_manuscript_into_sections(manuscript)
    assert "Abstract" in sections
    assert "Table 1" in sections

    # 1. Retired phrase caught across body & table note
    retired = [
        RetiredClaim(claim_id="RET1", pattern="No myopathy signal reached statistical significance", reason="Refuted by pooled CI"),
        RetiredClaim(claim_id="RET2", pattern="cohort-level composite AUC", reason="Removed in v4"),
    ]
    ret_rep = audit_retired_phrases(manuscript, retired)
    assert ret_rep.verdict == "FAIL"
    assert len(ret_rep.findings) == 2

    # 2. Missing figure label caught
    fig_findings = audit_figure_labels_against_text(["SLCO1B1", "ABCG2"], manuscript)
    assert [f.key for f in fig_findings] == ["ABCG2"]

    # 3. Markdown table tally contradiction caught (14 headline vs 6+5=11 rows)
    tally_findings = audit_markdown_table_tallies(manuscript)
    assert len(tally_findings) == 1
    assert tally_findings[0].code == "TABLE_TALLY_MISMATCH"

    # 4. Single-manuscript cross-section drift catches primary-vs-abstract contradiction + retired + labels + tally
    drift = audit_single_manuscript_cross_section_drift(
        manuscript,
        retired_claims=retired,
        figure_labels=["SLCO1B1", "ABCG2"],
    )
    assert drift.verdict == "FAIL"
    codes = {f.code for f in drift.findings}
    assert {
        "RETIRED_CLAIM_SURVIVED",
        "UNMENTIONED_FIGURE_LABEL",
        "TABLE_TALLY_MISMATCH",
        "DECLARATION_CONTRADICTION",
    }.issubset(codes)


# ---------------------------------------------------------------------------
# Guardrail 4: Derived-Number Recomputation & Partition Conservation
# ---------------------------------------------------------------------------


def test_guardrail4_derived_math_and_batch_partition_ledger() -> None:
    specs_fail = [
        DerivedNumberSpec(
            key="auc_ratio",
            formula="auc_variant / auc_wt",
            inputs={"auc_variant": 1420.0, "auc_wt": 480.0},
            reported_value=3.85,  # true is 2.9583
            tolerance=0.05,
        ),
        DerivedNumberSpec(
            key="mediation_p",
            formula="max(p_a, p_b)",
            inputs={"p_a": 0.002, "p_b": 0.018},
            reported_value=0.018,
            test_label="",
            requires_test_label=True,
        ),
    ]
    der_res = verify_derived_numbers(specs_fail)
    assert der_res["verdict"] == "FAIL"
    codes = {f["code"] for f in der_res["findings"]}
    assert codes == {"DERIVED_NUMBER_MISMATCH", "MISSING_STAT_TEST_LABEL"}

    specs_pass = [
        DerivedNumberSpec(
            key="cl_ratio",
            formula="round(1420.0 / 480.0, 2)",
            inputs={},
            reported_value=2.96,
            tolerance=0.01,
            cross_source_range=(2.0, 45.0),
            test_label="joint_significance",
            requires_test_label=True,
        )
    ]
    der_ok = verify_derived_numbers(specs_pass)
    assert der_ok["verdict"] == "PASS"
    assert len(der_ok["warnings"]) == 1
    assert der_ok["warnings"][0]["code"] == "WIDE_CROSS_SOURCE_RANGE_NOTE"

    # Batch partition conservation check
    part_fail = validate_batch_partition_ledger(
        declared_total=4,
        buckets={"b1": ["R1", "R2"], "b2": ["R2", "R5"]},  # overlaps R2, omits R3/R4, unexpected R5, sum ok but overlap/coverage fail
        expected_ids=["R1", "R2", "R3", "R4"],
        tool_citation_cap=3,
        schema_items=[{"id": "R1"}, {"title": "missing_id"}],
    )
    assert part_fail["verdict"] == "FAIL"
    p_codes = {f["code"] for f in part_fail["findings"]}
    assert {
        "PARTITION_OVERLAP",
        "UNALLOCATED_IDS",
        "UNEXPECTED_IDS",
        "EXCEEDS_TOOL_CITATION_CAP",
        "UNRESOLVABLE_SCHEMA_ID",
    }.issubset(p_codes)

    with pytest.raises(ValueError):
        validate_batch_partition_ledger(
            declared_total=1,
            buckets={"b1": ["R1"]},
            schema_items=[{"title": "no_id"}],
            fail_on_schema_error=True,
        )

    part_ok = validate_batch_partition_ledger(
        declared_total=3,
        buckets={"b1": ["R1", "R2"], "b2": ["R3"]},
        expected_ids=["R1", "R2", "R3"],
        tool_citation_cap=30,
        schema_items=[{"id": "R1"}, {"id": "R2"}, {"id": "R3"}],
    )
    assert part_ok["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Guardrail 5: Bibliographic Identity Verification
# ---------------------------------------------------------------------------


def test_guardrail5_bibliographic_identity_and_entry_doi() -> None:
    assert "10.1101/" in PREPRINT_DOI_PREFIXES
    entry_txt = "1. Kim J, Lee H. CYP2C9 assay kinetics. Clin Pharmacol. 2022;41:10-18. doi:10.1000/cyp2022"
    assert verify_doi_from_entry_only("10.1000/cyp2022", entry_txt) is True
    assert verify_doi_from_entry_only("10.1000/cyp202", entry_txt) is False

    bad_entries = [
        {
            "id": "Ref1",
            "title": "Statin transporter pharmacogenomics",
            "verified_title": "Statin transporter pharmacogenomics",
            "authors": ["Patel A", "Chen B"],
            "verified_authors": ["Patel A", "Chen B"],
            "verified_n_authors": 2,
            "raw_text": "Patel A et al. 2021.",  # 2 authors <= 6 truncated with et al.!
            "doi": "10.1000/patel.2020.001",
            "verified_doi": "10.1000/patel.2020.001",
            "year": 2021,  # Conflicts with verified_year 2020 & DOI 2020
            "verified_year": 2020,
            "volume": "",
            "pages": "",
            "work_type": "journal-article",
        },
        {
            "id": "Ref2",
            "title": "Different trial title completely unrelated to lipidomics",
            "verified_title": "Statin transporter pharmacogenomics",
            "authors": ["Smith R", "Wu L"],
            "verified_authors": ["Jones T", "Wu L"],
            "verified_n_authors": 8,
            "n_authors": 2,
            "raw_text": "Smith R, Wu L. Preprint.",
            "doi": "10.1101/2023.01.02.522411",
            "verified_doi": "10.1000/patel.2020.001",  # Duplicate DOI + mismatch + preprint!
            "year": 2023,
            "verified_year": 2023,
            "is_retracted": True,
            "is_corrigendum": True,
        },
        # Same-first-author byline collision across distinct papers
        {
            "id": "Ref3",
            "title": "Metformin OCT1 renal clearance study",
            "authors": ["Keller M", "Alvarez D"],
            "doi": "10.1000/keller.a",
            "year": 2019,
        },
        {
            "id": "Ref4",
            "title": "Beta-blocker CYP2D6 atrial fibrillation response",
            "authors": ["Keller M", "Alvarez D"],  # Copied identical co-author byline onto distinct paper!
            "doi": "10.1000/keller.b",
            "year": 2022,
        },
    ]

    rep = audit_bibliographic_identity(bad_entries, et_al_threshold=6)
    assert rep["verdict"] == "FAIL"
    codes = {f["code"] for f in rep["findings"]}
    assert {
        "DUPLICATE_DOI",
        "PREPRINT_DOI_CITED",
        "RETRACTED_REFERENCE",
        "CORRIGENDUM_NOTICE",
        "DOI_MISMATCH",
        "TITLE_OR_AUTHOR_MISMATCH",
        "YEAR_DOI_MISMATCH",
        "ET_AL_RULE_VIOLATION",
        "MISSING_REQUIRED_BIB_FIELDS",
        "SAME_FIRST_AUTHOR_BYLINE_COLLISION",
    }.issubset(codes)

    clean_entries = [
        {
            "id": "RefClean",
            "title": "CYP2D6 phenoconversion in clinical oncology",
            "verified_title": "CYP2D6 phenoconversion in clinical oncology",
            "authors": ["Alvarez D", "Keller M"],
            "verified_authors": ["Alvarez D", "Keller M"],
            "verified_n_authors": 2,
            "raw_text": "Alvarez D, Keller M. Clin Cancer Res. 2023.",
            "doi": "10.1000/alvarez.2023.10",
            "verified_doi": "10.1000/alvarez.2023.10",
            "year": 2023,
            "verified_year": 2023,
            "volume": "29",
            "pages": "110-121",
            "work_type": "journal-article",
        }
    ]
    assert audit_bibliographic_identity(clean_entries)["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Guardrail 6: Citation Placement, Order, Clusters, Placeholders, Adjudication
# ---------------------------------------------------------------------------


def test_guardrail6_citation_mechanics_clusters_placeholders_and_adjudication() -> None:
    bad_ms = (
        "# Abstract\n"
        "Background summary without external reference tags.\n\n"
        "# Results\n"
        "CYP2C9 carriers had elevated hazard ratios of 1.42[3] alongside clearance shifts [1, 2, 4].\n"
        "Pending author token [TBD] and missing ID [ORCID].\n\n"
        "# References\n"
        "[1] Alpha A. 2021. doi:10.1000/shared\n"
        "[2] Beta B. 2022. doi:10.1000/unique2\n"
        "[3] Gamma C. 2023. doi:10.1000/shared\n"
        "[4] Delta D. 2024. doi:10.1000/unique4\n"
    )

    rep = audit_manuscript_integrity(
        bad_ms,
        check_order_of_appearance=True,
        check_clusters=True,
        max_refs_per_sentence=2,
        check_placeholders=True,
    )
    assert rep.verdict == "FAIL"
    codes = {f.code for f in rep.findings}
    assert {
        "DECIMAL_ADJACENT_CITATION",
        "DUPLICATE_REFERENCE_DOI",
        "CITATION_OUT_OF_FIRST_APPEARANCE_ORDER",
        "CITATION_CLUSTER_OVERLOAD",
        "UNRESOLVED_PLACEHOLDER",
    }.issubset(codes)

    assert check_citation_placement("Significant at p = 0.001.15 in cohort.").verdict == "FAIL"
    assert check_citation_placement("Significant at p = 0.014<sup>15</sup> in cohort.").verdict == "FAIL"
    assert check_first_appearance_order("Intro [1]. Next [2] and [3].\n# References\n[1] A\n[2] B\n[3] C\n").verdict == "PASS"
    assert check_citation_clusters("Claim one [1]. Claim two [2, 3].\n# References\n[1] A\n[2] B\n[3] C\n", max_refs_per_sentence=2).verdict == "PASS"
    assert check_unresolved_placeholders("Clean text.\n").verdict == "PASS"

    # Adjudication preserves raw_findings verbatim while computing residual disposition
    adj = adjudicate_integrity_findings(
        rep,
        [{"code": f.code, "line_number": f.line_number, "disposition": "resolved"} for f in rep.findings],
    )
    assert adj["raw_verdict"] == "FAIL"
    assert adj["raw_finding_count"] == len(rep.findings)
    assert adj["adjudicated_verdict"] == "PASS"
    assert adj["unresolved_count"] == 0


# ---------------------------------------------------------------------------
# Guardrail 7: Epistemic Linter Gates E-H (Negative Scope, Standards, Read-Depth, Abstract)
# ---------------------------------------------------------------------------


def test_guardrail7_epistemic_negative_scope_standards_read_depth_and_abstract(tmp_path: Path) -> None:
    assert REPORTING_STANDARDS_REGISTRY["PRISMA"]["type"] == "reporting_guideline"
    assert REPORTING_STANDARDS_REGISTRY["SANRA"]["type"] == "appraisal_scale"
    assert lint_negative_claim_sentence("No randomized trial has ever examined OCT1 inhibition.") is not None
    assert (
        lint_negative_claim_sentence(
            "No randomized trial of OCT1 inhibition was identified in the records identified by this search."
        )
        is None
    )

    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="ABS1",
            key="cyp3a4_inhibition",
            value=0.0,
            source_level="abstract",
            ref_id="7",
            aliases=["CYP3A4 inhibition"],
            status="READ_FROM_SOURCE",
        )
    )

    draft = (
        "# Methods\n"
        "The manuscript reporting was conducted according to SANRA.\n"
        "Every cited source was obtained and appraised in its primary published form.\n\n"
        "# Results\n"
        "No trial has ever tested metformin renal secretion in pediatric cohorts.\n"
        "Complete absence of CYP3A4 inhibition was reported [7].\n"
    )
    rep = lint_claims(draft, ledger=ledger)
    assert rep.verdict == "FAIL"
    codes = {v.rule_code for v in rep.violations}
    assert {
        "APPRAISAL_SCALE_AS_REPORTING_STANDARD",
        "UNBACKED_READ_IN_FULL",
        "UNSCOPED_NEGATIVE_CLAIM",
        "ABSTRACT_SOURCE_ABSOLUTE",
    }.issubset(codes)

    # Proper ReadDepthLog + PRISMA reporting + scoped negative + full-text claim passes Gate E-H
    doc_path = tmp_path / "source1.txt"
    doc_text = "All pharmacokinetic endpoints passed two-sided ANOVA (p = 0.012)."
    doc_path.write_text(doc_text, encoding="utf-8")
    rlog = ReadDepthLog()
    rlog.record_read(doc_path, content=doc_text)
    full_ledger = ClaimLedger()
    full_ledger.register(
        ClaimRecord(
            claim_id="FT1",
            key="clearance",
            value=2.4,
            source_level="full_text",
            status="READ_FROM_SOURCE",
            execution_id="exec-77",
        )
    )
    clean_draft = (
        "# Methods\n"
        "Statistical tests were two-sided with alpha = 0.05.\n"
        "Quality was appraised using SANRA, while reporting followed PRISMA.\n"
        "All cited sources were read in full across the retrieved corpus.\n\n"
        "# Results\n"
        "No pediatric trial was found in the records identified by this search.\n"
    )
    rep_clean = lint_claims(clean_draft, ledger=full_ledger, read_log=rlog)
    assert rep_clean.verdict == "PASS"


# ---------------------------------------------------------------------------
# Guardrail 8: Read-Depth Enforcement & Corpus Hygiene
# ---------------------------------------------------------------------------


def test_guardrail8_read_depth_log_and_corpus_hygiene(tmp_path: Path) -> None:
    log = ReadDepthLog()
    part1 = "First half of pharmacogenomic manuscript covering CYP2C9 variants and trial criteria. " * 4
    part2 = "Second half completing dosing guidance and adverse event follow-up safely."
    full_txt = part1 + part2

    log.record_read("paper_a.md", total_chars=len(full_txt), start=0, end=len(part1), chunk_text=part1)
    assert log.can_claim_read_in_full("paper_a.md") is False
    assert log.all_files_read_in_full() is False

    log.record_read(
        "paper_a.md",
        total_chars=len(full_txt),
        start=len(part1),
        end=len(full_txt),
        chunk_text=part2,
    )
    assert log.can_claim_read_in_full("paper_a.md") is True
    assert log.all_files_read_in_full() is True

    # Round-trip save/load
    log_path = tmp_path / "read_depth.json"
    log.save(log_path)
    loaded_log = ReadDepthLog.load(log_path)
    assert loaded_log.can_claim_read_in_full("paper_a.md") is True

    # Truncated EOF detection prevents read-in-full claim
    log.record_read("truncated.md", content="The Cox regression model demonstrated a hazard ratio in")
    assert log.get_record("truncated.md").truncation_detected is True
    assert log.can_claim_read_in_full("truncated.md") is False

    # Corpus hygiene checks
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    shared = "Warfarin and CYP2C9 pharmacogenomics review summary sentence.\n"
    (corpus_dir / "review.md").write_text(shared, encoding="utf-8")
    (corpus_dir / "Review.md").write_text(shared, encoding="utf-8")
    (corpus_dir / "cutoff.md").write_text("CYP2C9 carriers demonstrated lower maintenance doses because", encoding="utf-8")
    (corpus_dir / "recipe.txt").write_text("Boil pasta for eight minutes with olive oil and basil.", encoding="utf-8")

    hyg_fail = audit_corpus_hygiene(
        corpus_dir,
        expected_topic_keywords=["warfarin", "cyp2c9"],
    )
    assert hyg_fail.verdict == "FAIL"
    hyg_codes = {f.code for f in hyg_fail.findings}
    assert {
        "CASE_INSENSITIVE_NAME_COLLISION",
        "DUPLICATE_FILE_CONTENT",
        "TRUNCATED_OUTPUT_FILE",
        "OFF_TOPIC_FILE",
    }.issubset(hyg_codes)

    clean_dir = tmp_path / "clean_corpus"
    clean_dir.mkdir()
    (clean_dir / "warfarin_cyp2c9.md").write_text(shared, encoding="utf-8")
    assert audit_corpus_hygiene(clean_dir, expected_topic_keywords=["warfarin", "cyp2c9"]).verdict == "PASS"


# ---------------------------------------------------------------------------
# Guardrail 9: Adversarial Audit Triage, Batch Parity & PubMed Cross-Check
# ---------------------------------------------------------------------------


def test_guardrail9_audit_triage_batches_and_pubmed_crosscheck() -> None:
    retrieved = {
        "C1": "Carriers of CYP2C9*3 required a 35% lower daily maintenance dose (p = 0.004).",
        "C2": "Observed bleed incidence did not differ across genotypes.",
    }
    bad_replies = [
        AuditReplyItem(
            item_id="C1",
            status="CONFIRMED_ERROR",
            action="EDIT",
            proposed_edit="Change 35% to 50%",
            cited_quote="",  # Missing verbatim quote!
        ),
        AuditReplyItem(
            item_id="C2",
            status="CONFIRMED_ERROR",
            action="EDIT",
            proposed_edit="Change incidence statement",
            cited_quote="Bleed incidence tripled in CYP2C9*3 carriers",  # Fabricated quote not in retrieved!
        ),
        AuditReplyItem(
            item_id="C3",
            status="NOT_FOUND",
            is_negative_claim=True,
            expected_locators=["Abstract", "Methods", "Results", "Supplement"],
            checked_locators=["Abstract"],  # H49 partial locator search!
        ),
        AuditReplyItem(
            item_id="EXTRA_1",
            status="CONFIRMED_ERROR",
            action="FIX",
            cited_quote="Arbitrary quote",
        ),
    ]
    triage_fail = triage_audit_replies(
        bad_replies,
        expected_ids=["C1", "C2", "C3", "C4"],  # C4 dropped!
        retrieved_texts=retrieved,
        max_confirmed_rate=0.70,
        min_items_for_rate_check=3,
    )
    assert triage_fail.verdict == "FAIL"
    t_codes = {f.code for f in triage_fail.findings}
    assert {
        "MISSING_SOURCE_QUOTE_FOR_EDIT",
        "QUOTE_NOT_IN_RETRIEVED_TEXT",
        "MISSING_NEGATIVE_LOCATOR_COVERAGE",
        "DROPPED_EXPECTED_ID",
        "UNEXPECTED_REPLY_ID",
        "SUSPICIOUS_AUDIT_CONFIRMATION_RATE",
    }.issubset(t_codes)

    good_replies = [
        AuditReplyItem(
            item_id="C1",
            status="CONFIRMED_ERROR",
            action="EDIT",
            proposed_edit="Use 35% reduction",
            cited_quote="35% lower daily maintenance dose",
        ),
        AuditReplyItem(item_id="C2", status="SUPPORTED"),
        AuditReplyItem(
            item_id="C3",
            status="NOT_FOUND",
            is_negative_claim=True,
            expected_locators=["Abstract", "Methods", "Results"],
            checked_locators=["Abstract", "Methods", "Results"],
        ),
        AuditReplyItem(item_id="C4", status="SUPPORTED"),
    ]
    triage_ok = triage_audit_replies(
        good_replies,
        expected_ids=["C1", "C2", "C3", "C4"],
        retrieved_texts=retrieved,
        max_confirmed_rate=0.75,
    )
    assert triage_ok.verdict == "PASS"

    # Prompt batch partitioning & header validation (enforce <=30 citations & <=max_chars)
    items = [{"id": f"REF_{i:02d}", "text": "x" * 180} for i in range(1, 36)]
    batches = split_prompt_batches(items, max_chars=2500, max_citations=30)
    assert len(batches) >= 2
    assert sum(len(b.item_ids) for b in batches) == 35
    for b in batches:
        assert len(b.item_ids) <= 30
        assert len(b.prompt_text) <= 2500
        hv = validate_prompt_batch_header(b.prompt_text, expected_ids=b.item_ids, expected_count=len(b.item_ids))
        assert bool(hv) is True

    bad_hdr = validate_prompt_batch_header("[BATCH 1/2 | ITEMS=3 | IDS=REF_01,REF_02]", expected_ids=["REF_01", "REF_02", "REF_03"])
    assert bad_hdr.valid is False

    # PubMed offline cross-check blocks falsely labeling paywalled articles as nonexistent
    def _mock_pubmed_fetcher(query: str):
        if "10.1000/paywalled2023" in query:
            return ["38123456"]
        return []

    pm_fail = verify_unaccessible_refs_against_pubmed(
        [
            {"id": "R10", "doi": "10.1000/paywalled2023", "status": "NONEXISTENT"},
            {"id": "R11", "title": "Internal Institutional Whitepaper 2021", "status": "UNACCESSIBLE"},
        ],
        fetcher=_mock_pubmed_fetcher,
    )
    assert pm_fail.verdict == "FAIL"
    assert pm_fail.false_negative_ids == ["R10"]
    assert pm_fail.not_indexed_ids == ["R11"]


# ---------------------------------------------------------------------------
# Guardrail 10: Governance, Persistence, Safety Guards & CLI Integration
# ---------------------------------------------------------------------------


def test_guardrail10_governance_registry_supersession_and_safety_guards(tmp_path: Path) -> None:
    # InstructionRegistry enforces strictest cap against silent relaxation
    reg = InstructionRegistry()
    reg.register(InstructionRule(rule_id="CAP_ABS", scope="abstract", text="Strict journal cap", max_words=250, verified_by_user=True))
    reg.register(InstructionRule(rule_id="INF_STYLE", scope="body", text="Agent guessed tone rule", verified_by_user=False))
    assert [r.rule_id for r in reg.unverified_rules()] == ["INF_STYLE"]

    cap_relax = reg.evaluate_word_cap("abstract", 200, proposed_max_words=350)
    assert cap_relax.silent_relaxation_detected is True
    assert cap_relax.within_cap is False
    cap_ok = reg.evaluate_word_cap("abstract", 220)
    assert cap_ok.within_cap is True

    reg_file = tmp_path / "inst_reg.json"
    reg.save(reg_file)
    assert InstructionRegistry.load(reg_file).evaluate_word_cap("abstract", 260).within_cap is False

    # SupersessionLedger catches un-superseded conflicts
    sl = SupersessionLedger()
    sl.add(StateEntry(entry_id="S1", key="included_count", value=12))
    sl.add(StateEntry(entry_id="S2", key="included_count", value=14))
    assert len(sl.detect_unsuperseded_conflicts()) == 1

    sl.add(StateEntry(entry_id="S3", key="included_count", value=15, supersedes="S1"))
    # S2 still un-superseded alongside S3 -> still conflicts until S2 superseded
    assert len(sl.detect_unsuperseded_conflicts()) == 1
    sl.add(StateEntry(entry_id="S4", key="included_count", value=15, supersedes="S2"))
    # Supersede S3 cleanly as well
    sl.add(StateEntry(entry_id="S5", key="included_count", value=15, supersedes="S3"))
    # Now only S4 and S5 active; resolve S4 via S6 superseding both? Test crisp chain:
    sl2 = SupersessionLedger()
    sl2.add(StateEntry(entry_id="E1", key="study_n", value=10))
    sl2.add(StateEntry(entry_id="E2", key="study_n", value=12, supersedes="E1"))
    assert sl2.detect_unsuperseded_conflicts() == []

    # Pre-deletion guard
    backup_dir = tmp_path / "archive"
    backup_dir.mkdir()
    (backup_dir / "draft_v1.md").write_text("backup copy", encoding="utf-8")

    del_fail = check_pre_deletion_guard(
        ["important_table.csv", "approved_no_bak.csv"],
        user_approved_ids=["approved_no_bak.csv"],
        require_backup=True,
    )
    assert del_fail.verdict == "FAIL"
    assert [b["code"] for b in del_fail.blocked_items] == ["UNAPPROVED_DELETION", "MISSING_PRE_DELETION_BACKUP"]

    del_ok = check_pre_deletion_guard(
        ["draft_v1.md", "phantom_ref_99"],
        user_approved_ids=["draft_v1.md"],
        verified_nonexistent_ids=["phantom_ref_99"],
        archived_backup_dir=backup_dir,
    )
    assert del_ok.verdict == "PASS"
    assert del_ok.allowed is True

    # Domain control check
    dom_fail = run_domain_control_check(
        "The KAP questionnaire achieved Cronbach's alpha of 0.81 across respondents.",
        expected_domain="narrative_review",
        declared_study_design="cross_sectional",
        required_terms=["pharmacokinetic", "cytochrome"],
        forbidden_off_domain_terms=["KAP questionnaire", "Cronbach's alpha"],
    )
    assert dom_fail.verdict == "FAIL"
    assert {f["code"] for f in dom_fail.findings} == {
        "STUDY_DESIGN_MISMATCH",
        "MISSING_DOMAIN_ANCHORS",
        "OFF_DOMAIN_CONTROL_LEAK",
    }

    # URL provenance guard
    url_fail = check_urls_validated(
        "Consult https://pubmed.ncbi.nlm.nih.gov/38123456/ and https://example.com/fake and https://unverified-blog.org/note.",
        validated_urls=["https://pubmed.ncbi.nlm.nih.gov/38123456"],
    )
    assert url_fail.verdict == "FAIL"
    assert {f["code"] for f in url_fail.findings} == {"PLACEHOLDER_URL", "UNVALIDATED_URL"}

    url_ok = check_urls_validated(
        "Verified via https://pubmed.ncbi.nlm.nih.gov/38123456.",
        validated_urls=["https://pubmed.ncbi.nlm.nih.gov/38123456"],
    )
    assert url_ok.verdict == "PASS"


def test_phase5d_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_md = tmp_path / "base.md"
    good_md = tmp_path / "edited_good.md"
    bad_md = tmp_path / "edited_bad.md"
    base_md.write_text("# Results\nCYP2C9 variant clearance decreased (p = 0.012) [1].\n\n# References\n[1] Doe J. 2023.\n", encoding="utf-8")
    good_md.write_text("# Results\nCYP2C9 variant clearance decreased (p = 0.012) [2].\n\n# References\n[1] Roe A. 2022.\n[2] Doe J. 2023.\n", encoding="utf-8")
    bad_md.write_text("# Results\nCYP2C19 variant clearance decreased (p = 0.044) [1].\n\n# References\n[1] Doe J. 2023.\n", encoding="utf-8")

    # 1. check-entity-drift PASS & FAIL
    assert cli_main(["check-entity-drift", "--baseline", str(base_md), "--edited", str(good_md), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"
    assert cli_main(["check-entity-drift", "--baseline", str(base_md), "--edited", str(bad_md), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"

    # 2. check-ledger-math PASS & FAIL
    der_path = tmp_path / "derived.json"
    part_path = tmp_path / "partition.json"
    led_path = tmp_path / "ledger.json"
    ret_txt_path = tmp_path / "retrieved.json"

    der_path.write_text(json.dumps([{"key": "ratio", "formula": "10 / 4", "inputs": {}, "reported_value": 2.5}]), encoding="utf-8")
    part_path.write_text(json.dumps({"declared_total": 2, "buckets": {"b1": ["R1", "R2"]}, "expected_ids": ["R1", "R2"]}), encoding="utf-8")
    ledger = ClaimLedger()
    ledger.register(
        ClaimRecord(
            claim_id="C1",
            key="ratio",
            value=2.5,
            source_level="full_text",
            ref_id="R1",
            locator={"section": "Results"},
            quote="exact ratio 2.5",
            status="READ_FROM_SOURCE",
        )
    )
    ledger.save(led_path)
    ret_txt_path.write_text(json.dumps({"R1": "Results show exact ratio 2.5 in cohort."}), encoding="utf-8")

    assert (
        cli_main(
            [
                "check-ledger-math",
                "--derived",
                str(der_path),
                "--partition",
                str(part_path),
                "--ledger",
                str(led_path),
                "--retrieved-texts",
                str(ret_txt_path),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"

    # Corrupt derived spec -> FAIL
    der_path.write_text(json.dumps([{"key": "ratio", "formula": "10 / 4", "inputs": {}, "reported_value": 9.9}]), encoding="utf-8")
    assert cli_main(["check-ledger-math", "--derived", str(der_path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"

    # 3. triage-audit PASS & FAIL
    rep_path = tmp_path / "replies.json"
    rep_path.write_text(
        json.dumps([{"item_id": "A1", "status": "SUPPORTED"}, {"item_id": "A2", "status": "CONFIRMED_ERROR", "cited_quote": "exact ratio 2.5"}]),
        encoding="utf-8",
    )
    triage_ret = tmp_path / "triage_ret.json"
    triage_ret.write_text(json.dumps({"A2": "Results show exact ratio 2.5 in cohort."}), encoding="utf-8")
    assert (
        cli_main(
            [
                "triage-audit",
                "--replies",
                str(rep_path),
                "--expected-ids",
                "A1,A2",
                "--retrieved-texts",
                str(triage_ret),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"
    assert cli_main(["triage-audit", "--replies", str(rep_path), "--expected-ids", "A1,A2,A3", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"

    # 4. audit-integrity & check-drift Phase 5D flags
    retired_path = tmp_path / "retired.json"
    retired_path.write_text(json.dumps([{"claim_id": "RET1", "pattern": "obsolete pathway claim"}]), encoding="utf-8")
    ms_bad = tmp_path / "ms_bad.md"
    ms_bad.write_text(
        "# Abstract\nSummary of 10 studies.\n\n# Results\nSee refs [2, 1, 3] and obsolete pathway claim.\n\n# References\n[1] A\n[2] B\n[3] C\n",
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "audit-integrity",
                "--draft",
                str(ms_bad),
                "--check-order",
                "--check-clusters",
                "--check-placeholders",
                "--retired-claims",
                str(retired_path),
                "--json",
            ]
        )
        == 1
    )
    int_out = json.loads(capsys.readouterr().out)
    assert int_out["verdict"] == "FAIL"
    assert int_out["retired_claims"]["verdict"] == "FAIL"

    assert (
        cli_main(
            [
                "check-drift",
                "--single-manuscript",
                str(ms_bad),
                "--retired-claims",
                str(retired_path),
                "--json",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"
