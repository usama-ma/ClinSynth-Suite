"""Unit tests for Phase 2 Stage 0 Mini-Covidence Screening Suite:
- importers (PubMed .nbib/.csv, Scopus .ris/.csv, ScienceDirect .ris, Scholar .ris/.csv, ClinicalTrials.gov .csv/JSON)
- integrations/import_bridge (Covidence, Rayyan, DistillerSR, Zotero .bib + PDFs)
- deduplicator (4 passes, erratum/protocol guard, Smart Master Picker, ClinicalTrials.gov register protection & NCT cross-linking)
- active_screener (asreview TF-IDF prioritization, CADIMA pilot Cohen's Kappa, blind R2 CSV, conflicts CSV, EXTRACTION_MODEL batch screener)
- audit_sync & prisma_exporter (8 CSV audit pack, PRISMA 2020/ScR/PRIOR balance equations, sync-overrides firewall)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from meddraft_ai.cli import main as cli_main
from meddraft_ai.integrations.import_bridge import (
    import_covidence,
    import_distillersr,
    import_rayyan,
    import_zotero,
)
from meddraft_ai.screening.active_screener import (
    AIBatchScreener,
    AIScreeningResponse,
    ActiveLearningPrioritizer,
    compute_cohens_kappa,
    evaluate_pilot_kappa,
    export_conflicts_csv,
    export_reviewer2_blind_csv,
    import_reviewer2_blind_csv,
    select_pilot_sample,
)
from meddraft_ai.screening.audit_sync import sync_csv_file
from meddraft_ai.screening.db import (
    ScreeningDB,
    select_primary_exclusion_reason,
)
from meddraft_ai.screening.deduplicator import (
    StudyDeduplicator,
    normalize_title_pass0,
    run_deduplication_on_db,
)
from meddraft_ai.screening.importers import (
    import_file_into_db,
    parse_clinicaltrials_csv,
    parse_clinicaltrials_json,
    parse_google_scholar_csv,
    parse_google_scholar_ris,
    parse_pubmed_csv,
    parse_pubmed_nbib,
    parse_sciencedirect_ris,
    parse_scopus_csv,
    parse_scopus_ris,
)
from meddraft_ai.screening.prisma_exporter import (
    PrismaBalanceError,
    assert_prisma_balance,
    compute_prisma_stats,
    export_audit_pack,
)
from meddraft_ai.screening.ui_app import (
    apply_ui_conflict_resolution,
    apply_ui_ta_decision,
    get_screening_snapshot,
)


# ---------------------------------------------------------------------------
# 1. Importers & External Bridges
# ---------------------------------------------------------------------------

class TestImportersAndBridges:
    def test_pubmed_nbib_and_csv(self):
        nbib = (
            "PMID- 38123456\n"
            "PMC - PMC10999888\n"
            "DP  - 2024 Jan\n"
            "TI  - Efficacy of Drug Alpha in Refractory Asthma: A\n"
            "      Randomized Trial.\n"
            "AB  - We randomized 200 patients (NCT04368728) to Drug Alpha vs placebo.\n"
            "FAU - Müller, Hans\n"
            "JT  - New England Journal of Medicine\n"
            "VI  - 390\n"
            "IP  - 2\n"
            "PG  - 112-124\n"
            "LID - 10.1056/NEJMoa2400001 [doi]\n"
            "SI  - ClinicalTrials.gov/NCT04368728\n"
        )
        recs = parse_pubmed_nbib(nbib)
        assert len(recs) == 1
        r = recs[0]
        assert r["source_name"] == "PubMed"
        assert r["source_type"] == "database"
        assert r["pmid"] == "38123456"
        assert r["pmcid"] == "PMC10999888"
        assert r["doi"] == "10.1056/nejmoa2400001"
        assert r["nct_id"] == "NCT04368728"
        assert r["start_page"] == "112"
        assert r["first_author_norm"] == "muller"

        csv_txt = "PMID,Title,Authors,Journal/Book,Publication Year,DOI\n123456,Sample Study,Smith J,Lancet,2023,10.1016/S0140-6736(23)0001-1\n"
        crecs = parse_pubmed_csv(csv_txt)
        assert len(crecs) == 1
        assert crecs[0]["source_name"] == "PubMed"
        assert crecs[0]["source_type"] == "database"

    def test_scopus_sciencedirect_scholar_and_clinicaltrials(self):
        ris = (
            "TY  - JOUR\n"
            "TI  - SGLT2 Inhibitors in Heart Failure\n"
            "AU  - Doe, Jane\n"
            "PY  - 2023\n"
            "JO  - Circulation\n"
            "VL  - 148\n"
            "SP  - 45\n"
            "EP  - 59\n"
            "DO  - https://doi.org/10.1161/CIRC.2023.001\n"
            "AB  - Randomized trial showing reduced hospitalization.\n"
            "ER  -\n"
        )
        assert parse_scopus_ris(ris)[0]["source_name"] == "Scopus"
        assert parse_sciencedirect_ris(ris)[0]["source_name"] == "ScienceDirect"
        assert parse_google_scholar_ris(ris)[0]["source_name"] == "Google Scholar"

        scopus_csv = (
            "Authors,Title,Year,Source title,Volume,Issue,Page start,Page end,DOI,Abstract,PubMed ID\n"
            "Doe J.,SGLT2 Inhibitors in Heart Failure,2023,Circulation,148,1,45,59,10.1161/CIRC.2023.001,Trial abstract,998877\n"
        )
        assert parse_scopus_csv(scopus_csv)[0]["pmid"] == "998877"

        scholar_csv = "Authors,Title,Year,Source,ArticleURL,Abstract\nJ Doe,SGLT2 Inhibitors,2023,Circulation,https://example.org,Snippet\n"
        assert parse_google_scholar_csv(scholar_csv)[0]["source_name"] == "Google Scholar"

        ctg_csv = (
            "NCT Number,Study Title,Study Status,Conditions,Interventions,Phases,Start Date,Study URL\n"
            "NCT04368728,Drug Alpha Asthma Trial,COMPLETED,Asthma,Drug Alpha,PHASE3,2021-03-01,https://clinicaltrials.gov/study/NCT04368728\n"
        )
        ctg_recs = parse_clinicaltrials_csv(ctg_csv)
        assert ctg_recs[0]["source_name"] == "ClinicalTrials.gov"
        assert ctg_recs[0]["source_type"] == "register"
        assert ctg_recs[0]["nct_id"] == "NCT04368728"

        ctg_json = json.dumps(
            {
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {"nctId": "NCT05551111", "briefTitle": "Beta Trial"},
                            "statusModule": {"overallStatus": "RECRUITING", "startDateStruct": {"date": "2024-02-01"}},
                            "conditionsModule": {"conditions": ["T2D"]},
                            "armsInterventionsModule": {"interventions": [{"name": "Drug Beta"}]},
                            "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Pharma Org"}},
                            "designModule": {"phases": ["PHASE2"]},
                            "descriptionModule": {"briefSummary": "Phase 2 summary."},
                        }
                    }
                ]
            }
        )
        j_recs = parse_clinicaltrials_json(ctg_json)
        assert j_recs[0]["source_type"] == "register"
        assert j_recs[0]["nct_id"] == "NCT05551111"

    def test_external_tool_bridges_and_zotero_pdfs(self, tmp_path):
        cov_csv = tmp_path / "covidence.csv"
        cov_csv.write_text(
            "Title,Authors,Published Year,Journal,DOI,Status\n"
            "Covidence Paper,Lee K,2022,BMJ,10.1136/bmj.1,Included\n",
            encoding="utf-8",
        )
        assert import_covidence(cov_csv, preserve_decisions=True)[0]["r1_decision"] == "INCLUDE"

        ray_csv = tmp_path / "rayyan.csv"
        ray_csv.write_text(
            "key,title,authors,year,journal,notes\n"
            'r1,Rayyan Paper,Kim S,2021,JAMA,"RAYYAN-INCLUSION: Excluded | RAYYAN-EXCLUSION-REASONS: Wrong population"\n',
            encoding="utf-8",
        )
        ray_recs = import_rayyan(ray_csv, preserve_decisions=True)
        assert ray_recs[0]["r1_decision"] == "EXCLUDE"
        assert "Wrong population" in ray_recs[0]["r1_reason"]

        dist_csv = tmp_path / "distiller.csv"
        dist_csv.write_text(
            "RefID,Title,Authors,Year,Journal,Screening Decision\n"
            "101,Distiller Paper,Patel R,2020,Lancet,Include\n",
            encoding="utf-8",
        )
        assert import_distillersr(dist_csv, preserve_decisions=True)[0]["r1_decision"] == "INCLUDE"

        pdf_dir = tmp_path / "files" / "42"
        pdf_dir.mkdir(parents=True)
        pdf_file = pdf_dir / "study.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")
        bib = tmp_path / "zotero.bib"
        bib.write_text(
            "@article{smith2023,\n"
            "  title = {Zotero Linked Study},\n"
            "  author = {Smith, John},\n"
            "  year = {2023},\n"
            "  doi = {10.1000/zot.1},\n"
            "  file = {Full Text:files/42/study.pdf:application/pdf}\n"
            "}\n",
            encoding="utf-8",
        )
        z_recs = import_zotero(bib)
        assert len(z_recs) == 1
        assert z_recs[0]["pdf_path"] == str(pdf_file.resolve())


# ---------------------------------------------------------------------------
# 2. Four-Pass Deduplicator
# ---------------------------------------------------------------------------

class TestFourPassDeduplicator:
    def test_pass0_normalization(self):
        raw = "<b>[Efficacy of <i>α</i>-blocker therapy in Müller's syndrome].</b>"
        assert normalize_title_pass0(raw) == "efficacy of -blocker therapy in muller s syndrome" or (
            "muller" in normalize_title_pass0(raw) and "<b>" not in normalize_title_pass0(raw)
        )
        norm = normalize_title_pass0("<i>Efficacy</i> of Drug X [Translated title]")
        assert norm == "efficacy of drug x"

    def test_all_four_passes_smart_master_erratum_guard_and_nct_linking(self, tmp_path):
        db = ScreeningDB(tmp_path / "screening.db")

        records = [
            # Pass 1 cluster: Google Scholar (no abstract, no PMID) vs PubMed (abstract, PMID, DOI)
            {
                "source_name": "Google Scholar",
                "source_type": "database",
                "title": "Metformin in Gestational Diabetes Mellitus",
                "authors": ["Smith, J"],
                "year": "2023",
                "doi": "https://doi.org/10.1001/JAMA.2023.100",
            },
            {
                "source_name": "PubMed",
                "source_type": "database",
                "title": "<i>Metformin</i> in Gestational Diabetes Mellitus",
                "abstract": "Randomized trial evaluating metformin vs insulin in 300 women (NCT04001234).",
                "authors": ["Smith, John"],
                "year": "2023",
                "journal": "JAMA",
                "volume": "329",
                "pages": "100-110",
                "start_page": "100",
                "doi": "10.1001/jama.2023.100",
                "pmid": "37000100",
                "nct_id": "NCT04001234",
            },
            # Pass 1 guard: same DOI but completely unrelated title (< 60% sim) -> Gray Zone, NEVER auto-drop
            {
                "source_name": "Scopus",
                "source_type": "database",
                "title": "Completely Unrelated Cardiology Cohort Study on Statins",
                "authors": ["Brown, A"],
                "year": "2022",
                "doi": "10.9999/shared.err",
            },
            {
                "source_name": "PubMed",
                "source_type": "database",
                "title": "Dermatology Case Series of Psoriasis Biologics",
                "authors": ["Brown, A"],
                "year": "2022",
                "doi": "10.9999/shared.err",
            },
            # Pass 2 auto-drop: Exact normalized title + year within +-1 (no DOI)
            {
                "source_name": "Scopus",
                "source_type": "database",
                "title": "Vitamin D Supplementation for Respiratory Tract Infections",
                "abstract": "Meta-analysis of individual participant data.",
                "authors": ["Martineau, Adrian"],
                "year": "2020",
                "journal": "BMJ",
            },
            {
                "source_name": "Google Scholar",
                "source_type": "database",
                "title": "Vitamin D supplementation for respiratory tract infections.",
                "authors": ["Martineau, A"],
                "year": "2021",
            },
            # Pass 3 auto-drop: Fuzzy >= 95% + author match >= 80%
            {
                "source_name": "PubMed",
                "source_type": "database",
                "title": "Dapagliflozin in Patients with Heart Failure and Reduced Ejection Fraction",
                "abstract": "DAPA-HF randomized trial results.",
                "authors": ["McMurray, John"],
                "year": "2019",
                "journal": "NEJM",
                "start_page": "1995",
            },
            {
                "source_name": "ScienceDirect",
                "source_type": "database",
                "title": "Dapagliflozin in Patient with Heart Failure and Reduced Ejection Fraction",
                "authors": ["McMurray, J"],
                "year": "2019",
                "start_page": "1995",
            },
            # Pass 4 Gray Zone (80-94% similarity) -> NEVER auto-drop
            {
                "source_name": "PubMed",
                "source_type": "database",
                "title": "Effect of Aspirin on Cardiovascular Events in Healthy Elderly Adults",
                "authors": ["McNeil, J"],
                "year": "2018",
            },
            {
                "source_name": "Scopus",
                "source_type": "database",
                "title": "Effect of Aspirin on Disability-Free Survival and Cardiovascular Events in Healthy Elderly",
                "authors": ["McNeil, J"],
                "year": "2018",
            },
            # Pass 4 Erratum Guard -> NEVER auto-drop Erratum against main paper
            {
                "source_name": "PubMed",
                "source_type": "database",
                "title": "Erratum: Metformin in Gestational Diabetes Mellitus",
                "authors": ["Smith, John"],
                "year": "2023",
                "journal": "JAMA",
            },
            # ClinicalTrials.gov register record -> NEVER auto-dropped against database paper, cross-linked
            {
                "source_name": "ClinicalTrials.gov",
                "source_type": "register",
                "title": "Metformin vs Insulin in Gestational Diabetes Mellitus",
                "nct_id": "NCT04001234",
                "year": "2021",
            },
        ]

        db.insert_records(records)
        res = run_deduplication_on_db(db)

        # Expect 3 auto-drops (Scholar Metformin, Scholar Vitamin D, ScienceDirect Dapa)
        assert res.stats["duplicates_removed"] == 3
        dropped_titles = {d["title"] for d in res.dropped}
        assert "Metformin in Gestational Diabetes Mellitus" in dropped_titles
        assert "Vitamin D supplementation for respiratory tract infections." in dropped_titles
        assert "Dapagliflozin in Patient with Heart Failure and Reduced Ejection Fraction" in dropped_titles

        # PubMed Metformin picked as MASTER over Google Scholar
        all_recs = {r["title"]: r for r in db.get_all_records(active_only=False)}
        assert all_recs["<i>Metformin</i> in Gestational Diabetes Mellitus"]["dedup_status"] == "MASTER"
        assert all_recs["Metformin in Gestational Diabetes Mellitus"]["dedup_status"] == "DUPLICATE_DROPPED"

        # Erratum, 80-94% gray zone, and low-title-sim DOI match are ALL preserved and routed to gray pairs
        assert all_recs["Erratum: Metformin in Gestational Diabetes Mellitus"]["dedup_status"] != "DUPLICATE_DROPPED"
        assert all_recs["Completely Unrelated Cardiology Cohort Study on Statins"]["dedup_status"] != "DUPLICATE_DROPPED"
        assert all_recs["Effect of Aspirin on Disability-Free Survival and Cardiovascular Events in Healthy Elderly"]["dedup_status"] != "DUPLICATE_DROPPED"

        gray_reasons = {gp["flag_reason"] for gp in db.get_gray_pairs()}
        assert "SPECIAL_RECORD_MISMATCH" in gray_reasons
        assert "ID_MATCH_LOW_TITLE_SIM" in gray_reasons
        assert "GRAY_ZONE_TITLE_80_94" in gray_reasons

        # ClinicalTrials.gov register record protected and NCT-linked
        assert all_recs["Metformin vs Insulin in Gestational Diabetes Mellitus"]["dedup_status"] == "UNIQUE"
        links = db.get_nct_links()
        assert any(l["nct_id"] == "NCT04001234" and l["match_method"] == "NCT_ID_EXACT" for l in links)


# ---------------------------------------------------------------------------
# 3. Active Screener, CADIMA Kappa, Blind R2, AI Batch Screener
# ---------------------------------------------------------------------------

class TestActiveScreenerAndKappa:
    def test_cohens_kappa_deterministic_math(self):
        perfect = [("INCLUDE", "INCLUDE")] * 5 + [("EXCLUDE", "EXCLUDE")] * 5
        rep_p = compute_cohens_kappa(perfect, threshold=0.75)
        assert rep_p["kappa"] == 1.0
        assert rep_p["passed"] is True

        # 8/10 agree -> p_o = 0.8, symmetric 5/5 marginals -> p_e = 0.5 -> kappa = 0.6
        mixed = [("I", "I")] * 4 + [("E", "E")] * 4 + [("I", "E"), ("E", "I")]
        rep_m = compute_cohens_kappa(mixed, threshold=0.75)
        assert rep_m["kappa"] == 0.6
        assert rep_m["passed"] is False
        assert rep_m["interpretation"] == "Moderate"

        assert compute_cohens_kappa([])["n"] == 0

    def test_asreview_prioritizer_blind_r2_and_conflicts(self, tmp_path):
        db = ScreeningDB(tmp_path / "screening.db")
        ids = db.insert_records(
            [
                {"title": "Metformin RCT in PCOS", "abstract": "Randomized trial of metformin in PCOS women", "source_name": "PubMed"},
                {"title": "In vitro mouse liver assay", "abstract": "Mouse hepatocytes in vitro cell culture", "source_name": "PubMed"},
                {"title": "Metformin controlled trial in PCOS adults", "abstract": "Double blind randomized trial of metformin in PCOS", "source_name": "Scopus"},
                {"title": "Mouse model of liver fibrosis", "abstract": "In vitro mouse hepatocyte assay", "source_name": "Scopus"},
            ]
        )

        # Pilot sample
        pilot_ids = select_pilot_sample(db, n=2, seed=42)
        assert len(pilot_ids) == 2

        # R1 screens two seeds
        db.record_ta_decision(ids[0], "r1", "INCLUDE", "Matches PCOS RCT")
        db.record_ta_decision(ids[1], "r1", "EXCLUDE", "Animal/in vitro")

        # Export blind R2 CSV — verify NO r1/ai/asreview columns appear
        r2_csv = tmp_path / "reviewer_2_blind.csv"
        export_reviewer2_blind_csv(db, r2_csv)
        with open(r2_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        headers = set(rows[0].keys())
        assert not any(h.startswith(("r1_", "ai_", "asreview_")) for h in headers)

        # R2 agrees on id[0] (pilot or non-pilot) and conflicts on id[1]
        for row in rows:
            if int(row["record_id"]) == ids[0]:
                row["r2_decision"] = "INCLUDE"
            elif int(row["record_id"]) == ids[1]:
                row["r2_decision"] = "INCLUDE"
                row["r2_reason"] = "Need to check"
        with open(r2_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        imp_res = import_reviewer2_blind_csv(db, r2_csv)
        assert imp_res["conflicts_detected"] == 1

        # Conflicts CSV contains ONLY conflicting record
        conf_csv = tmp_path / "conflicts_to_resolve.csv"
        export_conflicts_csv(db, conf_csv)
        conf_rows = list(csv.DictReader(conf_csv.read_text(encoding="utf-8").splitlines()))
        assert len(conf_rows) == 1
        assert int(conf_rows[0]["record_id"]) == ids[1]

        # Prioritizer ranks unscreened records via ASReview CPU TF-IDF ($0)
        ranked = ActiveLearningPrioritizer().prioritize(db)
        assert len(ranked) == 2
        assert ranked[0]["record_id"] == ids[2]  # Metformin PCOS trial ranks above mouse assay

    def test_ai_batch_screener_uses_extraction_model_and_quote_guard(self, tmp_path):
        db = ScreeningDB(tmp_path / "screening.db")
        ids = db.insert_records(
            [
                {
                    "title": "Mouse Study of Compound Y",
                    "abstract": "Male C57BL/6 mice received Compound Y for 14 days.",
                    "source_name": "PubMed",
                },
                {
                    "title": "Human Observational Cohort",
                    "abstract": "We enrolled 150 adult outpatients.",
                    "source_name": "PubMed",
                },
            ]
        )

        mock_llm = MagicMock()
        mock_llm.query_structured.side_effect = [
            AIScreeningResponse(
                decision="EXCLUDE",
                exclusion_code="WRONG_POPULATION",
                ai_confidence=0.96,
                verbatim_abstract_quote="Male C57BL/6 mice received Compound Y for 14 days.",
            ),
            # Fabricated quote -> deterministic guard MUST downgrade EXCLUDE to MAYBE
            AIScreeningResponse(
                decision="EXCLUDE",
                exclusion_code="WRONG_DESIGN",
                ai_confidence=0.90,
                verbatim_abstract_quote="This quote does not appear in the abstract at all.",
            ),
        ]

        screener = AIBatchScreener("Adult human RCTs", llm_client=mock_llm)
        results = screener.screen_db(db, mode="ai_reviewer_2")
        assert len(results) == 2
        assert results[0]["decision"] == "EXCLUDE"
        assert results[1]["decision"] == "MAYBE"
        for call in mock_llm.query_structured.call_args_list:
            assert call.kwargs.get("stage") == "screening"


# ---------------------------------------------------------------------------
# 4. Ranked Exclusion, Audit Pack, Two-Way Sync Overrides & PRISMA Balance
# ---------------------------------------------------------------------------

class TestAuditSyncAndPrismaExporter:
    def test_ranked_primary_exclusion_reason(self):
        code, rank = select_primary_exclusion_reason(["WRONG_OUTCOME", "WRONG_POPULATION"])
        assert code == "WRONG_POPULATION"
        assert rank == 2

    def test_full_audit_export_sync_overrides_restore_and_prisma_balance(self, tmp_path):
        db = ScreeningDB(tmp_path / "screening.db")
        ids = db.insert_records(
            [
                {"title": "Study Alpha", "abstract": "Abs 1", "doi": "10.1000/a", "source_name": "PubMed"},
                {"title": "Study Alpha", "doi": "10.1000/a", "source_name": "Google Scholar"},  # dup dropped
                {"title": "Study Beta", "abstract": "Animal study", "source_name": "Scopus"},
                {"title": "Study Gamma", "abstract": "Included RCT", "source_name": "PubMed"},
                {"title": "Study Delta", "abstract": "Fulltext maybe", "source_name": "PubMed"},
                {"title": "Trial Registry Gamma", "nct_id": "NCT01234567", "source_name": "ClinicalTrials.gov", "source_type": "register"},
            ]
        )
        run_deduplication_on_db(db)

        # Pilot Kappa log
        select_pilot_sample(db, n=2)
        db.record_ta_decision(ids[0], "r1", "INCLUDE")
        db.record_ta_decision(ids[0], "r2", "INCLUDE")
        db.record_ta_decision(ids[2], "r1", "EXCLUDE", "Animal study")
        db.record_ta_decision(ids[2], "r2", "INCLUDE", "Needs FT check")  # conflict!
        db.record_ta_decision(ids[3], "r1", "INCLUDE")
        db.record_ta_decision(ids[3], "r2", "INCLUDE")
        db.record_ta_decision(ids[4], "r1", "INCLUDE")
        db.record_ta_decision(ids[4], "r2", "INCLUDE")
        db.record_ta_decision(ids[5], "r1", "EXCLUDE", "Protocol only")
        db.record_ta_decision(ids[5], "r2", "EXCLUDE", "Protocol only")
        evaluate_pilot_kappa(db, threshold=0.5)

        # Downstream must be BLOCKED while conflict on Study Beta & FT pending exist
        ready, issues = db.check_downstream_ready()
        assert ready is False
        assert any("conflict" in i.lower() for i in issues)

        # Export conflicts & audit pack
        audit_dir = tmp_path / "audit_exports"
        export_conflicts_csv(db, audit_dir / "conflicts_to_resolve.csv")
        files = export_audit_pack(db, audit_dir, framework="prisma2020", strict=False)
        expected_names = {
            "00_pilot_kappa_report.csv",
            "01_dedup_removed.csv",
            "01b_dedup_manual_check.csv",
            "02_ta_irrelevant_excluded.csv",
            "03_ta_included_and_maybe.csv",
            "04_fulltext_audit.csv",
            "05_master_screening_ledger.csv",
            "06_prisma2020_ready.csv",
        }
        assert set(files.keys()) == expected_names
        for path in files.values():
            assert path.is_file()

        # Simulate human edits across CSVs:
        # 1) Resolve conflict on Study Beta -> EXCLUDE + human_verified=1
        c_rows = list(csv.DictReader((audit_dir / "conflicts_to_resolve.csv").read_text().splitlines()))
        c_rows[0]["human_override"] = "EXCLUDE"
        c_rows[0]["resolution_reason"] = "Confirmed animal model"
        c_rows[0]["human_verified"] = "1"
        with open(audit_dir / "conflicts_to_resolve.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(c_rows[0].keys()))
            w.writeheader()
            w.writerows(c_rows)

        # 2) RESTORE the dropped duplicate in 01_dedup_removed.csv and mark verified
        d_rows = list(csv.DictReader((audit_dir / "01_dedup_removed.csv").read_text().splitlines()))
        assert len(d_rows) == 1
        d_rows[0]["human_override"] = "RESTORE"
        d_rows[0]["human_verified"] = "1"
        with open(audit_dir / "01_dedup_removed.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(d_rows[0].keys()))
            w.writeheader()
            w.writerows(d_rows)

        # 3) Fill 04_fulltext_audit.csv (Alpha INCLUDE, Gamma NOT_RETRIEVED, Delta EXCLUDE wrong outcome)
        ft_rows = list(csv.DictReader((audit_dir / "04_fulltext_audit.csv").read_text().splitlines()))
        for row in ft_rows:
            rid = int(row["record_id"])
            if rid == ids[0]:
                row["ft_retrieval_status"] = "RETRIEVED"
                row["human_decision"] = "INCLUDE"
                row["human_verified"] = "1"
            elif rid == ids[3]:
                row["ft_retrieval_status"] = "NOT_RETRIEVED"
                row["ft_not_retrieved_reason"] = "Paywall unavailable"
                row["human_verified"] = "1"
            elif rid == ids[4]:
                row["ft_retrieval_status"] = "RETRIEVED"
                row["human_decision"] = "EXCLUDE"
                row["ft_exclusion_code"] = "WRONG_OUTCOME"
                row["ft_exclusion_reason"] = "Only reported biomarker surrogate"
                row["ft_verbatim_quote"] = "Only serum CRP was measured."
                row["ft_page_number"] = "4"
                row["human_verified"] = "1"
        with open(audit_dir / "04_fulltext_audit.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ft_rows[0].keys()))
            w.writeheader()
            w.writerows(ft_rows)

        # Run CLI sync-overrides
        exit_code = cli_main(
            ["sync-overrides", "--db", str(tmp_path / "screening.db"), "--audit-dir", str(audit_dir)]
        )
        assert exit_code == 0

        # Restored record is now active (pending T/A), let's screen it via UI helper & verify strict PRISMA
        restored_rec = db.get_record(ids[1])
        assert restored_rec["dedup_status"] == "RESTORED"
        apply_ui_ta_decision(db, ids[1], "r1", "EXCLUDE", "Actually duplicate")

        ready_after, issues_after = db.check_downstream_ready(require_human_verified=True)
        assert ready_after is True, f"Unexpected issues: {issues_after}"

        stats = compute_prisma_stats(db, strict=True)
        assert stats["identified_databases"] == 5
        assert stats["identified_registers"] == 1
        assert stats["identified_total"] == 6
        assert stats["duplicates_removed"] == 0  # restored!
        assert stats["records_screened"] == 6
        assert stats["records_excluded_ta"] == 3  # Beta + Trial + restored
        assert stats["reports_sought"] == 3
        assert stats["reports_not_retrieved"] == 1
        assert stats["reports_assessed"] == 2
        assert stats["reports_excluded_ft"] == 1
        assert stats["studies_included"] == 1

        # Verify PRIOR & PRISMA-ScR exports also emit correct framework headers
        prior_files = export_audit_pack(db, tmp_path / "prior_out", framework="prior", strict=True)
        prior_text = prior_files["06_prisma2020_ready.csv"].read_text(encoding="utf-8")
        assert "PRIOR (Overviews of Reviews)" in prior_text

        scr_files = export_audit_pack(db, tmp_path / "scr_out", framework="prisma_scr", strict=True)
        scr_text = scr_files["06_prisma2020_ready.csv"].read_text(encoding="utf-8")
        assert "PRISMA-ScR" in scr_text

    def test_prisma_balance_error_on_corrupted_counts(self):
        bad = {
            "identified_databases": 5,
            "identified_registers": 1,
            "identified_other": 0,
            "identified_total": 6,
            "duplicates_removed": 1,
            "records_screened": 4,  # 6 - 1 != 4
            "ta_pending": 0,
            "records_excluded_ta": 2,
            "reports_sought": 2,
            "reports_not_retrieved": 0,
            "reports_assessed": 2,
            "ft_pending": 0,
            "reports_excluded_ft": 1,
            "studies_included": 1,
            "ft_exclusion_reasons": {"OTHER": 1},
        }
        with pytest.raises(PrismaBalanceError):
            assert_prisma_balance(bad)

    def test_ui_helpers_and_snapshot(self, tmp_path):
        db = ScreeningDB(tmp_path / "ui.db")
        ids = db.insert_records([{"title": "UI Test Paper", "source_name": "PubMed"}])
        db.record_ta_decision(ids[0], "r1", "INCLUDE")
        db.record_ta_decision(ids[0], "r2", "EXCLUDE")
        snap = get_screening_snapshot(db)
        assert snap["open_conflicts"] == 1
        apply_ui_conflict_resolution(db, ids[0], "INCLUDE", "Resolved in UI")
        assert get_screening_snapshot(db)["open_conflicts"] == 0

    def test_gray_zone_sync_ta_override_and_file_import(self, tmp_path):
        nbib_path = tmp_path / "pubmed_export.nbib"
        nbib_path.write_text(
            "PMID- 11111111\n"
            "DP  - 2023\n"
            "TI  - Effect of Aspirin on Cardiovascular Outcomes in Elderly Adults\n"
            "AU  - McNeil J\n"
            "AB  - Primary randomized prevention trial.\n\n"
            "PMID- 22222222\n"
            "DP  - 2023\n"
            "TI  - Effect of Aspirin on Cardiovascular Outcomes in Healthy Elderly\n"
            "AU  - McNeil J\n",
            encoding="utf-8",
        )
        db = ScreeningDB(tmp_path / "sync_test.db")
        inserted = import_file_into_db(db, nbib_path)
        assert len(inserted) == 2

        mem_res = StudyDeduplicator.run_four_pass(db.get_all_records())
        assert mem_res.stats["gray_zone_pairs"] == 1

        run_deduplication_on_db(db)
        audit_dir = tmp_path / "audit_exports"
        files = export_audit_pack(db, audit_dir)

        # Merge gray-zone pair via 01b_dedup_manual_check.csv
        gray_rows = list(csv.DictReader(files["01b_dedup_manual_check.csv"].read_text(encoding="utf-8").splitlines()))
        assert len(gray_rows) == 1
        gray_rows[0]["human_override"] = "MERGE_KEEP_A"
        gray_rows[0]["human_verified"] = "1"
        with open(files["01b_dedup_manual_check.csv"], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(gray_rows[0].keys()))
            w.writeheader()
            w.writerows(gray_rows)

        rep_01b = sync_csv_file(db, files["01b_dedup_manual_check.csv"])
        assert rep_01b.rows_updated == 1
        kept_id = int(gray_rows[0]["record_a_id"])
        dropped_id = int(gray_rows[0]["record_b_id"])
        assert db.get_record(kept_id)["dedup_status"] == "MASTER"
        assert db.get_record(dropped_id)["dedup_status"] == "DUPLICATE_DROPPED"

        # Exclude kept record at T/A, export 02_ta_irrelevant_excluded.csv, override to INCLUDE
        db.record_ta_decision(kept_id, "r1", "EXCLUDE", "Mistaken exclude")
        files2 = export_audit_pack(db, audit_dir)
        ta_excl = list(csv.DictReader(files2["02_ta_irrelevant_excluded.csv"].read_text(encoding="utf-8").splitlines()))
        assert len(ta_excl) == 1
        ta_excl[0]["human_override"] = "INCLUDE"
        ta_excl[0]["human_verified"] = "1"
        with open(files2["02_ta_irrelevant_excluded.csv"], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ta_excl[0].keys()))
            w.writeheader()
            w.writerows(ta_excl)

        sync_csv_file(db, files2["02_ta_irrelevant_excluded.csv"])
        updated_rec = db.get_record(kept_id)
        assert updated_rec["ft_sought"] == 1
        assert updated_rec["final_status"] == "FT_PENDING_RETRIEVAL"
