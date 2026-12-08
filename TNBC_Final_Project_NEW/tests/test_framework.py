"""
TNBC Agentic AI v2 — Test Suite
Tests cover: TokenTracker, core utilities, MCP tools, report generation, HITL.
"""

import asyncio
import json
import os
import sys
import pytest
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ══════════════════════════════════════════════════════════════════════════════
# TokenTracker Tests (new in v2)
# ══════════════════════════════════════════════════════════════════════════════

class TestTokenTracker:

    def setup_method(self):
        """Reset singleton before each test."""
        from utils.core import TokenTracker
        TokenTracker.reset()

    def test_singleton_pattern(self):
        """get_instance() always returns the same object."""
        from utils.core import TokenTracker
        t1 = TokenTracker.get_instance()
        t2 = TokenTracker.get_instance()
        assert t1 is t2

    def test_record_single_call(self):
        """record() correctly stores a call and computes cost."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        call = tracker.record(
            agent_name="TestAgent", model="nvidia/nemotron-3-super-120b-a12b:free",
            input_tokens=1000, output_tokens=500, elapsed_sec=1.2, call_type="run",
        )
        assert call.input_tokens  == 1000
        assert call.output_tokens == 500
        assert call.total_tokens  == 1500
        assert abs(call.input_cost_usd  - 0.00080) < 1e-8
        assert abs(call.output_cost_usd - 0.00200) < 1e-8
        assert abs(call.total_cost_usd  - 0.00280) < 1e-8
        assert tracker.total_api_calls == 1

    def test_accumulation_across_multiple_calls(self):
        """Multiple calls accumulate correctly."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        tracker.record("AgentA","model",1000,200,1.0,"run")
        tracker.record("AgentA","model",800, 300,0.8,"reflection")
        tracker.record("AgentB","model",500, 100,0.5,"run")
        assert tracker.total_api_calls    == 3
        assert tracker.total_input_tokens == 2300
        assert tracker.total_output_tokens== 600
        assert tracker.total_tokens       == 2900

    def test_per_agent_summary(self):
        """per_agent_summary() aggregates per agent correctly."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        tracker.record("Alpha","m",1000,200,1.0,"run")
        tracker.record("Alpha","m",500, 100,0.5,"reflection")
        tracker.record("Beta", "m",300, 50, 0.3,"run")
        summaries = {s.agent_name: s for s in tracker.per_agent_summary()}
        assert "Alpha" in summaries
        assert summaries["Alpha"].total_calls   == 2
        assert summaries["Alpha"].total_input   == 1500
        assert summaries["Alpha"].total_output  == 300
        assert summaries["Beta"].total_calls    == 1

    def test_free_model_pricing_defaults(self):
        """Default pricing matches the configured free OpenRouter model."""
        from utils.core import TokenTracker, load_config
        tracker = TokenTracker.get_instance()
        assert tracker.model == "nvidia/nemotron-3-super-120b-a12b:free"
        assert abs(tracker.input_per_1k  - 0.0) < 1e-8
        assert abs(tracker.output_per_1k - 0.0) < 1e-8

    def test_token_call_to_dict(self):
        """TokenCall.to_dict() produces expected keys."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        call = tracker.record("A","m",100,50,0.5,"run")
        d = call.to_dict()
        assert "call_id"     in d
        assert "tokens"      in d
        assert "cost_usd"    in d
        assert "elapsed_sec" in d
        assert d["tokens"]["total"] == 150

    def test_to_dict_serialisable(self):
        """tracker.to_dict() is JSON-serialisable."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        tracker.record("X","m",200,80,0.4,"run")
        d = tracker.to_dict()
        json.dumps(d)  # must not raise

    def test_print_final_report_returns_string(self):
        """print_final_report() returns a non-empty string."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        tracker.record("Agent1","m",1000,400,1.0,"run")
        report = tracker.print_final_report()
        assert isinstance(report, str)
        assert "TOKEN USAGE" in report
        assert "nvidia/nemotron" in report

    def test_reset_clears_state(self):
        """TokenTracker.reset() produces a clean singleton."""
        from utils.core import TokenTracker
        tracker = TokenTracker.get_instance()
        tracker.record("A","m",100,50,0.5,"run")
        assert tracker.total_api_calls == 1
        TokenTracker.reset()
        tracker2 = TokenTracker.get_instance()
        assert tracker2.total_api_calls == 0

    def test_save_json(self, tmp_path):
        """save_json() writes valid JSON to file."""
        from utils.core import TokenTracker
        tracker = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        tracker.record("X","m",500,200,0.8,"run")
        out = tmp_path / "token_report.json"
        tracker.save_json(str(out))
        assert out.exists()
        with open(out) as f:
            data = json.load(f)
        assert data["total_api_calls"] == 1
        assert data["model"] == "nvidia/nemotron-3-super-120b-a12b:free"


# ══════════════════════════════════════════════════════════════════════════════
# Core Utility Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestCoreUtilities:

    def test_load_config(self):
        """Config YAML loads with required keys."""
        from utils.core import load_config, _config_cache
        import utils.core as cu
        cu._config_cache = None  # reset cache for clean test
        cfg = load_config("config/config.yaml")
        assert "system"    in cfg
        assert "llm"       in cfg
        assert "agents"    in cfg
        assert "databases" in cfg

    def test_model_is_nemotron(self):
        """Config and BaseAgent constant point to the Nemotron OpenRouter model."""
        from utils.core import load_config
        import utils.core as cu
        cu._config_cache = None
        cfg = load_config("config/config.yaml")
        assert cfg["llm"]["model"] == "nvidia/nemotron-3-super-120b-a12b:free"

        from agents.base_agent import NEMOTRON_MODEL
        assert NEMOTRON_MODEL == "nvidia/nemotron-3-super-120b-a12b:free"

    def test_load_patient(self):
        """Patient JSON parses into PatientProfile."""
        from utils.core import load_patient, PatientProfile
        patient = load_patient("data/sample_patient.json")
        assert isinstance(patient, PatientProfile)
        assert patient.patient_id == "TNBC-2025-001"
        assert patient.stage == "IIB"
        assert patient.age == 42

    def test_patient_genomics(self):
        """Patient genomics contain expected keys."""
        from utils.core import load_patient
        patient = load_patient("data/sample_patient.json")
        assert "BRCA1" in patient.genomics
        assert "pathogenic" in patient.genomics["BRCA1"].lower()

    def test_citation_apa_format(self):
        """Citation.apa_format() produces correct APA string."""
        from utils.core import Citation, EvidenceGrade
        c = Citation(
            title="Test Trial Results",
            authors=["Smith A", "Jones B", "Brown C", "White D"],
            journal="NEJM", year=2022, doi="10.1056/test",
            evidence_grade=EvidenceGrade.GRADE_1A,
        )
        apa = c.apa_format()
        assert "Smith A" in apa
        assert "et al." in apa
        assert "2022"   in apa
        assert "10.1056/test" in apa

    def test_evidence_grade_values(self):
        """All expected evidence grades exist."""
        from utils.core import EvidenceGrade
        for grade in ("1A","1B","2A","2B","3","4","5"):
            assert EvidenceGrade(grade) is not None

    def test_agent_message_token_usage(self):
        """AgentMessage can carry token_usage dict."""
        from utils.core import AgentMessage
        msg = AgentMessage(
            sender="TestAgent",
            content={"test": True},
            token_usage={"total_tokens": 1500, "total_cost_usd": 0.00280},
        )
        assert msg.token_usage["total_tokens"] == 1500

    def test_pricing_constants_in_config(self):
        """Pricing keys present in config.yaml."""
        from utils.core import load_config
        import utils.core as cu
        cu._config_cache = None
        cfg = load_config("config/config.yaml")
        pricing = cfg["llm"]["pricing"]
        assert "input_per_1k"  in pricing
        assert "output_per_1k" in pricing
        assert abs(pricing["input_per_1k"]  - 0.0) < 1e-8
        assert abs(pricing["output_per_1k"] - 0.0) < 1e-8


# ══════════════════════════════════════════════════════════════════════════════
# MCP Tool Tests
# ══════════════════════════════════════════════════════════════════════════════

def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class TestMCPTools:

    def test_biomarker_lookup_brca1(self):
        from mcp.mcp_server import biomarker_lookup
        result = _run(biomarker_lookup("BRCA1"))
        assert "thresholds"    in result
        assert "implications"  in result

    def test_biomarker_lookup_pdl1(self):
        from mcp.mcp_server import biomarker_lookup
        result = _run(biomarker_lookup("PD-L1 CPS"))
        assert "10" in str(result)

    def test_biomarker_lookup_hrd(self):
        from mcp.mcp_server import biomarker_lookup
        result = _run(biomarker_lookup("HRD"))
        assert "42" in str(result)

    def test_biomarker_lookup_unknown(self):
        from mcp.mcp_server import biomarker_lookup
        result = _run(biomarker_lookup("NONEXISTENT_MARKER"))
        assert "error" in result

    def test_drug_database_parp1(self):
        from mcp.mcp_server import drug_database_query
        result = _run(drug_database_query("PARP1"))
        assert result["drugs_found"] > 0
        names = [d["drug"] for d in result["drugs"]]
        assert any("Olaparib" in n for n in names)

    def test_drug_database_trop2(self):
        from mcp.mcp_server import drug_database_query
        result = _run(drug_database_query("TROP2"))
        names = [d["drug"] for d in result["drugs"]]
        assert any("Sacituzumab" in n for n in names)

    def test_drug_database_unknown_target(self):
        from mcp.mcp_server import drug_database_query
        result = _run(drug_database_query("UNKNOWN_GENE"))
        assert result["drugs_found"] == 0

    def test_patient_risk_low_stage(self):
        from mcp.mcp_server import patient_risk_assessment
        result = _run(patient_risk_assessment({
            "stage": "I", "genomics": {}, "pathology": {}, "receptor_status": {},
        }))
        assert result["risk_level"] == "Low"

    def test_patient_risk_high(self):
        from mcp.mcp_server import patient_risk_assessment
        result = _run(patient_risk_assessment({
            "stage": "IIB",
            "genomics": {"BRCA1": "Pathogenic variant", "tumor_mutational_burden": "low"},
            "pathology": {"lymphovascular_invasion": True, "stromal_TILs_percent": 5},
            "receptor_status": {"PD_L1_CPS": 5},
        }))
        assert result["risk_level"] in ("High", "Very High", "Intermediate")
        assert result["total_score"] > 10

    def test_flag_for_human_review(self):
        from mcp.mcp_server import flag_for_human_review
        result = _run(flag_for_human_review(
            decision="Dual PARP + capecitabine",
            rationale="Complex combination: tumour board consensus required",
            urgency="Standard",
        ))
        assert result["flagged"] is True
        assert "review_id" in result

    def test_genomic_interpretation_brca1(self):
        from mcp.mcp_server import genomic_interpretation
        result = _run(genomic_interpretation("BRCA1", "c.5266dupC"))
        interp = result["interpretation"]
        assert "Tier I" in str(interp)
        assert "Olaparib" in str(interp)

    def test_genomic_interpretation_tp53(self):
        from mcp.mcp_server import genomic_interpretation
        result = _run(genomic_interpretation("TP53", "R248W"))
        assert "classification" in result["interpretation"]

    def test_genomic_interpretation_unknown(self):
        from mcp.mcp_server import genomic_interpretation
        result = _run(genomic_interpretation("BRCA1", "c.9999X"))
        assert "classification" in result["interpretation"]

    def test_pubmed_fallback(self):
        from mcp.mcp_server import _fallback_pubmed
        result = _fallback_pubmed()
        assert result["total_found"] >= 3
        pmids = [r["pmid"] for r in result["results"]]
        assert "35139274" in pmids   # KEYNOTE-522


# ══════════════════════════════════════════════════════════════════════════════
# HITL Manager Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestHITLManager:

    def test_auto_approve_when_disabled(self):
        from human_in_loop.hitl_manager import HumanInLoopManager
        hitl = HumanInLoopManager()
        hitl.enabled = False
        dec = hitl._request("TestAgent", "Test item", "Approve?")
        assert dec.decision == "approved"
        assert dec.reviewer == "System"

    def test_decision_recorded(self):
        from human_in_loop.hitl_manager import HumanInLoopManager
        hitl = HumanInLoopManager()
        hitl.enabled = False
        hitl._request("A", "item1", "Approve?")
        hitl._request("B", "item2", "Approve?")
        summary = hitl.get_decisions_summary()
        assert summary["total_decisions"] == 2
        assert summary["approved"] == 2

    def test_all_approved_true(self):
        from human_in_loop.hitl_manager import HumanInLoopManager
        hitl = HumanInLoopManager()
        hitl.enabled = False
        hitl._request("A", "x", "?")
        assert hitl.all_approved() is True


# ══════════════════════════════════════════════════════════════════════════════
# Report Generator Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestReportGenerator:

    def _run_demo(self):
        """Invoke the demo mode which exercises the full report generator."""
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, "main.py", "--demo"],
            capture_output=True, text=True, timeout=30,
        )
        return result

    def test_demo_mode_runs_successfully(self):
        """Demo mode exits 0 and creates a report file."""
        from pathlib import Path
        import subprocess, sys
        r = subprocess.run([sys.executable,"main.py","--demo"],capture_output=True,text=True,timeout=30)
        assert r.returncode == 0, f"Demo failed:\n{r.stderr}"
        reports = list(Path("outputs").glob("TNBC-RPT-*.md"))
        assert len(reports) > 0

    def test_report_contains_token_section(self):
        """Report markdown contains the token usage section."""
        from pathlib import Path
        reports = sorted(Path("outputs").glob("TNBC-RPT-*.md"))
        assert reports, "Run demo first: python main.py --demo"
        content = reports[-1].read_text()
        assert "TOKEN USAGE" in content
        assert "nvidia/nemotron" in content
        assert "Cost (USD)" in content

    def test_report_contains_clinical_sections(self):
        """Report has all 12 core sections."""
        from pathlib import Path
        reports = sorted(Path("outputs").glob("TNBC-RPT-*.md"))
        assert reports
        content = reports[-1].read_text()
        for section in [
            "EXECUTIVE SUMMARY", "PATIENT PROFILE", "CLINICAL ANALYSIS",
            "GENOMIC ANALYSIS", "TREATMENT PLAN", "DRUG DISCOVERY",
            "CLINICAL TRIAL", "TOXICITY", "REFLECTION", "HITL",
            "TOKEN USAGE", "EVIDENCE APPENDIX",
        ]:
            assert section in content.upper(), f"Missing section: {section}"

    def test_report_contains_keynote522(self):
        """Report cites KEYNOTE-522 landmark trial."""
        from pathlib import Path
        reports = sorted(Path("outputs").glob("TNBC-RPT-*.md"))
        assert reports
        assert "KEYNOTE-522" in reports[-1].read_text()

    def test_token_json_created(self):
        """Token JSON report is created by demo mode."""
        from pathlib import Path
        tok_files = list(Path("outputs").glob("token_report_*.json"))
        assert tok_files, "Run demo first"
        with open(tok_files[-1]) as f:
            data = json.load(f)
        assert "total_api_calls"     in data
        assert "total_tokens"        in data
        assert "total_cost_usd"      in data
        assert "model"               in data
        assert data["model"]         == "nvidia/nemotron-3-super-120b-a12b:free"
        assert "per_agent"           in data
        assert isinstance(data["per_agent"], list)
        assert len(data["per_agent"]) > 0

    def test_token_json_has_correct_pricing(self):
        """Token report reflects the configured free model pricing."""
        from pathlib import Path
        tok_files = list(Path("outputs").glob("token_report_*.json"))
        assert tok_files
        with open(tok_files[-1]) as f:
            data = json.load(f)
        pricing = data["pricing"]
        assert abs(pricing["input_per_1k_usd"]  - 0.0) < 1e-7
        assert abs(pricing["output_per_1k_usd"] - 0.0) < 1e-7


# ══════════════════════════════════════════════════════════════════════════════
# Pricing Calculation Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestPricingCalculations:
    """Verify that cost calculations are arithmetically correct."""

    def test_custom_input_token_cost(self):
        """Custom input token pricing is applied arithmetically."""
        from utils.core import TokenTracker
        TokenTracker.reset()
        t = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        call = t.record("A","m",1000,0,1.0,"run")
        assert abs(call.input_cost_usd - 0.00080) < 1e-10

    def test_custom_output_token_cost(self):
        """Custom output token pricing is applied arithmetically."""
        from utils.core import TokenTracker
        TokenTracker.reset()
        t = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        call = t.record("A","m",0,1000,1.0,"run")
        assert abs(call.output_cost_usd - 0.00400) < 1e-10

    def test_configured_free_model_costs_zero(self):
        """The configured free model records zero estimated cost."""
        from utils.core import TokenTracker
        TokenTracker.reset()
        t = TokenTracker.get_instance()
        call = t.record("A", t.model, 1000, 1000, 1.0, "run")
        assert call.total_cost_usd == 0.0

    def test_total_cost_equals_input_plus_output(self):
        """total_cost = input_cost + output_cost."""
        from utils.core import TokenTracker
        TokenTracker.reset()
        t = TokenTracker(input_per_1k=0.00080, output_per_1k=0.00400)
        call = t.record("A","m",2000,800,1.0,"run")
        expected = (2000/1000)*0.00080 + (800/1000)*0.00400
        assert abs(call.total_cost_usd - expected) < 1e-10


# ══════════════════════════════════════════════════════════════════════════════
# Sanity check runner
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import traceback

    TESTS = [
        # TokenTracker
        ("TokenTracker: singleton",         lambda: TestTokenTracker().test_singleton_pattern()),
        ("TokenTracker: record call",       lambda: TestTokenTracker().test_record_single_call()),
        ("TokenTracker: accumulation",      lambda: TestTokenTracker().test_accumulation_across_multiple_calls()),
        ("TokenTracker: per-agent summary", lambda: TestTokenTracker().test_per_agent_summary()),
        ("TokenTracker: free pricing",      lambda: TestTokenTracker().test_free_model_pricing_defaults()),
        ("TokenTracker: to_dict",           lambda: TestTokenTracker().test_token_call_to_dict()),
        ("TokenTracker: JSON serialisable", lambda: TestTokenTracker().test_to_dict_serialisable()),
        ("TokenTracker: print report",      lambda: TestTokenTracker().test_print_final_report_returns_string()),
        ("TokenTracker: reset",             lambda: TestTokenTracker().test_reset_clears_state()),
        # Core
        ("Core: load config",               lambda: TestCoreUtilities().test_load_config()),
        ("Core: model is Nemotron",         lambda: TestCoreUtilities().test_model_is_nemotron()),
        ("Core: load patient",              lambda: TestCoreUtilities().test_load_patient()),
        ("Core: patient genomics",          lambda: TestCoreUtilities().test_patient_genomics()),
        ("Core: citation APA",              lambda: TestCoreUtilities().test_citation_apa_format()),
        ("Core: pricing in config",         lambda: TestCoreUtilities().test_pricing_constants_in_config()),
        # MCP
        ("MCP: biomarker BRCA1",            lambda: TestMCPTools().test_biomarker_lookup_brca1()),
        ("MCP: drug PARP1",                 lambda: TestMCPTools().test_drug_database_parp1()),
        ("MCP: drug TROP-2",                lambda: TestMCPTools().test_drug_database_trop2()),
        ("MCP: patient risk high",          lambda: TestMCPTools().test_patient_risk_high()),
        ("MCP: flag for human review",      lambda: TestMCPTools().test_flag_for_human_review()),
        ("MCP: genomic interp BRCA1",       lambda: TestMCPTools().test_genomic_interpretation_brca1()),
        ("MCP: pubmed fallback",            lambda: TestMCPTools().test_pubmed_fallback()),
        # HITL
        ("HITL: auto-approve disabled",     lambda: TestHITLManager().test_auto_approve_when_disabled()),
        ("HITL: decisions recorded",        lambda: TestHITLManager().test_decision_recorded()),
        # Pricing
        ("Pricing: custom input rate",      lambda: TestPricingCalculations().test_custom_input_token_cost()),
        ("Pricing: custom output rate",     lambda: TestPricingCalculations().test_custom_output_token_cost()),
        ("Pricing: free model zero cost",   lambda: TestPricingCalculations().test_configured_free_model_costs_zero()),
        ("Pricing: total = input + output", lambda: TestPricingCalculations().test_total_cost_equals_input_plus_output()),
    ]

    passed = failed = 0
    print("\n" + "="*70)
    print("  TNBC Agentic AI v2 — Test Suite")
    print("  Model: nvidia/nemotron-3-super-120b-a12b:free | Token tracking: ENABLED")
    print("="*70)

    for name, fn in TESTS:
        try:
            # Reset tracker between tests that use it
            from utils.core import TokenTracker
            TokenTracker.reset()
            fn()
            print(f"  ✓  {name}")
            passed += 1
        except Exception as e:
            print(f"  ✗  {name}")
            print(f"     {e}")
            failed += 1

    print("="*70)
    print(f"  Passed: {passed}/{passed+failed}")
    if failed:
        print(f"  Failed: {failed}")
    else:
        print("  All tests passed ✅")
    print("="*70 + "\n")


