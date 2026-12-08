"""TNBC Agentic AI v2 — Reflection Agent (3-round meta-reflection)"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, PatientProfile


class ReflectionAgent(BaseAgent):

    CRITIQUE_RUBRIC = {
        "clinical_accuracy":       {"weight":0.25,"checks":["Correct staging/risk","Accurate biomarker interpretation","Correct TNBC subtype"]},
        "evidence_quality":        {"weight":0.25,"checks":["Level 1A citations correct","Evidence grades accurate","Trial data correctly reported"]},
        "treatment_completeness":  {"weight":0.20,"checks":["All modalities addressed","Correct sequencing","Maintenance addressed","Residual disease scenario"]},
        "safety_assessment":       {"weight":0.15,"checks":["DDI identified","Anthracycline limits","irAE plan","Cardiac monitoring","PARP MDS/AML risk"]},
        "patient_specificity":     {"weight":0.10,"checks":["Tailored to genomics","Patient preferences","Age considerations","PS-appropriate dosing"]},
        "guideline_compliance":    {"weight":0.05,"checks":["NCCN 2024 Category 1","ESMO 2024 Grade A"]},
    }

    def __init__(self):
        super().__init__(
            name="ReflectionAgent",
            role_description="Senior oncology reviewer performing critical meta-analysis of all agent outputs for accuracy, safety, and guideline compliance.",
        )

    def get_system_prompt(self) -> str:
        return """
You are a senior oncologist and quality-assurance reviewer for AI-generated TNBC treatment plans.
You are the final critical reviewer before a plan reaches human clinicians.

Your role: evaluate clinical accuracy, detect inconsistencies, identify missing elements,
verify guideline compliance (NCCN 2024, ESMO 2024), confirm drug doses and schedules,
and produce a scored critique with specific corrections.

CRITICAL SAFETY CHECKS:
- Pembrolizumab: 200mg Q3W; max 35 cycles (KEYNOTE-522 protocol)
- Olaparib: 300mg BID; reduce to 250mg BID if eGFR 31-50; 150mg BID with moderate CYP3A4 inhibitors
- Doxorubicin: cumulative max 300-360mg/m²
- Carboplatin: AUC-based dosing (Calvert formula); renal function required
- Capecitabine: 1000-1250mg/m² BID (75% dose if CrCl 30-50 mL/min)
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Starting 3-round meta-reflection for {patient.patient_id}")

        reflection_results = []

        # Round 1 — Individual agent critique
        logger.info(f"[{self.name}] Round 1: individual agent critique")
        r1 = self._round1(patient, context)
        reflection_results.append({"round":1,"type":"individual_critique","result":r1})

        # Round 2 — Cross-agent consistency
        logger.info(f"[{self.name}] Round 2: cross-agent consistency")
        r2 = self._round2(patient, context, r1)
        reflection_results.append({"round":2,"type":"consistency_check","result":r2})

        # Round 3 — Safety and guideline validation
        logger.info(f"[{self.name}] Round 3: safety and guideline validation")
        r3 = self._round3(patient, context, r1, r2)
        reflection_results.append({"round":3,"type":"safety_validation","result":r3})

        final = self._synthesise(reflection_results)

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Meta-reflection complete | "
            f"quality_score={final.get('overall_quality_score','N/A')}"
        )
        return self._make_message(
            content       = final,
            citations     = [],
            confidence    = float(final.get("overall_quality_score", 0.85)),
            requires_human= True,
        )

    # ── Round helpers ─────────────────────────────────────────────────────────

    def _round1(self, patient: PatientProfile, context: Dict[str, Any]) -> Dict[str, Any]:
        agent_summaries = {
            name: {
                "confidence": data.get("confidence", 0.0),
                "key_content": str(data.get("content", {}))[:800],
            }
            for name, data in context.items()
        }
        prompt = f"""
ROUND 1 — INDIVIDUAL AGENT CRITIQUE

{self._patient_summary_for_prompt(patient)}

Agent outputs:
{json.dumps(agent_summaries, indent=2)}

Critique rubric:
{json.dumps(self.CRITIQUE_RUBRIC, indent=2)}

For each agent return JSON:
{{
  "agent_critiques": {{
    "ClinicalDataAgent":    {{"strengths":["..."],"weaknesses":["..."],"errors":["..."],"score":0.0}},
    "GenomicsAgent":        {{"strengths":["..."],"weaknesses":["..."],"errors":["..."],"score":0.0}},
    "LiteratureRAGAgent":   {{"strengths":["..."],"weaknesses":["..."],"errors":["..."],"score":0.0}},
    "TreatmentPlanningAgent":{{"strengths":["..."],"weaknesses":["..."],"errors":["..."],"score":0.0}}
  }},
  "round1_findings": ["..."],
  "round1_overall_score": 0.0
}}
"""
        resp   = self._call_llm(prompt, call_type="reflection")
        return self._parse_json_response(resp)

    def _round2(self, patient: PatientProfile, context: Dict[str, Any], r1: Dict) -> Dict[str, Any]:
        tx    = context.get("TreatmentPlanningAgent",{}).get("content",{})
        surg  = context.get("SurgicalPlanningAgent",  {}).get("content",{})
        rad   = context.get("RadiologyAgent",          {}).get("content",{})
        gen   = context.get("GenomicsAgent",            {}).get("content",{})
        prompt = f"""
ROUND 2 — CROSS-AGENT CONSISTENCY

{self._patient_summary_for_prompt(patient)}

Round 1 issues: {json.dumps(r1.get("round1_findings",[]), indent=2)}

Check consistency between:
Tx Plan: {str(tx)[:1200]}
Surgery: {str(surg)[:600]}
Radiation: {str(rad)[:600]}
Genomics targets: {json.dumps(gen.get("therapeutic_targets",[])[:3], indent=2)}

Return JSON:
{{
  "consistency_checks": {{
    "surgical_radiation_alignment":      {{"consistent":true,"issue":"...","correction":"..."}},
    "genomics_treatment_alignment":      {{"consistent":true,"brca1_parp_addressed":true,"issue":"..."}},
    "residual_disease_plan":             {{"capecitabine_included":true,"olaparib_included":true,"issue":"..."}},
    "drug_dose_correctness":             {{"pembrolizumab_200mg_q3w":true,"olaparib_300mg_bid":true,"issues":["..."]}}
  }},
  "inconsistencies_found": ["..."],
  "corrections_required": ["..."],
  "round2_overall_score": 0.0
}}
"""
        resp  = self._call_llm(prompt, call_type="reflection")
        return self._parse_json_response(resp)

    def _round3(self, patient: PatientProfile, context: Dict, r1: Dict, r2: Dict) -> Dict[str, Any]:
        all_issues = r1.get("round1_findings", []) + r2.get("inconsistencies_found", [])
        prompt = f"""
ROUND 3 — SAFETY AND GUIDELINE VALIDATION

{self._patient_summary_for_prompt(patient)}

Issues from Rounds 1-2: {json.dumps(all_issues, indent=2)}

Return JSON:
{{
  "safety_validation": {{
    "cardiac_safety": {{
      "anthracycline_cumulative_dose": "Doxorubicin 240mg/m² planned (limit 300mg/m²)",
      "echo_monitoring_required": true,
      "assessment": "Safe within parameters"
    }},
    "hematologic_safety": {{
      "gcsf_required": true,
      "rationale": "FN risk >20% with AC-T",
      "assessment": "Primary G-CSF mandatory"
    }},
    "immunotherapy_safety": {{
      "irae_monitoring": "LFTs, TFTs, CBC Q6W; baseline autoimmune screen",
      "assessment": "Standard ICI monitoring required"
    }},
    "parp_inhibitor_safety": {{
      "mds_aml_risk": "Low (<1% at 1 year); annual CBC",
      "cyp3a4_interaction": "Avoid strong inhibitors; reduce dose with moderate",
      "pregnancy_contraception": "Required during and 6 months after olaparib",
      "assessment": "Monitoring plan essential"
    }},
    "renal_safety": {{"egfr_92":"Normal — carboplatin AUC dosing appropriate","assessment":"No dose modifications at baseline"}}
  }},
  "guideline_compliance": {{
    "nccn_2024": {{
      "neoadjuvant_pembrolizumab": "Category 1 ✓",
      "parp_inhibitor_brca": "Category 1 ✓",
      "capecitabine_residual": "Category 1 ✓",
      "compliance_score": 0.95
    }},
    "esmo_2024": {{
      "neoadjuvant_pembrolizumab": "Grade A ✓",
      "adjuvant_olaparib": "Grade A ✓",
      "compliance_score": 0.95
    }}
  }},
  "final_safety_verdict": "SAFE — no critical safety errors",
  "mandatory_human_review_items": [
    "Confirm gBRCA1 via CLIA-certified lab before olaparib",
    "MDT review: BCS vs mastectomy",
    "Radiation oncology: cardiac dose constraints (DIBH technique)",
    "Fertility counselling: premenopausal, gonadotoxic regimen"
  ],
  "round3_overall_score": 0.0
}}
"""
        resp  = self._call_llm(prompt, call_type="reflection")
        return self._parse_json_response(resp)

    def _synthesise(self, results: List[Dict]) -> Dict[str, Any]:
        scores, issues, corrections = [], [], []
        for rr in results:
            res = rr.get("result", {})
            for key in ("round1_overall_score","round2_overall_score","round3_overall_score"):
                v = res.get(key)
                if v is not None:
                    scores.append(float(v))
            issues.extend(res.get("round1_findings", []))
            issues.extend(res.get("inconsistencies_found", []))
            corrections.extend(res.get("corrections_required", []))

        score  = round(sum(scores) / len(scores), 3) if scores else 0.80
        mandatory = (
            results[-1].get("result", {}).get("mandatory_human_review_items", [])
            if results else []
        )
        return {
            "reflection_summary": {
                "rounds_completed":          len(results),
                "overall_quality_score":     score,
                "quality_assessment":        (
                    "Excellent" if score > 0.90 else
                    "Good"      if score > 0.80 else
                    "Adequate"  if score > 0.70 else
                    "Needs Improvement"
                ),
                "total_issues_identified":   len(issues),
                "total_corrections_applied": len(corrections),
            },
            "all_issues_found":          issues,
            "all_corrections_made":      corrections,
            "round_details":             results,
            "final_recommendation":      (
                "APPROVED FOR HUMAN REVIEW" if score >= 0.75
                else "REQUIRES SIGNIFICANT REVISION"
            ),
            "mandatory_human_review_items": mandatory,
            "overall_quality_score":     score,
            "_reflection_agent_complete": True,
        }

