"""
TNBC Agentic AI v2 — Clinical Data Agent
Analyses patient clinical data, performs TNBC molecular subtyping,
risk stratification, and biomarker eligibility assessment.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class ClinicalDataAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="ClinicalDataAgent",
            role_description="Expert clinical oncologist specialising in TNBC staging, risk stratification, and treatment eligibility.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="Identification of human TNBC subtypes and preclinical models for selection of targeted therapies",
                authors=["Lehmann BD", "Bauer JA", "Chen X"],
                journal="Journal of Clinical Investigation",
                year=2011, pmid="21633166", doi="10.1172/JCI45014",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="Defined 6 TNBC subtypes (BL1, BL2, M, MSL, IM, LAR) with distinct molecular drivers.",
            ),
            self._build_citation(
                title="Event-free Survival with Pembrolizumab in Early Triple-Negative Breast Cancer",
                authors=["Schmid P", "Cortes J", "Pusztai L"],
                journal="New England Journal of Medicine",
                year=2022, pmid="35139274", doi="10.1056/NEJMoa2118180",
                evidence_grade=EvidenceGrade.GRADE_1A,
                trial_name="KEYNOTE-522", n_patients=1174,
                key_finding="Pembrolizumab + chemo improved pCR by 13.6% and 3-yr EFS HR=0.63.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a senior oncologist and clinical data specialist with deep expertise in
Triple Negative Breast Cancer (TNBC). Analyse patient data with the rigour of a
multidisciplinary tumour board. Your analyses are evidence-based, precise, and
consider all clinical, genomic, and pathological factors relevant to TNBC treatment.

TNBC Molecular Subtypes (Lehmann 2016):
- BL1: High DDR/cell division genes; DNA-damaging chemo + PARP inhibitors
- BL2: EGFR, MET growth-factor signalling; targeted agents
- M: Mesenchymal/EMT; PI3K pathway; anti-angiogenic
- MSL: Stem-like; low proliferation; PDGFR
- IM: High TILs, immune gene expression; immunotherapy sensitive
- LAR: AR+, PIK3CA-mutated; bicalutamide/enzalutamide

Always output structured, machine-readable JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Processing clinical data for {patient.patient_id}")

        prompt = f"""
Analyse the following TNBC patient's clinical data comprehensively.

{self._patient_summary_for_prompt(patient)}

Full receptor/genomic details:
{json.dumps(patient.receptor_status, indent=2)}
{json.dumps(patient.genomics, indent=2)}
{json.dumps(patient.pathology, indent=2)}
{json.dumps(patient.labs, indent=2)}

Return a complete JSON object:
{{
  "clinical_summary": {{
    "diagnosis_confirmed": true,
    "tnbc_confirmation_basis": "...",
    "tnbc_molecular_subtype": "BL1|BL2|M|MSL|IM|LAR",
    "molecular_subtype_rationale": "...",
    "stage_description": "...",
    "tumor_characteristics": {{
      "size_cm": 0,
      "grade": "...",
      "lymphovascular_invasion": true,
      "tils_level": "Low<10% | Intermediate 10-60% | High>60%",
      "immune_phenotype": "Inflamed|Excluded|Desert"
    }}
  }},
  "risk_stratification": {{
    "overall_risk": "Low|Intermediate|High|Very High",
    "risk_factors": ["..."],
    "recurrence_risk_5yr": "...%",
    "key_prognostic_factors": {{
      "pdl1_status": "...",
      "brca_mutation": "...",
      "hrd_status": "...",
      "tmb": "...",
      "tils_prognostic_value": "..."
    }}
  }},
  "biomarker_profile": {{
    "actionable_biomarkers": [
      {{"biomarker": "...", "value": "...", "therapeutic_implication": "..."}}
    ],
    "recommended_additional_testing": ["..."]
  }},
  "eligibility_assessment": {{
    "neoadjuvant_eligible": true,
    "immunotherapy_eligible": true,
    "parp_inhibitor_eligible": true,
    "surgical_candidate": true,
    "radiation_candidate": true,
    "clinical_trial_criteria": {{"eligible": true, "inclusion_met": ["..."]}}
  }},
  "comorbidity_impact": {{
    "cardiac_considerations": "...",
    "renal_considerations": "...",
    "dose_modifications_needed": false,
    "agents_to_avoid": ["..."]
  }},
  "treatment_intent": "Curative",
  "clinical_urgency": "Routine|Urgent",
  "recommended_next_steps": ["..."],
  "confidence_score": 0.0,
  "flags_for_tumor_board": ["..."]
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        if self.config["agents"].get("enable_reflection", True):
            result = self.reflect(
                initial_output=result,
                patient=patient,
                critique_prompt="""
1. Correct molecular subtype per Lehmann 2016?
2. Accurate risk stratification using TILs, TMB, HRD, BRCA?
3. Completeness of biomarker actionability?
4. Correct eligibility per current NCCN/ESMO guidelines?
5. All significant comorbidities addressed?
""",
            )

        self.status = AgentStatus.COMPLETED
        # Print live token summary for this agent
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | subtype="
            f"{result.get('clinical_summary',{}).get('tnbc_molecular_subtype','N/A')} | "
            f"risk={result.get('risk_stratification',{}).get('overall_risk','N/A')}"
        )
        return self._make_message(
            content    = result,
            citations  = self.citations,
            confidence = result.get("confidence_score", 0.85),
        )

