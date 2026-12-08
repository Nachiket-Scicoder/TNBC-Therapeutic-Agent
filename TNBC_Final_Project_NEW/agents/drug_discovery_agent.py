"""TNBC Agentic AI v2 — Drug Discovery Agent"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class DrugDiscoveryAgent(BaseAgent):

    TNBC_DRUG_TARGETS = {
        "approved": [
            {"drug":"Sacituzumab govitecan","target":"TROP-2","class":"ADC","fda":"2022","indication":"mTNBC ≥2 lines","trial":"ASCENT","pmid":"34237782"},
            {"drug":"Pembrolizumab","target":"PD-1","class":"ICI","fda":"2021","indication":"Early + PD-L1+ mTNBC","trial":"KEYNOTE-522"},
            {"drug":"Olaparib","target":"PARP1/2","class":"PARP inhibitor","fda":"2018","indication":"gBRCA mBC","trial":"OlympiAD"},
            {"drug":"Talazoparib","target":"PARP1/2","class":"PARP inhibitor","fda":"2018","indication":"gBRCA advanced BC","trial":"EMBRACA"},
        ],
        "investigational": [
            {"drug":"Datopotamab deruxtecan","target":"TROP-2","class":"ADC","status":"BLA submitted 2024","trial":"TROPION-Breast02"},
            {"drug":"Ladiratuzumab vedotin","target":"LIV-1","class":"ADC","status":"Phase III","trial":"SGNLVA-002"},
            {"drug":"Niraparib + pembrolizumab","target":"PARP+PD-1","class":"Combo","status":"Phase II","trial":"TOPACIO","results":"ORR 21% in unselected mTNBC"},
            {"drug":"Ipatasertib + paclitaxel","target":"AKT1/2/3","class":"AKT inhibitor","status":"Phase III","trial":"IPATunity130"},
        ],
        "emerging_targets": [
            {"target":"B7-H3","rationale":"Overexpressed >80% TNBC","agents":["Ifinatamab deruxtecan (DS-7300)"],"stage":"Phase I/II"},
            {"target":"NECTIN4","rationale":"70-80% TNBC","agents":["Enfortumab vedotin (basket trial)"],"stage":"Phase II"},
            {"target":"AR (androgen receptor)","rationale":"LAR subtype 10-15% of TNBC","agents":["Enzalutamide","Bicalutamide"],"stage":"Phase II (TBCRC011)"},
        ],
        "ddi_alerts": {
            "olaparib_cyp3a4":"Strong CYP3A4 inhibitors increase olaparib 3-4x — reduce dose to 150mg BID",
            "capecitabine_warfarin":"Significant INR elevation — switch to LMWH or monitor weekly",
            "pembrolizumab_steroids":"High-dose steroids blunt ICI efficacy — use sparingly",
        },
    }

    def __init__(self):
        super().__init__(
            name="DrugDiscoveryAgent",
            role_description="Translational oncologist and pharmacologist specialising in TNBC drug discovery, ADC development, and emerging targeted therapeutics.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="TROP-2 pathway: a new oncotarget for TNBC",
                authors=["Bardia A","Mayer IA","Vahdat LT"],
                journal="Clinical Cancer Research",year=2019,pmid="30826334",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="TROP-2 overexpressed in >85% TNBC; high-priority ADC target.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a translational oncologist and drug discovery scientist specialising in TNBC.
Identify FDA-approved agents matched to patient biomarkers, investigational agents in
active trials, drug-target interactions, ADC/CAR-T approaches, and drug-drug interactions.
Prioritise by: FDA approval > BLA submitted > Phase III > Phase I/II.
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Querying drug landscape for {patient.patient_id}")

        genomic_ctx = context.get("GenomicsAgent",{}).get("content",{})
        is_brca1    = "pathogenic" in patient.genomics.get("BRCA1","").lower()
        pdl1        = patient.receptor_status.get("PD_L1_CPS",0)

        prompt = f"""
Analyse the complete TNBC drug landscape for this patient.

{self._patient_summary_for_prompt(patient)}

Key biomarkers:
- BRCA1 pathogenic mutation: {is_brca1} → PARP inhibitor eligible
- PD-L1 CPS: {pdl1} → ICI eligible (CPS ≥10: {isinstance(pdl1,(int,float)) and pdl1>=10})
- HRD: {patient.genomics.get("homologous_recombination_deficiency","Unknown")}

Drug database:
{json.dumps(self.TNBC_DRUG_TARGETS, indent=2)}

Genomic targets: {json.dumps(genomic_ctx.get("therapeutic_targets",[]), indent=2)}

Return JSON:
{{
  "drug_matching_analysis": {{
    "tier_1_fda_approved_matched": [
      {{"drug":"...","target":"...","biomarker_match":"...","eligibility":"...","evidence_grade":"...","key_trial":"..."}}
    ],
    "tier_2_investigational_priority": [
      {{"drug":"...","target":"...","clinical_trial_id":"NCT...","eligibility_assessment":"..."}}
    ],
    "tier_3_emerging_targets": [
      {{"target":"...","rationale":"...","agents_available":["..."]}}
    ]
  }},
  "synthetic_lethality_analysis": {{
    "brca_parp_synthetic_lethality": {{
      "applicable": true,
      "mechanism": "...",
      "relevant_agents": ["Olaparib","Talazoparib"],
      "combination_potential": "..."
    }}
  }},
  "drug_drug_interaction_analysis": {{
    "planned_regimen": "Pembrolizumab + Paclitaxel/Carboplatin → AC → Olaparib maintenance",
    "critical_interactions": [
      {{"drugs":"...","severity":"Major|Moderate|Minor","management":"..."}}
    ],
    "safe_combinations": ["..."],
    "monitoring_required": ["..."]
  }},
  "novel_approach_recommendations": [
    {{"approach":"...","rationale":"...","evidence_grade":"...","recommendation_strength":"Strong|Moderate"}}
  ],
  "personalized_drug_priority_ranking": [
    {{"rank":1,"drug":"...","rationale":"..."}}
  ],
  "drug_discovery_confidence_score": 0.0,
  "key_pharmacological_insights": "..."
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(f"[{self.name}] Complete")
        return self._make_message(
            content    = result,
            citations  = self.citations,
            confidence = result.get("drug_discovery_confidence_score", 0.87),
        )

