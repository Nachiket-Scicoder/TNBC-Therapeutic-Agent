"""TNBC Agentic AI v2 — Surgical Planning Agent"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class SurgicalPlanningAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="SurgicalPlanningAgent",
            role_description="Breast surgical oncologist specialising in TNBC resection, oncoplastic surgery, and reconstruction planning.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="Sentinel lymph node biopsy after neoadjuvant chemotherapy in breast cancer (ACOSOG Z1071)",
                authors=["Boughey JC","Suman VJ","Mittendorf EA"],
                journal="JAMA",year=2013,pmid="24240927",doi="10.1001/jama.2013.278932",
                evidence_grade=EvidenceGrade.GRADE_2A,trial_name="ACOSOG Z1071",n_patients=756,
                key_finding="SLNB after NAC acceptable when ≥3 nodes removed and dual-mapping used.",
            ),
            self._build_citation(
                title="Risk-Reducing Mastectomy in BRCA1/2 Mutation Carriers",
                authors=["Domchek SM","Friebel TM","Singer CF"],
                journal="JAMA",year=2010,pmid="20663685",doi="10.1001/jama.2010.1237",
                evidence_grade=EvidenceGrade.GRADE_2A,n_patients=2482,
                key_finding="Bilateral mastectomy reduced breast cancer risk (HR=0.03) in BRCA1/2 carriers.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a senior breast surgical oncologist with expertise in TNBC surgical management.
Evaluate patients for optimal surgical approaches considering tumour characteristics,
NAC response, patient preferences, BRCA status, and reconstruction options.

BCS criteria: adequate margins achievable, suitable tumour/breast ratio, RT feasible.
Mastectomy: multifocal, unable to clear margins, prior RT, patient choice.
BRCA1 carriers: discuss prophylactic contralateral mastectomy.
SLNB after NAC: ≥3 nodes, dual dye (ACOSOG Z1071 protocol).
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Planning surgery for {patient.patient_id}")

        clinical = context.get("ClinicalDataAgent",{}).get("content",{})
        is_brca1 = "pathogenic" in patient.genomics.get("BRCA1","").lower()
        prefers_conservation = patient.preferences.get("breast_conservation_desired", True)

        prompt = f"""
Develop a comprehensive surgical plan for this TNBC patient.

{self._patient_summary_for_prompt(patient)}

Imaging: {json.dumps(patient.imaging, indent=2)}
Clinical eligibility: {json.dumps(clinical.get("eligibility_assessment",{}), indent=2)}

KEY SURGICAL FACTORS:
- Tumor size: {patient.tumor_size_cm} cm | Stage: {patient.stage}
- Lymph node status: {patient.tnm.get("N","N1")}
- BRCA1 germline mutation: {is_brca1}
- Patient prefers breast conservation: {prefers_conservation}

Return JSON:
{{
  "surgical_plan": {{
    "recommended_surgery": "...",
    "surgery_type": "BCS|Simple Mastectomy|Modified Radical Mastectomy|Nipple-Sparing Mastectomy",
    "timing": "Post-neoadjuvant (3-4 weeks after last cycle)",
    "laterality": "...",
    "rationale": "...",
    "breast_conservation_assessment": {{
      "eligible": true,
      "limiting_factors": ["..."],
      "neoadjuvant_response_required_for_bcs": "..."
    }},
    "mastectomy_assessment": {{
      "type": "...",
      "nipple_sparing_eligible": true,
      "skin_sparing": true
    }},
    "lymph_node_management": {{
      "approach": "SLNB (preferred) or ALND",
      "slnb_protocol": "Dual dye, >=3 nodes, ACOSOG Z1071",
      "alnd_indication": "..."
    }},
    "reconstruction": {{
      "immediate_reconstruction": true,
      "type": "...",
      "timing_with_radiation": "...",
      "options": ["..."]
    }},
    "brca_carrier_considerations": {{
      "contralateral_prophylactic_mastectomy": "...",
      "oophorectomy_discussion": "...",
      "genetic_counseling_required": true
    }},
    "surgical_margins": {{
      "target": "No ink on tumour (SSO/ASTRO guidelines)",
      "re_excision_plan": "..."
    }},
    "post_surgical_pathology": {{
      "required_assessments": [
        "Pathologic complete response (ypT0/is ypN0)",
        "Residual Cancer Burden (RCB) scoring",
        "TILs on residual tumour",
        "TROP-2 IHC",
        "Final receptor status confirmation"
      ]
    }},
    "surgical_confidence_score": 0.0,
    "tumor_board_discussion_points": ["..."]
  }}
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"surgery={result.get('surgical_plan',{}).get('recommended_surgery','N/A')}"
        )
        return self._make_message(
            content       = result,
            citations     = self.citations,
            confidence    = result.get("surgical_plan",{}).get("surgical_confidence_score",0.85),
            requires_human= True,
        )

