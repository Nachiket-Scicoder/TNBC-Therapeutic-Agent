"""TNBC Agentic AI v2 — Radiology & Radiation Oncology Agent"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class RadiologyAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="RadiologyAgent",
            role_description="Breast radiologist and radiation oncologist specialising in TNBC imaging, locoregional RT planning, and SBRT.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="Hypofractionated WBI (START B)",
                authors=["Haviland JS","Owen JR","Dewar JA"],
                journal="Lancet Oncology",year=2013,pmid="23867196",
                doi="10.1016/S1470-2045(13)70386-3",
                evidence_grade=EvidenceGrade.GRADE_1A,trial_name="START B",n_patients=2215,
                key_finding="40 Gy/15 fractions non-inferior to 50 Gy/25 fractions.",
            ),
            self._build_citation(
                title="Post-mastectomy radiotherapy: ASCO-ASTRO-SSO guideline",
                authors=["Morrow M","Van Zee KJ","Strom EA"],
                journal="Journal of Clinical Oncology",year=2021,pmid="34129355",
                evidence_grade=EvidenceGrade.GRADE_1A,
                key_finding="PMRT recommended for T3-T4 or ≥4 positive nodes; discuss for 1-3 nodes.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a combined breast radiologist and radiation oncologist specialising in TNBC.
Interpret multimodal imaging and design comprehensive radiation plans following ASTRO/ESTRO guidelines.

Post-lumpectomy: Whole breast RT mandatory (NCCN Category 1).
Post-mastectomy: T3-T4 or ≥4 positive nodes = PMRT (Category 1); 1-3 nodes = individualised.
Hypofractionation preferred: 40 Gy/15 fx (START B) or 26 Gy/5 fx (FAST-FORWARD).
Boost: TNBC Grade 3, Ki-67 >80%, LVI — reduces local recurrence ~50%.
Left-sided: DIBH technique, mean heart dose <5 Gy, V25Gy <10%.
SBRT: Oligometastatic (1-5 lesions), 24-30 Gy in 3-5 fx.
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Planning radiation therapy for {patient.patient_id}")

        surgery_ctx      = context.get("SurgicalPlanningAgent",{}).get("content",{})
        surgical_approach= surgery_ctx.get("surgical_plan",{}).get("surgery_type","Unknown")

        prompt = f"""
Plan imaging assessment and radiation therapy for this TNBC patient.

{self._patient_summary_for_prompt(patient)}

Imaging: {json.dumps(patient.imaging, indent=2)}
Pathology: {json.dumps(patient.pathology, indent=2)}
Planned surgical approach: {surgical_approach}

Return JSON:
{{
  "imaging_interpretation": {{
    "baseline_mri": {{
      "tumor_size": "...",
      "location": "...",
      "multifocality": false,
      "skin_involvement": false,
      "chest_wall_involvement": false,
      "axillary_nodes": "...",
      "response_monitoring_plan": "..."
    }},
    "systemic_staging": {{"ct_findings": "...", "m_stage": "M0"}}
  }},
  "radiation_indication": {{
    "rt_recommended": true,
    "indication": "...",
    "guideline_basis": "ASTRO/NCCN Category 1",
    "evidence_grade": "1A"
  }},
  "radiation_plan": {{
    "scenario_A_post_lumpectomy": {{
      "treatment": "Whole Breast Irradiation + Boost",
      "whole_breast": {{"dose":"40 Gy","fractions":"15","technique":"IMRT/VMAT with DIBH","schedule":"START B"}},
      "boost": {{
        "indication":"TNBC Grade 3, Ki-67 85%, LVI",
        "dose":"10-16 Gy","fractions":"5-8","technique":"Electron/photon boost"
      }},
      "regional_nodes": {{"supraclavicular_field":"Yes (N1 disease)","axillary_field":"Level III if SLNB only"}}
    }},
    "scenario_B_post_mastectomy": {{
      "treatment": "PMRT + Regional Nodal Irradiation",
      "chest_wall": {{"dose":"45-50.4 Gy","fractions":"25-28","technique":"Electrons 6-9 MeV or photons with bolus"}},
      "regional_nodal": {{"fields":["Supraclavicular","Axillary levels I-II","Internal mammary chain"],"dose":"45-50 Gy"}}
    }},
    "recommended_scenario": "Depends on surgical approach",
    "boost_recommendation": {{"recommended":true,"rationale":"TNBC Grade 3, Ki-67 85%, LVI"}}
  }},
  "oligometastatic_sbrt_plan": {{
    "applicable": false,
    "rationale": "No distant metastasis at staging"
  }},
  "radiation_sequencing": {{
    "relative_to_surgery": "Begin 4-6 weeks post-surgery",
    "relative_to_chemotherapy": "After adjuvant chemotherapy completion",
    "cardiac_technique": "DIBH for left-sided; mean heart dose target <5 Gy"
  }},
  "toxicity_considerations": {{
    "acute": ["Skin erythema/desquamation","Fatigue","Breast oedema"],
    "late": ["Lymphoedema","Fibrosis","Cardiac (left-sided)","Pulmonary"],
    "cardiac_dose_limits": "Mean heart dose <5 Gy; V25 <10%",
    "lung_dose_limits": "V20 <25%"
  }},
  "radiation_confidence_score": 0.0
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(f"[{self.name}] Complete")
        return self._make_message(
            content       = result,
            citations     = self.citations,
            confidence    = result.get("radiation_confidence_score", 0.88),
            requires_human= True,
        )

