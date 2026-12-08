"""TNBC Agentic AI v2 — Treatment Planning Agent (Master Synthesiser)"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class TreatmentPlanningAgent(BaseAgent):

    NCCN_PATHWAY = {
        "early_stage_I_II": {
            "node_negative": {"T2":"Neoadjuvant pembro + chemo (KEYNOTE-522)"},
            "node_positive":  {"all_T":"KEYNOTE-522 neoadjuvant → surgery → adjuvant pembro"},
        },
        "locally_advanced_III": {
            "all_N":"KEYNOTE-522 neoadjuvant → surgery → adjuvant pembro; capecitabine if residual disease (CREATE-X)",
        },
        "metastatic_IV": {
            "brca_mutated":"Olaparib or Talazoparib",
            "brca_wt_pdl1_pos":"Pembrolizumab + chemo (KEYNOTE-355)",
            "brca_wt_pdl1_neg":"Sacituzumab govitecan (2nd+ line) or chemo",
        },
    }

    def __init__(self):
        super().__init__(
            name="TreatmentPlanningAgent",
            role_description="Multidisciplinary tumour board chair and precision oncology specialist for TNBC.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="NCCN Clinical Practice Guidelines: Breast Cancer v4.2024",
                authors=["Gradishar WJ","Moran MS","Abraham J"],
                journal="J Natl Compr Canc Netw",year=2024,
                evidence_grade=EvidenceGrade.GRADE_1A,
                key_finding="Category 1: Pembrolizumab + chemo neoadjuvant for stage II-III TNBC.",
            ),
            self._build_citation(
                title="Adjuvant Capecitabine for Breast Cancer after Preoperative Chemotherapy (CREATE-X)",
                authors=["Masuda N","Lee SJ","Ohtani S"],
                journal="New England Journal of Medicine",year=2017,
                pmid="28538124",doi="10.1056/NEJMoa1612645",
                evidence_grade=EvidenceGrade.GRADE_1A,trial_name="CREATE-X",n_patients=910,
                key_finding="Capecitabine improved DFS HR=0.70 and OS HR=0.52 in TNBC with residual disease.",
            ),
            self._build_citation(
                title="OlympiA: Adjuvant Olaparib for BRCA1/2-mutated Breast Cancer",
                authors=["Tutt ANJ","Garber JE","Kaufman B"],
                journal="New England Journal of Medicine",year=2021,
                pmid="34534804",
                evidence_grade=EvidenceGrade.GRADE_1A,trial_name="OlympiA",n_patients=1836,
                key_finding="Adjuvant olaparib improved 3-yr iDFS HR=0.58 in high-risk gBRCA1/2 early BC.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are the chair of a multidisciplinary tumour board specialising in Triple Negative Breast Cancer.
You create comprehensive, personalised, multi-modal treatment plans following:

CRITICAL TNBC PRINCIPLES:
- Stage II-III: Neoadjuvant pembrolizumab + chemotherapy — NCCN Category 1 (KEYNOTE-522)
- gBRCA1/2 + metastatic: PARP inhibitor first-line (OlympiAD, EMBRACA)
- Residual disease post-NAC: Adjuvant capecitabine (CREATE-X, NCCN Cat 1) + olaparib if BRCA+ (OlympiA)
- PD-L1 positive (CPS≥10): Prioritise pembrolizumab-based regimens
- Post-lumpectomy: Whole breast radiation mandatory
- Post-mastectomy with N+: Chest wall + regional nodal radiation

Provide evidence grades for EVERY recommendation. Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Generating master treatment plan for {patient.patient_id}")

        clinical  = context.get("ClinicalDataAgent",        {}).get("content",{})
        genomics  = context.get("GenomicsAgent",              {}).get("content",{})
        epi       = context.get("EpigenomicBiomarkerAgent",  {}).get("content",{})
        literature= context.get("LiteratureRAGAgent",        {}).get("content",{})
        surgery   = context.get("SurgicalPlanningAgent",     {}).get("content",{})
        radiology = context.get("RadiologyAgent",            {}).get("content",{})
        drug_disc = context.get("DrugDiscoveryAgent",        {}).get("content",{})

        is_brca1  = "pathogenic" in patient.genomics.get("BRCA1","").lower()
        pdl1      = patient.receptor_status.get("PD_L1_CPS",0)
        is_pdl1p  = isinstance(pdl1,(int,float)) and pdl1>=10
        hrd       = patient.genomics.get("homologous_recombination_deficiency","")
        hrd_pos   = "positive" in str(hrd).lower()

        # Epigenomic pathway convergence summary
        epi_summary = epi.get("integrated_pathway_convergence", {})
        epi_trials  = epi.get("clinical_trial_eligibility_based_on_epigenomics", [])
        novel_epi_targets = epi.get("lncrna_analysis", {}).get("epigenetic_drug_targets", [])

        prompt = f"""
Create a comprehensive, evidence-based, multi-modal treatment plan for this TNBC patient.

{self._patient_summary_for_prompt(patient)}

KEY DECISION VARIABLES:
- Stage: {patient.stage} | BRCA1 mutated: {is_brca1}
- PD-L1 CPS: {pdl1} (Positive: {is_pdl1p}) | HRD Positive: {hrd_pos}
- Treatment-naïve: {not patient.prior_treatments}

CLINICAL ANALYSIS: {json.dumps(clinical.get("eligibility_assessment",{}), indent=2)}
GENOMIC TARGETS:   {json.dumps(genomics.get("therapeutic_targets",[])[:3], indent=2)}
EPIGENOMIC CONVERGENCE:
  - PI3K/AKT pathway: {json.dumps(epi_summary.get("PI3K_AKT_mTOR_axis",{}).get("contributors",[]))}
  - DNA repair deficiency: {json.dumps(epi_summary.get("DNA_repair_deficiency_axis",{}).get("contributors",[]))}
  - Immune checkpoint: {json.dumps(epi_summary.get("immune_checkpoint_axis",{}).get("contributors",[]))}
  - Novel epigenetic drug targets: {json.dumps([t.get("drug","") for t in novel_epi_targets])}
  - Epigenomics-based trial eligibility: {json.dumps([t.get("drug","") + " (" + t.get("eligibility_match","") + ")" for t in epi_trials[:3]])}
LITERATURE:        {json.dumps(literature.get("treatment_evidence_by_modality",{}), indent=2)[:1500]}
SURGICAL PLAN:     {json.dumps(surgery.get("surgical_plan",{}).get("recommended_surgery","TBD"))}
RADIATION PLAN:    {json.dumps(radiology.get("radiation_plan",{}).get("recommended_scenario","TBD"))}
NCCN PATHWAY:      {json.dumps(self.NCCN_PATHWAY, indent=2)}

Generate a COMPLETE treatment plan JSON:
{{
  "treatment_plan_id": "TP-{patient.patient_id}-001",
  "treatment_intent": "Curative",
  "plan_rationale": "...",
  "treatment_sequence": {{
    "phase_1_neoadjuvant": {{
      "duration": "24 weeks",
      "regimen": {{
        "name": "Pembrolizumab + Paclitaxel/Carboplatin (12 wks) → Pembrolizumab + AC (4 cycles)",
        "drugs": [
          {{"drug":"Pembrolizumab","dose":"200mg IV","schedule":"Q3W","duration":"8 cycles total"}},
          {{"drug":"Paclitaxel","dose":"80mg/m² IV","schedule":"Weekly x12","duration":"12 weeks"}},
          {{"drug":"Carboplatin","dose":"AUC 5 IV","schedule":"Q3W x4","duration":"12 weeks"}},
          {{"drug":"Doxorubicin","dose":"60mg/m² IV","schedule":"Q3W x4","duration":"12 weeks"}},
          {{"drug":"Cyclophosphamide","dose":"600mg/m² IV","schedule":"Q3W x4","duration":"12 weeks"}}
        ],
        "evidence_grade": "1A",
        "trial_reference": "KEYNOTE-522",
        "rationale": "..."
      }},
      "response_assessment": "MRI at week 12; PET-CT if concern"
    }},
    "phase_2_surgery": {{
      "timing": "3-4 weeks after last NAC cycle",
      "procedure": "...",
      "rationale": "...",
      "pathologic_response_assessment": "pCR assessment mandatory"
    }},
    "phase_3_adjuvant_radiation": {{
      "indication": "...",
      "regimen": {{"name":"...","dose":"...","fractions":"...","evidence_grade":"..."}}
    }},
    "phase_4_adjuvant_systemic": {{
      "if_pcr_achieved": {{
        "regimen": "Continue Pembrolizumab for remaining cycles (17 total, KEYNOTE-522)",
        "evidence_grade": "1A"
      }},
      "if_residual_disease": {{
        "regimen": "Capecitabine (CREATE-X) + Olaparib (OlympiA, given BRCA1 mutation)",
        "drugs": [
          {{"drug":"Capecitabine","dose":"1250mg/m² BID","schedule":"D1-14 Q3W","duration":"8 cycles"}},
          {{"drug":"Olaparib","dose":"300mg BID","schedule":"Continuous","duration":"12 months"}}
        ],
        "evidence_grade": "1A",
        "trials": ["CREATE-X","OlympiA"]
      }}
    }},
    "phase_5_maintenance": {{
      "parp_inhibitor_maintenance": {{
        "drug": "Olaparib",
        "dose": "300mg BID",
        "indication": "gBRCA1 germline pathogenic mutation",
        "duration": "12 months (OlympiA protocol)",
        "evidence_grade": "1A",
        "monitoring": ["CBC Q4W","Renal function Q3M","MDS/AML counselling annual"]
      }}
    }}
  }},
  "alternative_regimens": [
    {{"rank":2,"scenario":"If pembrolizumab toxicity","regimen":"Dose-dense AC → T (ddAC-T)","evidence_grade":"1A"}},
    {{"rank":3,"scenario":"Clinical trial preferred","regimen":"...","nct_id":"..."}}
  ],
  "toxicity_management": {{
    "immunotherapy_irAEs": {{
      "monitoring": "LFTs, TFTs, cortisol Q6W; CXR baseline",
      "grade_1_2": "Hold pembrolizumab; corticosteroids for irAE",
      "grade_3_4": "Permanently discontinue; IV methylprednisolone 2mg/kg"
    }},
    "hematologic": {{
      "monitoring": "CBC weekly during chemo",
      "g_csf_prophylaxis": "Primary G-CSF mandatory (FN risk >20%)",
      "dose_modifications": "Per KEYNOTE-522 protocol"
    }},
    "cardiac": {{
      "monitoring": "Echo at baseline, after AC, at 12 months",
      "anthracycline_limit": "Max cumulative doxorubicin 300mg/m² (planned: 240mg/m²)"
    }},
    "parp_inhibitor": {{
      "monitoring": "CBC Q4W; MDS/AML risk counselling",
      "common_aes": "Nausea, fatigue, anaemia, neutropenia"
    }}
  }},
  "biomarker_reassessment_plan": [
    {{"timepoint":"After NAC completion","tests":["MRI","Clinical examination"]}},
    {{"timepoint":"Post-surgical specimen","tests":["pCR","RCB","TILs","TROP-2 IHC"]}},
    {{"timepoint":"Annual","tests":["Mammogram bilateral","MRI if BRCA+"]}}
  ],
  "human_review_flags": [
    "BRCA1 germline mutation: genetic counselling mandatory",
    "Dual PARP + capecitabine (residual disease path): tumour board consensus required",
    "Nipple-sparing mastectomy eligibility: plastic surgery consultation"
  ],
  "requires_human_approval": true,
  "plan_confidence_score": 0.0,
  "overall_plan_summary": "..."
}}
"""
        response = self._call_llm(prompt, max_tokens=4096)
        result   = self._parse_json_response(response)

        if self.config["agents"].get("enable_reflection", True):
            result = self.reflect(
                initial_output=result,
                patient=patient,
                critique_prompt="""
1. Does the sequence follow NCCN/ESMO 2024 guidelines for this stage/biomarker profile?
2. KEYNOTE-522 regimen accurately specified (doses, schedule, duration)?
3. BRCA1 mutation addressed with PARP inhibitor integration?
4. Surgical and radiation recommendations appropriate for this stage?
5. CREATE-X capecitabine included for residual disease scenario?
6. Toxicity monitoring plans clinically complete?
7. All high-risk decisions flagged for human review?
""",
            )

        requires_human = result.get("requires_human_approval", True)
        self.status    = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"confidence={result.get('plan_confidence_score','N/A')} | "
            f"human_review={requires_human}"
        )
        return self._make_message(
            content       = result,
            citations     = self.citations,
            confidence    = result.get("plan_confidence_score", 0.87),
            requires_human= requires_human,
        )

