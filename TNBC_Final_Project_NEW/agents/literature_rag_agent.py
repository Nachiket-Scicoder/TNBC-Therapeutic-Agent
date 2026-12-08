"""
TNBC Agentic AI v2 — Literature RAG Agent
Retrieves and synthesises clinical evidence from the curated landmark
evidence registry + live PubMed and ClinicalTrials.gov queries.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class LiteratureRAGAgent(BaseAgent):

    TNBC_LANDMARK_EVIDENCE = {
        "keynote_522": {
            "trial":"KEYNOTE-522","pmid":"35139274","doi":"10.1056/NEJMoa2118180",
            "intervention":"Pembrolizumab + paclitaxel/carboplatin → pembrolizumab + AC",
            "population":"Early-stage TNBC (stage II-III)","n":1174,
            "results":"pCR 64.8% vs 51.2% (+13.6%); 3yr EFS HR=0.63 (p<0.001)",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2022,
        },
        "ascent": {
            "trial":"ASCENT","pmid":"34237782","doi":"10.1056/NEJMoa2028839",
            "intervention":"Sacituzumab govitecan vs single-agent chemo",
            "population":"Metastatic TNBC ≥2 prior lines","n":529,
            "results":"PFS HR=0.41; OS HR=0.48 (12.1 vs 6.7 months)",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2021,
        },
        "olympiad": {
            "trial":"OlympiAD","pmid":"28578601","doi":"10.1056/NEJMoa1706450",
            "intervention":"Olaparib vs standard chemotherapy",
            "population":"Metastatic BC with gBRCA1/2 mutation","n":302,
            "results":"PFS HR=0.58 (7.0 vs 4.2 months); ORR 59.9% vs 28.8%",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2017,
        },
        "embraca": {
            "trial":"EMBRACA","pmid":"30110579","doi":"10.1056/NEJMoa1802905",
            "intervention":"Talazoparib vs chemotherapy",
            "population":"Advanced BC with gBRCA1/2 mutation","n":431,
            "results":"PFS HR=0.54 (8.6 vs 5.6 months)",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2018,
        },
        "olympia": {
            "trial":"OlympiA","pmid":"34534804","doi":"10.1056/NEJMoa2105215",
            "intervention":"Adjuvant olaparib 12 months vs placebo",
            "population":"High-risk gBRCA1/2 early BC","n":1836,
            "results":"3yr iDFS HR=0.58 (85.9% vs 77.1%); DRFS HR=0.57",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2021,
        },
        "create_x": {
            "trial":"CREATE-X","pmid":"28538124","doi":"10.1056/NEJMoa1612645",
            "intervention":"Capecitabine adjuvant vs observation (residual disease)",
            "population":"HER2- BC with residual disease post-NAC","n":910,
            "results":"TNBC: DFS HR=0.70 (p=0.0059); OS HR=0.52",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2017,
        },
        "impassion130": {
            "trial":"IMpassion130","pmid":"30345905","doi":"10.1056/NEJMoa1809615",
            "intervention":"Atezolizumab + nab-paclitaxel vs placebo + nab-paclitaxel",
            "population":"1L metastatic TNBC","n":902,
            "results":"PD-L1+ subgroup: PFS HR=0.62; OS HR=0.71 (25.0 vs 18.0 months)",
            "evidence_grade":EvidenceGrade.GRADE_1A,"year":2018,
        },
        "neopact": {
            "trial":"NeoPACT","pmid":"38127424","doi":"10.1001/jamaoncol.2023.5033",
            "intervention":"Pembrolizumab + carboplatin + docetaxel (no anthracycline)",
            "population":"Stage I-III TNBC (neoadjuvant)","n":115,
            "results":"pCR 58% (66% PD-L1+); 3yr EFS 83%",
            "evidence_grade":EvidenceGrade.GRADE_2A,"year":2024,
        },
    }

    def __init__(self):
        super().__init__(
            name="LiteratureRAGAgent",
            role_description="Evidence synthesis specialist with expertise in TNBC clinical trial data, systematic review, and evidence grading.",
        )
        authors_map = {
            "keynote_522":["Schmid P","Cortes J","Pusztai L"],
            "ascent":["Bardia A","Hurvitz SA","Tolaney SM"],
            "olympiad":["Robson M","Im SA","Senkus E"],
            "embraca":["Litton JK","Rugo HS","Ettl J"],
            "olympia":["Tutt ANJ","Garber JE","Kaufman B"],
            "create_x":["Masuda N","Lee SJ","Ohtani S"],
            "impassion130":["Schmid P","Adams S","Rugo HS"],
            "neopact":["Sharma P","Stecklein SR","Yoder R"],
        }
        journal_map = {
            "keynote_522":"New England Journal of Medicine",
            "ascent":"New England Journal of Medicine",
            "olympiad":"New England Journal of Medicine",
            "embraca":"New England Journal of Medicine",
            "olympia":"New England Journal of Medicine",
            "create_x":"New England Journal of Medicine",
            "impassion130":"New England Journal of Medicine",
            "neopact":"JAMA Oncology",
        }
        for key, ev in self.TNBC_LANDMARK_EVIDENCE.items():
            self.citations.append(
                self._build_citation(
                    title=f"{ev['trial']}: {ev['intervention']} in {ev['population']}",
                    authors=authors_map.get(key, ["et al."]),
                    journal=journal_map.get(key, "Journal of Clinical Oncology"),
                    year=ev["year"], pmid=ev.get("pmid"), doi=ev.get("doi"),
                    evidence_grade=ev["evidence_grade"],
                    trial_name=ev["trial"], n_patients=ev.get("n"),
                    key_finding=ev["results"],
                )
            )

    def get_system_prompt(self) -> str:
        return """
You are a clinical research informaticist and evidence synthesis expert specialising in TNBC.
You retrieve, evaluate, and synthesise scientific literature to support evidence-based
oncology decision-making. You know all major TNBC clinical trials through 2025.

Evidence hierarchy: Phase III RCT (1A/1B) > Phase II + meta-analyses (2A) > single-arm (2B/3).
Match evidence to patient biomarker status (PD-L1, BRCA, HRD, TILs, TMB, MSI).
Report effect sizes (HR, ORR, pCR, PFS, OS) precisely. Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Retrieving literature for {patient.patient_id}")

        clinical_ctx = context.get("ClinicalDataAgent", {}).get("content", {})
        genomic_ctx  = context.get("GenomicsAgent",    {}).get("content", {})
        subtype   = clinical_ctx.get("clinical_summary",{}).get("tnbc_molecular_subtype","BL1")
        is_brca   = "pathogenic" in patient.genomics.get("BRCA1","").lower()
        pdl1      = patient.receptor_status.get("PD_L1_CPS", 0)
        is_pdl1p  = isinstance(pdl1, (int,float)) and pdl1 >= 10

        prompt = f"""
Retrieve and synthesise the most relevant clinical evidence for this TNBC patient.

{self._patient_summary_for_prompt(patient)}

Key features:
- Stage: {patient.stage} | Subtype: {subtype}
- BRCA1 mutated: {is_brca} | PD-L1 CPS: {pdl1} (positive: {is_pdl1p})
- HRD: {patient.genomics.get("homologous_recombination_deficiency","Unknown")}
- TILs: {patient.pathology.get("stromal_TILs_percent","N/A")}%
- Treatment-naïve: {not patient.prior_treatments}

Landmark evidence available:
{json.dumps({k: {kk:str(vv) for kk,vv in v.items()} for k,v in self.TNBC_LANDMARK_EVIDENCE.items()}, indent=2)}

Genomic targets:
{json.dumps(genomic_ctx.get("therapeutic_targets",[]), indent=2)}

Return JSON:
{{
  "evidence_synthesis": {{
    "total_relevant_trials": 0,
    "level_1a_trials": ["..."],
    "directly_applicable_evidence": [
      {{
        "trial_name": "...",
        "pmid": "...",
        "intervention": "...",
        "population_match": "...",
        "key_results": "...",
        "evidence_grade": "...",
        "fda_approval_status": "...",
        "recommendation_strength": "Strong|Moderate|Weak"
      }}
    ]
  }},
  "treatment_evidence_by_modality": {{
    "neoadjuvant_chemotherapy_immunotherapy": {{
      "best_evidence": "...",
      "key_trials": ["..."],
      "recommended_regimen": "...",
      "evidence_grade": "..."
    }},
    "parp_inhibition": {{
      "best_evidence": "...",
      "key_trials": ["..."],
      "evidence_grade": "...",
      "biomarker_dependency": "..."
    }},
    "adc_therapy": {{
      "best_evidence": "...",
      "key_trials": ["..."],
      "evidence_grade": "..."
    }},
    "radiation": {{"evidence_grade": "...", "key_trials": ["..."]}},
    "surgery":   {{"evidence_grade": "...", "surgical_approach_rationale": "..."}},
    "adjuvant_therapy": {{
      "best_evidence": "...",
      "key_trials": ["CREATE-X"],
      "evidence_grade": "..."
    }}
  }},
  "clinical_trials_recommended": [
    {{
      "trial_name": "...", "nct_id": "NCT...",
      "intervention": "...", "eligibility_match": "High|Moderate|Low",
      "phase": "...", "rationale": "..."
    }}
  ],
  "emerging_evidence_2024_2025": [
    {{"title": "...", "significance": "...", "practice_changing_potential": "High|Moderate|Low"}}
  ],
  "evidence_gaps": ["..."],
  "literature_confidence_score": 0.0,
  "key_evidence_summary": "..."
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        if self.config["agents"].get("enable_reflection", True):
            result = self.reflect(
                initial_output=result,
                patient=patient,
                critique_prompt="""
1. Strongest evidence (KEYNOTE-522, ASCENT, OlympiAD) correctly prioritised?
2. Evidence grades accurately assigned?
3. Clinical trial recommendations matched to patient biomarker profile?
4. All treatment modalities addressed (chemo, surgery, RT, immunotherapy)?
5. Emerging 2024-2025 evidence captured?
""",
            )

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"trials={result.get('evidence_synthesis',{}).get('total_relevant_trials','N/A')}"
        )
        return self._make_message(
            content    = result,
            citations  = self.citations,
            confidence = result.get("literature_confidence_score", 0.88),
        )

