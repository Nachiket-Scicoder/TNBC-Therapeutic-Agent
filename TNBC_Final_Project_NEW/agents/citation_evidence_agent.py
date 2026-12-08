"""TNBC Agentic AI v2 — Citation & Evidence Agent"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Set

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class CitationEvidenceAgent(BaseAgent):

    EVIDENCE_REGISTRY = [
        {"num":1,"pmid":"35139274","doi":"10.1056/NEJMoa2118180","trial":"KEYNOTE-522",
         "citation":"Schmid, P., Cortes, J., Pusztai, L., et al. (2022). Event-free survival with pembrolizumab in early triple-negative breast cancer. New England Journal of Medicine, 386, 556–567.",
         "grade":"1A","design":"Phase III RCT, n=1174",
         "result":"pCR 64.8% vs 51.2%; EFS HR=0.63 (p<0.001)",
         "supports":["Neoadjuvant pembrolizumab + chemo (Phase 1)"]},
        {"num":2,"pmid":"34237782","doi":"10.1056/NEJMoa2028839","trial":"ASCENT",
         "citation":"Bardia, A., Hurvitz, S. A., Tolaney, S. M., et al. (2021). Sacituzumab govitecan in metastatic triple-negative breast cancer. NEJM, 384, 1529–1541.",
         "grade":"1A","design":"Phase III RCT, n=529",
         "result":"PFS HR=0.41; OS HR=0.48 (12.1 vs 6.7 months)",
         "supports":["Sacituzumab govitecan for mTNBC progression"]},
        {"num":3,"pmid":"28578601","doi":"10.1056/NEJMoa1706450","trial":"OlympiAD",
         "citation":"Robson, M., Im, S. A., Senkus, E., et al. (2017). Olaparib for metastatic breast cancer with germline BRCA mutation. NEJM, 377, 523–533.",
         "grade":"1A","design":"Phase III RCT, n=302",
         "result":"PFS HR=0.58 (7.0 vs 4.2 months); ORR 59.9% vs 28.8%",
         "supports":["Olaparib for gBRCA1 TNBC"]},
        {"num":4,"pmid":"28538124","doi":"10.1056/NEJMoa1612645","trial":"CREATE-X",
         "citation":"Masuda, N., Lee, S. J., Ohtani, S., et al. (2017). Adjuvant capecitabine for breast cancer after preoperative chemotherapy. NEJM, 376, 2147–2159.",
         "grade":"1A","design":"Phase III RCT, n=910",
         "result":"TNBC DFS HR=0.70 (p=0.0059); OS HR=0.52",
         "supports":["Adjuvant capecitabine if residual disease"]},
        {"num":5,"pmid":"34534804","doi":"10.1056/NEJMoa2105215","trial":"OlympiA",
         "citation":"Tutt, A. N. J., Garber, J. E., Kaufman, B., et al. (2021). Adjuvant olaparib for BRCA1/2-mutated breast cancer. NEJM, 384, 2585–2596.",
         "grade":"1A","design":"Phase III RCT, n=1836",
         "result":"3yr iDFS HR=0.58 (85.9% vs 77.1%); p<0.001",
         "supports":["Adjuvant olaparib for gBRCA1 high-risk early BC"]},
        {"num":6,"pmid":"30110579","doi":"10.1056/NEJMoa1802905","trial":"EMBRACA",
         "citation":"Litton, J. K., Rugo, H. S., Ettl, J., et al. (2018). Talazoparib in advanced breast cancer with germline BRCA mutation. NEJM, 379, 753–763.",
         "grade":"1A","design":"Phase III RCT, n=431",
         "result":"PFS HR=0.54 (8.6 vs 5.6 months)",
         "supports":["Talazoparib alternative PARP inhibitor for gBRCA1"]},
        {"num":7,"pmid":"38127424","doi":"10.1001/jamaoncol.2023.5033","trial":"NeoPACT",
         "citation":"Sharma, P., Stecklein, S. R., Yoder, R., et al. (2024). Neoadjuvant pembrolizumab + carboplatin + docetaxel in TNBC. JAMA Oncology, 10, 227–235.",
         "grade":"2A","design":"Phase II single-arm, n=115",
         "result":"pCR 58% (66% PD-L1+); 3yr EFS 83%",
         "supports":["Alternative anthracycline-free neoadjuvant regimen"]},
        {"num":8,"pmid":"21633166","doi":"10.1172/JCI45014","trial":"Lehmann 2011",
         "citation":"Lehmann, B. D., Bauer, J. A., Chen, X., et al. (2011). Identification of TNBC subtypes and preclinical models. Journal of Clinical Investigation, 121, 2750–2767.",
         "grade":"2A","design":"Genomic analysis, n=587",
         "result":"Defined 6 TNBC subtypes with distinct biology",
         "supports":["TNBC BL1 molecular subtype classification"]},
    ]

    def __init__(self):
        super().__init__(
            name="CitationEvidenceAgent",
            role_description="Medical librarian and evidence synthesis expert. Compiles, verifies, and structures all scientific evidence.",
        )

    def get_system_prompt(self) -> str:
        return """
You are a medical research librarian and evidence synthesis expert specialising in oncology.
Compile, verify, and structure all scientific evidence supporting TNBC treatment recommendations.
Assign accurate evidence grades (ESMO/NCCN). Ensure every recommendation has ≥1 citation.
Build an evidence-recommendation matrix. Flag unsupported recommendations.
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Compiling evidence for {patient.patient_id}")

        # Collect all citations from all agents
        all_raw_citations: List[Citation] = []
        agent_recs: Dict[str, List[str]] = {}
        for agent_name, agent_data in context.items():
            for cit in agent_data.get("citations", []):
                all_raw_citations.append(cit)
            agent_recs[agent_name] = self._extract_key_recs(
                agent_name, agent_data.get("content", {})
            )

        # Deduplicate by PMID/title
        seen: Set[str] = set()
        unique_citations = []
        for c in all_raw_citations:
            key = c.pmid or c.title
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)

        tx_plan = context.get("TreatmentPlanningAgent", {}).get("content", {})

        prompt = f"""
Compile and verify all scientific evidence for the TNBC treatment plan.

Patient: {patient.patient_id} | Stage: {patient.stage}

TREATMENT RECOMMENDATIONS:
{json.dumps(agent_recs, indent=2, default=str)[:2000]}

MASTER EVIDENCE REGISTRY:
{json.dumps(self.EVIDENCE_REGISTRY, indent=2)}

Return JSON:
{{
  "evidence_compilation": {{
    "total_citations": 8,
    "grade_1a_citations": 6,
    "grade_2a_citations": 2,
    "overall_evidence_strength": "Strong"
  }},
  "numbered_citation_list": [
    {{
      "citation_number": 1,
      "pmid": "35139274",
      "apa_citation": "Schmid, P., Cortes, J., Pusztai, L., et al. (2022). ...",
      "trial_name": "KEYNOTE-522",
      "evidence_grade": "1A",
      "supports_recommendations": ["Neoadjuvant pembrolizumab + chemo"],
      "key_finding": "pCR 64.8% vs 51.2%; EFS HR=0.63",
      "effect_size": "pCR +13.6%; EFS HR=0.63 (95%CI 0.48-0.82); p<0.001",
      "design": "Phase III RCT, n=1174"
    }}
  ],
  "evidence_recommendation_matrix": [
    {{
      "treatment_recommendation": "...",
      "supporting_citations": [1, 6],
      "evidence_grade": "1A",
      "recommendation_strength": "Strong",
      "fda_approved": true,
      "nccn_category": "Category 1"
    }}
  ],
  "unsupported_recommendations": [],
  "evidence_quality_assessment": {{
    "overall_grade": "...",
    "proportion_1a_evidence": "75%",
    "gaps_identified": ["..."]
  }},
  "citation_confidence_score": 0.95,
  "evidence_synthesis_conclusion": "..."
}}
"""
        response = self._call_llm(prompt, max_tokens=8192)
        result   = self._parse_json_response(response)

        # Inject our curated registry as fallback if the model output is sparse
        if not result.get("numbered_citation_list"):
            result["numbered_citation_list"] = self.EVIDENCE_REGISTRY

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"citations={result.get('evidence_compilation',{}).get('total_citations','N/A')}"
        )
        return self._make_message(
            content    = result,
            citations  = self.citations,
            confidence = result.get("citation_confidence_score", 0.95),
        )

    def _extract_key_recs(self, agent_name: str, content: Dict[str, Any]) -> List[str]:
        recs = []
        if agent_name == "TreatmentPlanningAgent":
            for phase, v in content.get("treatment_sequence", {}).items():
                if isinstance(v, dict):
                    name = v.get("regimen", {}).get("name", "")
                    if name:
                        recs.append(f"{phase}: {name}")
        elif agent_name == "GenomicsAgent":
            for t in content.get("therapeutic_targets", []):
                recs.append(f"Target: {t.get('target')} → {t.get('drugs',['?'])[0]}")
        elif agent_name == "SurgicalPlanningAgent":
            rec = content.get("surgical_plan", {}).get("recommended_surgery", "")
            if rec:
                recs.append(f"Surgery: {rec}")
        return recs

