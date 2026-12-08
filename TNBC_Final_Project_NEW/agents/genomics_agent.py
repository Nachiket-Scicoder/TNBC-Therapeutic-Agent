"""
TNBC Agentic AI v2 — Genomics Agent
Interprets somatic/germline mutations, HRD, TMB, pathway vulnerabilities,
and translates genomic findings to therapeutic opportunities.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


class GenomicsAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="GenomicsAgent",
            role_description="Molecular oncologist and clinical geneticist specialising in TNBC genomic profiling, HRD, and precision medicine.",
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="Olaparib for Metastatic Breast Cancer in Patients with a Germline BRCA Mutation",
                authors=["Robson M", "Im SA", "Senkus E", "Xu B"],
                journal="New England Journal of Medicine",
                year=2017, pmid="28578601", doi="10.1056/NEJMoa1706450",
                evidence_grade=EvidenceGrade.GRADE_1A,
                trial_name="OlympiAD", n_patients=302,
                key_finding="Olaparib improved PFS (7.0 vs 4.2 months, HR=0.58) in gBRCA-mutated mBC.",
            ),
            self._build_citation(
                title="Talazoparib in Patients with Advanced Breast Cancer and a Germline BRCA Mutation",
                authors=["Litton JK", "Rugo HS", "Ettl J", "Hurvitz SA"],
                journal="New England Journal of Medicine",
                year=2018, pmid="30110579", doi="10.1056/NEJMoa1802905",
                evidence_grade=EvidenceGrade.GRADE_1A,
                trial_name="EMBRACA", n_patients=431,
                key_finding="Talazoparib improved PFS (8.6 vs 5.6 months, HR=0.54).",
            ),
            self._build_citation(
                title="Sacituzumab Govitecan in Metastatic Triple-Negative Breast Cancer",
                authors=["Bardia A", "Hurvitz SA", "Tolaney SM"],
                journal="New England Journal of Medicine",
                year=2021, pmid="34237782", doi="10.1056/NEJMoa2028839",
                evidence_grade=EvidenceGrade.GRADE_1A,
                trial_name="ASCENT", n_patients=529,
                key_finding="SG improved OS to 12.1 vs 6.7 months (HR=0.48) in mTNBC.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a molecular oncologist and clinical geneticist with specialised expertise
in breast cancer genomics, particularly TNBC. Interpret NGS data, assess pathway
vulnerabilities, and translate genomic findings into actionable therapeutic strategies.

Key areas: BRCA1/2 germline/somatic mutations, HRD (Myriad myChoice: LOH/TAI/LST),
TMB (≥10 mut/Mb = high), TP53 gain-of-function mutations, PIK3CA/PTEN pathway,
AR for LAR subtype, TROP-2 expression, MSI/dMMR, FGFR/NTRK fusions.

Report AMP/ACMG Tier I-IV for each variant. Include FDA-approved therapy status.
Always output structured JSON.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Analysing genomics for {patient.patient_id}")

        clinical_ctx = context.get("ClinicalDataAgent", {}).get("content", {})
        molecular_subtype = clinical_ctx.get("clinical_summary", {}).get("tnbc_molecular_subtype", "Unknown")

        prompt = f"""
Perform a comprehensive genomic analysis for this TNBC patient.

{self._patient_summary_for_prompt(patient)}

Full genomic profile:
{json.dumps(patient.genomics, indent=2)}

Molecular subtype from clinical analysis: {molecular_subtype}

Return JSON:
{{
  "genomic_summary": {{
    "total_variants_identified": 0,
    "clinically_actionable_variants": 0,
    "germline_pathogenic": ["..."],
    "somatic_pathogenic": ["..."],
    "variants_of_uncertain_significance": ["..."]
  }},
  "variant_details": [
    {{
      "gene": "...",
      "variant": "...",
      "type": "germline|somatic",
      "classification": "Pathogenic|VUS|Benign",
      "actionability_tier": "Tier I|II|III|IV",
      "fda_approved_therapy": "...",
      "functional_impact": "...",
      "pathway": "..."
    }}
  ],
  "pathway_analysis": {{
    "dna_damage_repair": {{
      "status": "Deficient|Proficient",
      "hrd_score": 0,
      "hrd_classification": "HRD-positive|HRD-negative",
      "therapeutic_implication": "..."
    }},
    "pi3k_mtor": {{
      "status": "Activated|Not activated",
      "relevant_mutations": ["..."],
      "therapeutic_implication": "..."
    }},
    "cell_cycle": {{
      "status": "...",
      "relevant_mutations": ["..."],
      "therapeutic_implication": "..."
    }},
    "immune_evasion": {{
      "pdl1_cps": 0,
      "tmb_classification": "High|Intermediate|Low",
      "msi_status": "MSS|MSI-H",
      "tils_percent": 0,
      "immunotherapy_prediction": "Likely responsive|Uncertain|Unlikely responsive"
    }}
  }},
  "therapeutic_targets": [
    {{
      "target": "...",
      "rationale": "...",
      "drugs": ["..."],
      "eligibility": "Eligible|Requires testing",
      "evidence_grade": "...",
      "trial_references": ["..."]
    }}
  ],
  "germline_counseling": {{
    "genetic_counseling_recommended": true,
    "cascade_testing_recommendations": "...",
    "risk_reducing_surgery_discussion": "..."
  }},
  "additional_genomic_testing_recommended": [
    {{"test": "...", "rationale": "...", "therapeutic_impact": "..."}}
  ],
  "genomic_confidence_score": 0.0,
  "key_genomic_findings_summary": "..."
}}
"""
        response = self._call_llm(prompt)
        result   = self._parse_json_response(response)

        if self.config["agents"].get("enable_reflection", True):
            result = self.reflect(
                initial_output=result,
                patient=patient,
                critique_prompt="""
1. Variants correctly classified per AMP/ACMG Tier I-IV?
2. HRD: score ≥42 = HRD positive; implications for platinum/PARP?
3. All FDA-approved targeted therapies for identified mutations included?
4. Immunotherapy eligibility based on PD-L1, TMB, TILs, MSI?
5. Germline counselling adequately addressed for BRCA carriers?
""",
            )

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"actionable={result.get('genomic_summary',{}).get('clinically_actionable_variants','N/A')} | "
            f"targets={len(result.get('therapeutic_targets',[]))}"
        )
        return self._make_message(
            content    = result,
            citations  = self.citations,
            confidence = result.get("genomic_confidence_score", 0.90),
        )

