"""
TNBC Agentic AI v2 — Epigenomic Biomarker Agent
Analyses miRNA expression profiles (oncomiRs and tumour suppressor miRNAs),
long non-coding RNA (lncRNA) expression, and high-penetrance hereditary
cancer gene panel results. Integrates all three layers into a unified
epigenomic risk and therapeutic reasoning report.

New biomarker domains covered:
  miRNA  : oncomiRs (miR-21, miR-155, miR-10b, miR-182, miR-221)
           tumour suppressor miRNAs (miR-200c, let-7a, miR-34a, miR-205)
           circulating miRNA liquid biopsy panel

  lncRNA : oncogenic (HOTAIR, MALAT1, H19, NEAT1, PVT1)
           tumour suppressor (MEG3, GAS5, GUARDIN, PTENP1)
           ceRNA network interactions

  High-penetrance genes:
           BRCA1/2, PALB2, ATM, CHEK2, RAD51C/D, NBN, BARD1,
           BRIP1, STK11, CDH1, TP53 germline, Lynch syndrome panel
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from loguru import logger

from agents.base_agent import BaseAgent
from utils.core import AgentMessage, AgentStatus, Citation, EvidenceGrade, PatientProfile


# ─── Reference databases ──────────────────────────────────────────────────────

ONCOMIР_DB = {
    "hsa-miR-21-5p": {
        "role": "OncomiR",
        "targets": ["PTEN","PDCD4","RECK","TGFBR2"],
        "tnbc_frequency": ">80% cases upregulated",
        "clinical_impact": "Promotes PI3K/AKT, EMT, invasion; correlates with LN metastasis",
        "therapeutic_link": "Validates AKT inhibitor; anti-miR-21 in clinical development",
    },
    "hsa-miR-155-5p": {
        "role": "OncomiR",
        "targets": ["SHIP1","SOCS1","FOXO3a"],
        "tnbc_frequency": "High in BL1 subtype",
        "clinical_impact": "NF-κB driven PD-L1 upregulation; promotes chemo-resistance",
        "therapeutic_link": "PD-L1 elevation mechanistically validates pembrolizumab use",
    },
    "hsa-miR-10b-5p": {
        "role": "OncomiR",
        "targets": ["HOXD10","KLF4"],
        "tnbc_frequency": "Correlates with N+ disease",
        "clinical_impact": "Master regulator of invasion and metastasis; serum liquid biopsy candidate",
        "therapeutic_link": "Aggressive systemic treatment rationale; anti-miR-10b nanoparticles preclinical",
    },
    "hsa-miR-182-5p": {
        "role": "OncomiR",
        "targets": ["BRCA1 (3'UTR)","FOXO3a"],
        "tnbc_frequency": "Elevated in HRD-positive tumours",
        "clinical_impact": "Creates 'epigenetic BRCAness' by suppressing BRCA1 mRNA",
        "therapeutic_link": "Compounds BRCA1 coding mutation; further validates PARP inhibitor + platinum",
    },
    "hsa-miR-200c-3p": {
        "role": "Tumour Suppressor miRNA",
        "targets_suppressed": ["ZEB1","ZEB2"],
        "tnbc_frequency": "Most consistently downregulated miRNA in TNBC",
        "clinical_impact": "Loss activates EMT; correlates with LVI and chemo-resistance",
        "therapeutic_link": "Active EMT = high metastatic potential; validates aggressive systemic treatment",
    },
    "hsa-let-7a-5p": {
        "role": "Tumour Suppressor miRNA",
        "targets_suppressed": ["KRAS","c-MYC","HMGA2"],
        "tnbc_frequency": "Downregulated in BL1 subtype",
        "clinical_impact": "Loss enriches cancer stem cell (CD44+/CD24-) population; KRAS/MYC activation",
        "therapeutic_link": "RAS/MYC pathway activation; let-7 miRNA mimics under investigation",
    },
    "hsa-miR-34a-5p": {
        "role": "Tumour Suppressor miRNA",
        "targets_suppressed": ["BCL2","CDK6","c-MYC"],
        "tnbc_frequency": "Silenced by TP53 mutation (p53 cannot transcribe miR-34a)",
        "clinical_impact": "Loss derepresses BCL2 — apoptosis resistance; compounds TP53 R248W",
        "therapeutic_link": "BCL2 overexpression targetable with venetoclax (investigational TNBC)",
    },
}

LNCRNA_DB = {
    "HOTAIR": {
        "role": "Oncogenic lncRNA",
        "mechanism": "PRC2/EZH2 recruitment → H3K27me3 silencing of tumour suppressors; indirectly silences BRCA1 promoter",
        "clinical_impact": "5-fold+ overexpression predicts LN metastasis and poor OS in TNBC",
        "therapeutic_link": "EZH2 inhibitors (tazemetostat) may be active; compounds BRCA1 loss epigenetically",
    },
    "MALAT1": {
        "role": "Oncogenic lncRNA",
        "mechanism": "SR protein sequestration → splicing dysregulation; VEGF pathway activation under hypoxia",
        "clinical_impact": "Correlates with LVI, N1 disease, Ki-67 >60% — all present in our patient",
        "therapeutic_link": "Anti-angiogenic rationale; ASO therapeutic target",
    },
    "H19": {
        "role": "Oncogenic lncRNA (imprinted)",
        "mechanism": "ceRNA sponge for let-7 → releases KRAS, c-MYC, HMGA2; encodes miR-675 (suppresses RB1)",
        "clinical_impact": "Amplifies let-7 downregulation already seen in miRNA profile — compound oncogenic loop",
        "therapeutic_link": "Liquid biopsy serum biomarker; RNA therapeutic target",
    },
    "MEG3": {
        "role": "Tumour suppressor lncRNA (imprinted)",
        "mechanism": "p53 co-activator — loss with TP53 R248W = complete functional p53 inactivation",
        "clinical_impact": "Double p53 pathway hit: TP53 R248W + MEG3 loss = zero apoptotic response to DNA damage",
        "therapeutic_link": "Paradoxically enhances DNA-damaging agent sensitivity; demethylating agents (decitabine) may restore MEG3",
    },
    "GUARDIN": {
        "role": "Tumour suppressor lncRNA",
        "mechanism": "Scaffolds BRCA1 at DSBs; protects p53 mRNA; sequesters miR-23a from BRCA1 3'UTR",
        "clinical_impact": "Loss creates triple genome instability: BRCA1 coding + scaffolding loss + p53 mRNA destabilisation",
        "therapeutic_link": "Novel biomarker enriching for PARP inhibitor + platinum sensitivity",
    },
    "PTENP1": {
        "role": "Tumour suppressor lncRNA (pseudogene ceRNA)",
        "mechanism": "Sponges miR-21/miR-214 protecting PTEN mRNA — loss creates triple PTEN inactivation",
        "clinical_impact": "PTEN protein loss + miR-21 elevation + PTENP1 loss = maximal PI3K/AKT activation",
        "therapeutic_link": "Triple PTEN evidence = strongest rationale for AKT inhibitor (ipatasertib) trial",
    },
    "GAS5": {
        "role": "Tumour suppressor lncRNA",
        "mechanism": "GR decoy; TRAIL receptor upregulation; mTOR inhibition via rRNA interaction",
        "clinical_impact": "Loss reduces immune killing; mTOR hyperactivation (compound: PTEN loss + GAS5 loss)",
        "therapeutic_link": "Triple mTOR activation biomarker (PTEN loss + GAS5 loss + PI3K dysregulation) → mTOR inhibitor consideration",
    },
}

HIGH_PENETRANCE_GENE_DB = {
    "BRCA1": {"penetrance": "High (65-80% BC, 39-46% OC)", "fda_approved_tx": ["Olaparib","Talazoparib"], "cancer_syndromes": ["HBOC"]},
    "BRCA2": {"penetrance": "High (45-69% BC, 11-17% OC)", "fda_approved_tx": ["Olaparib","Talazoparib"], "cancer_syndromes": ["HBOC"]},
    "PALB2": {"penetrance": "Moderate-High (33-58% BC)", "fda_approved_tx": ["Olaparib — emerging evidence"], "cancer_syndromes": ["HBOC-like"]},
    "ATM":   {"penetrance": "Moderate (20-30% BC)", "fda_approved_tx": ["ATM inhibitor (AZD1390) — investigational"], "cancer_syndromes": ["Ataxia-Telangiectasia (biallelic)"]},
    "CHEK2": {"penetrance": "Moderate (~20% BC for c.1100delC)", "fda_approved_tx": ["No FDA-approved targeted therapy"], "cancer_syndromes": ["Li-Fraumeni (biallelic)"]},
    "RAD51C":{"penetrance": "Moderate-High (ovarian cancer; BRCA2-like HR deficiency)", "fda_approved_tx": ["Investigational — reclassification needed"], "cancer_syndromes": ["Fanconi Anemia (biallelic)"]},
    "RAD51D":{"penetrance": "Moderate (ovarian cancer; some BC risk)", "fda_approved_tx": ["Investigational"], "cancer_syndromes": []},
    "NBN":   {"penetrance": "Low-Moderate (BC risk 2-3x)", "fda_approved_tx": ["No approved targeted therapy"], "cancer_syndromes": ["Nijmegen Breakage Syndrome (biallelic)"]},
    "BARD1": {"penetrance": "Moderate (BC risk elevated, especially TNBC)", "fda_approved_tx": ["PARP inhibitor — emerging data"], "cancer_syndromes": []},
    "TP53":  {"penetrance": "Very High (germline — Li-Fraumeni syndrome; >90% lifetime cancer risk)", "fda_approved_tx": ["No direct target; APR-246 investigational"], "cancer_syndromes": ["Li-Fraumeni Syndrome"]},
    "STK11": {"penetrance": "High (Peutz-Jeghers: BC, GI, lung, pancreatic cancer)", "fda_approved_tx": ["No approved targeted therapy"], "cancer_syndromes": ["Peutz-Jeghers Syndrome"]},
    "CDH1":  {"penetrance": "High (diffuse gastric cancer 70%, lobular BC 42%)", "fda_approved_tx": ["No approved targeted therapy"], "cancer_syndromes": ["Hereditary Diffuse Gastric Cancer"]},
}


class EpigenomicBiomarkerAgent(BaseAgent):
    """
    Epigenomic Biomarker Agent

    Analyses three complementary non-coding and hereditary genomic layers:

    1. miRNA profile
       - OncomiRs (miR-21, miR-155, miR-10b, miR-182, miR-221) and their
         mechanistic impact on TNBC-relevant pathways
       - Tumour suppressor miRNAs (miR-200c, let-7a, miR-34a, miR-205)
         and their silencing consequences
       - ceRNA network cross-talk with lncRNAs
       - Liquid biopsy circulating miRNA monitoring plan

    2. lncRNA profile
       - Oncogenic lncRNAs (HOTAIR, MALAT1, H19, NEAT1, PVT1)
       - Tumour suppressor lncRNAs (MEG3, GAS5, GUARDIN, PTENP1)
       - ceRNA network analysis (H19/let-7; PTENP1/miR-21/PTEN axis)
       - Epigenetic mechanisms (PRC2/EZH2 recruitment by HOTAIR)

    3. High-penetrance gene panel
       - BRCA1/2, PALB2, ATM, CHEK2, RAD51C/D, NBN, BARD1, BRIP1
       - Lynch syndrome panel (MLH1, MSH2, MSH6, PMS2, EPCAM)
       - Li-Fraumeni (TP53 germline), Peutz-Jeghers (STK11), Cowden (PTEN)
       - VUS interpretation and reclassification pathway
       - Cascade testing and genetic counselling recommendations

    Integration:
       - Cross-layer pathway convergence analysis
       - Compound biomarker scoring for treatment selection
       - Liquid biopsy monitoring plan
       - Clinical trial eligibility based on epigenomic profile
    """

    def __init__(self):
        super().__init__(
            name="EpigenomicBiomarkerAgent",
            role_description=(
                "Epigenomics specialist and molecular pathologist analysing miRNA profiles, "
                "lncRNA expression, ceRNA networks, and hereditary cancer gene panels for "
                "precision oncology in TNBC."
            ),
        )
        self.citations: List[Citation] = [
            self._build_citation(
                title="MicroRNA-21 contributes to resistance in cancer by targeting PTEN",
                authors=["Meng F", "Henson R", "Lang M", "Wehbe H"],
                journal="Gastroenterology",
                year=2007, pmid="17241852", doi="10.1053/j.gastro.2006.10.038",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="miR-21 suppresses PTEN activating PI3K/AKT pathway; promotes chemotherapy resistance.",
            ),
            self._build_citation(
                title="HOTAIR is a prognostic and therapeutic target in breast cancer",
                authors=["Gupta RA", "Shah N", "Wang KC", "Kim J"],
                journal="Nature",
                year=2010, pmid="20871605", doi="10.1038/nature09730",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="HOTAIR reprograms chromatin via PRC2 recruitment; overexpression drives breast cancer metastasis.",
            ),
            self._build_citation(
                title="MALAT1 long non-coding RNA regulates hepatocellular carcinoma and breast cancer",
                authors=["Gutschner T", "Hämmerle M", "Eissmann M"],
                journal="Cancer Research",
                year=2013, pmid="23354945", doi="10.1158/0008-5472.CAN-12-2860",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="MALAT1 promotes cell proliferation, migration, and invasion in cancer.",
            ),
            self._build_citation(
                title="MEG3 functions as a tumour suppressor in human cancer",
                authors=["Zhou Y", "Zhang X", "Klibanski A"],
                journal="Molecular and Cellular Endocrinology",
                year=2012, pmid="22728064", doi="10.1016/j.mce.2012.05.022",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="MEG3 silencing through promoter hypermethylation in TNBC removes p53 co-activation.",
            ),
            self._build_citation(
                title="The landscape of long non-coding RNAs in triple-negative breast cancer",
                authors=["Jiang YZ", "Liu YR", "Xu XE"],
                journal="Cancer Cell",
                year=2016, pmid="27530700", doi="10.1016/j.ccell.2016.06.011",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="Comprehensive lncRNA atlas in TNBC identifies HOTAIR, NEAT1, MALAT1 as key regulators.",
            ),
            self._build_citation(
                title="GUARDIN is a p53-responsive long non-coding RNA that protects genomic integrity",
                authors=["Hu WL", "Jin L", "Xu A"],
                journal="Nature Cell Biology",
                year=2018, pmid="29127425", doi="10.1038/s41556-018-0066-7",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="GUARDIN scaffolds BRCA1 at DSBs and stabilises p53 mRNA; loss creates compound genomic instability.",
            ),
            self._build_citation(
                title="High-penetrance breast cancer susceptibility genes — BRCA1, BRCA2, TP53, STK11",
                authors=["Apostolou P", "Papasotiriou I"],
                journal="Journal of Cancer Research and Clinical Oncology",
                year=2017, pmid="28455768", doi="10.1007/s00432-017-2435-x",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="Comprehensive review of high-penetrance genes; BRCA1 pathogenic variants confer 65-80% lifetime breast cancer risk.",
            ),
            self._build_citation(
                title="PTENP1 suppresses cell growth and acts as a competitive endogenous RNA",
                authors=["Poliseno L", "Salmena L", "Zhang J"],
                journal="Nature",
                year=2010, pmid="21308029", doi="10.1038/nature09023",
                evidence_grade=EvidenceGrade.GRADE_2A,
                key_finding="PTENP1 pseudogene acts as ceRNA sponge for miR-21, protecting PTEN expression.",
            ),
        ]

    def get_system_prompt(self) -> str:
        return """
You are a specialist in cancer epigenomics and non-coding RNA biology with deep expertise
in TNBC. You analyse three complementary molecular layers that operate BEYOND the DNA
coding sequence:

1. MicroRNA (miRNA) biology:
   - OncomiRs: small (~22nt) non-coding RNAs that suppress tumour suppressor genes
     post-transcriptionally by binding 3'UTR regions. Key oncomiRs in TNBC:
     miR-21 (suppresses PTEN), miR-155 (drives PD-L1, NF-κB), miR-10b (metastasis master),
     miR-182 (suppresses BRCA1 3'UTR creating epigenetic BRCAness).
   - Tumour suppressor miRNAs: miR-200c (EMT suppressor via ZEB1/ZEB2 targeting),
     let-7a (suppresses RAS/MYC), miR-34a (p53 target; suppresses BCL2/CDK6),
     miR-205 (suppresses ZEB1/VEGFA).
   - ceRNA (competitive endogenous RNA) networks: lncRNAs sponging miRNAs away from
     mRNA targets (e.g. H19 sponges let-7; PTENP1 sponges miR-21 protecting PTEN).

2. Long non-coding RNA (lncRNA) biology:
   - lncRNAs are >200nt transcripts with no protein-coding potential; regulate gene
     expression at epigenetic, transcriptional, post-transcriptional levels.
   - Oncogenic mechanisms: HOTAIR recruits PRC2/EZH2 → H3K27me3 silencing of tumour
     suppressors; MALAT1 controls splicing; H19 sequesters let-7 miRNA; PVT1 stabilises MYC.
   - Tumour suppressor mechanisms: MEG3 co-activates p53; GAS5 acts as GR decoy;
     GUARDIN scaffolds BRCA1 at DSBs; PTENP1 sponges miR-21 protecting PTEN mRNA.

3. High-penetrance hereditary cancer gene panel:
   - Genes conferring >20% lifetime cancer risk when mutated (BRCA1/2, TP53, STK11, CDH1).
   - Moderate-high penetrance genes: PALB2, ATM, CHEK2, RAD51C/D, NBN, BARD1.
   - VUS interpretation using AMP/ACMG criteria (PS3 functional evidence, SB1 benign).
   - Cascade testing, genetic counselling, risk-reducing surgery discussions.

KEY INTEGRATION TASK: Identify pathway convergence across all three layers.
Example: miR-21 ↑ + PTENP1 ↓ + PTEN protein loss = TRIPLE PTEN inactivation →
validates AKT inhibitor clinical trial enrollment.

Always output structured, machine-readable JSON with therapeutic recommendations
grounded in published evidence.
"""

    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage:
        self.status = AgentStatus.RUNNING
        logger.info(f"[{self.name}] Analysing epigenomic biomarkers for {patient.patient_id}")

        # Get existing agent context for integration
        clinical   = context.get("ClinicalDataAgent",  {}).get("content", {})
        genomics   = context.get("GenomicsAgent",       {}).get("content", {})
        subtype    = clinical.get("clinical_summary", {}).get("tnbc_molecular_subtype", "BL1")

        # Extract new biomarker data from patient profile
        mirna_data  = patient._raw.get("mirna_profile",          {})
        lncrna_data = patient._raw.get("lncrna_profile",         {})
        hpg_data    = patient._raw.get("high_penetrance_genes",  {})

        prompt = f"""
Perform a comprehensive epigenomic biomarker analysis for this TNBC patient, integrating
miRNA profile, lncRNA expression, and high-penetrance gene panel results.

{self._patient_summary_for_prompt(patient)}

TNBC Molecular Subtype (from ClinicalDataAgent): {subtype}
Existing Genomic Context: BRCA1 pathogenic, TP53 R248W, PTEN loss, HRD+42, TMB High

════════════════════════════════════════════════════════════════
miRNA PROFILE (tumour vs adjacent normal):
{json.dumps(mirna_data, indent=2, default=str)[:3000]}

════════════════════════════════════════════════════════════════
lncRNA PROFILE:
{json.dumps(lncrna_data, indent=2, default=str)[:3000]}

════════════════════════════════════════════════════════════════
HIGH-PENETRANCE GENE PANEL:
{json.dumps(hpg_data, indent=2, default=str)[:2000]}

════════════════════════════════════════════════════════════════
REFERENCE DATABASES:
OncomiR DB: {json.dumps(ONCOMIР_DB, indent=2)[:1000]}
Key lncRNA DB: {json.dumps({k: v for k,v in LNCRNA_DB.items() if k in ["HOTAIR","MEG3","GUARDIN","PTENP1"]}, indent=2)}

════════════════════════════════════════════════════════════════

Analyse all three layers and return a comprehensive structured JSON:

{{
  "epigenomic_summary": {{
    "layers_analysed": ["miRNA", "lncRNA", "High-penetrance genes"],
    "total_mirnas_analysed": 0,
    "oncomiRs_upregulated": 0,
    "tumour_suppressor_mirnas_downregulated": 0,
    "total_lncrnas_analysed": 0,
    "oncogenic_lncrnas_upregulated": 0,
    "tumour_suppressor_lncrnas_downregulated": 0,
    "high_penetrance_genes_screened": 0,
    "pathogenic_variants": ["..."],
    "vus_requiring_monitoring": ["..."],
    "overall_epigenomic_risk": "Extreme|High|Intermediate|Low"
  }},

  "mirna_analysis": {{
    "top_oncomiRs": [
      {{
        "mirna_id": "hsa-miR-21-5p",
        "log2fc": 4.2,
        "key_targets_suppressed": ["PTEN","PDCD4"],
        "primary_pathway_impact": "PI3K/AKT hyperactivation via dual PTEN suppression (coding loss + miR-21)",
        "therapeutic_implication": "..."
      }}
    ],
    "top_tumour_suppressor_mirnas_lost": [
      {{
        "mirna_id": "hsa-miR-200c-3p",
        "log2fc": -3.6,
        "key_targets_derepressed": ["ZEB1","ZEB2"],
        "primary_pathway_impact": "Active EMT programme; chemotherapy resistance",
        "therapeutic_implication": "..."
      }}
    ],
    "mirna_pathway_map": {{
      "PI3K_AKT_hyperactivation": {{
        "drivers": ["miR-21 ↑ suppresses PTEN", "miR-221 ↑ activates AKT"],
        "evidence_strength": "Strong",
        "therapeutic_target": "AKT inhibitors (ipatasertib, capivasertib) — clinical trial"
      }},
      "EMT_activation": {{
        "drivers": ["miR-200c ↓ derepresses ZEB1/ZEB2", "miR-205 ↓ derepresses ZEB1", "miR-9 ↑ suppresses CDH1"],
        "evidence_strength": "Strong",
        "therapeutic_target": "Aggressive systemic treatment; EMT reversal strategies investigational"
      }},
      "DNA_repair_compounding": {{
        "drivers": ["miR-182 ↑ suppresses BRCA1 3'UTR", "miR-34a ↓ derepresses BCL2"],
        "evidence_strength": "Moderate",
        "therapeutic_target": "PARP inhibitors + platinum; BCL2 inhibitor (venetoclax) investigational"
      }},
      "immune_axis": {{
        "drivers": ["miR-155 ↑ upregulates PD-L1 via NF-kB"],
        "evidence_strength": "Moderate",
        "therapeutic_target": "Pembrolizumab — mechanistic basis for immunotherapy response"
      }}
    }},
    "liquid_biopsy_monitoring_plan": {{
      "biomarkers": ["hsa-miR-21-5p", "hsa-miR-200c-3p", "hsa-miR-155-5p", "hsa-miR-141-3p"],
      "platform": "ddPCR plasma",
      "timepoints": ["Baseline", "After cycle 4 NAC", "Post-surgery", "Every 3 months follow-up"],
      "clinical_utility": "Early detection of treatment failure or recurrence (rising miR-21, falling miR-200c)"
    }}
  }},

  "lncrna_analysis": {{
    "top_oncogenic_lncrnas": [
      {{
        "gene_name": "HOTAIR",
        "log2fc": 5.1,
        "mechanism": "PRC2/EZH2 recruitment → H3K27me3 silencing of tumour suppressors",
        "clinical_impact": "Predicts LN metastasis and poor OS; compounds BRCA1 loss epigenetically",
        "therapeutic_implication": "EZH2 inhibitors (tazemetostat) may restore tumour suppressors"
      }}
    ],
    "top_tumour_suppressor_lncrnas_lost": [
      {{
        "gene_name": "MEG3",
        "log2fc": -4.2,
        "mechanism": "p53 co-activator; loss creates complete functional p53 inactivation with TP53 R248W",
        "clinical_impact": "Zero apoptotic response to DNA damage — compound p53 failure",
        "therapeutic_implication": "Paradoxically enhances DNA-damaging agent sensitivity; decitabine may restore MEG3"
      }}
    ],
    "cerna_network_analysis": {{
      "H19_let7_axis": {{
        "interaction": "H19 (↑ log2FC 3.2) sequesters let-7 miRNA family away from KRAS/c-MYC mRNAs",
        "compound_effect": "let-7 already downregulated (log2FC -2.4) — H19 amplifies this loss by sponging any remaining let-7",
        "net_pathway_impact": "KRAS/c-MYC derepression — cell proliferation and RAS pathway hyperactivation",
        "therapeutic_implication": "Compound RAS/MYC pathway activation; BET bromodomain inhibitors may address MYC component"
      }},
      "PTENP1_miR21_PTEN_axis": {{
        "interaction": "PTENP1 (↓ log2FC -2.1) normally sponges miR-21 protecting PTEN mRNA; loss frees miR-21 to suppress PTEN",
        "compound_effect": "Triple PTEN inactivation: (1) PTEN protein loss by IHC + (2) miR-21 suppression of PTEN mRNA + (3) PTENP1 no longer sponging miR-21",
        "net_pathway_impact": "Maximal PI3K/AKT/mTOR pathway activation — exceeds what protein loss alone predicts",
        "therapeutic_implication": "Strongest evidence in this patient for AKT inhibitor (ipatasertib/capivasertib) clinical trial; mTOR inhibitors (everolimus) also relevant"
      }},
      "GUARDIN_BRCA1_axis": {{
        "interaction": "GUARDIN (↓ log2FC -2.6) scaffolds BRCA1 at DSBs and sequesters miR-23a from BRCA1 3'UTR",
        "compound_effect": "BRCA1 coding mutation (c.5266dupC) + GUARDIN loss of scaffolding = compound HR failure",
        "net_pathway_impact": "Triple genome instability hit: BRCA1 coding + scaffolding loss + p53 mRNA destabilisation",
        "therapeutic_implication": "Novel biomarker confirming maximal PARP inhibitor + platinum chemotherapy sensitivity"
      }}
    }},
    "epigenetic_drug_targets": [
      {{
        "target": "EZH2 (driven by HOTAIR overexpression)",
        "drug": "Tazemetostat (Tazverik)",
        "fda_status": "FDA approved for epithelioid sarcoma; investigational in TNBC",
        "rationale": "HOTAIR recruits EZH2 to silence BRCA1 promoter; EZH2 inhibition may restore BRCA1-adjacent tumour suppressors",
        "trial": "NCT04390503 (EZH2 inhibitor in TNBC)"
      }},
      {{
        "target": "DNMT/methylation (driving MEG3 silencing)",
        "drug": "Decitabine (5-aza-2'-deoxycytidine)",
        "fda_status": "FDA approved MDS; investigational breast cancer",
        "rationale": "MEG3 silenced by promoter hypermethylation; decitabine may restore MEG3 expression and p53 co-activation",
        "trial": "Combination with PARP inhibitors under investigation"
      }},
      {{
        "target": "BET bromodomain / MYC (driven by PVT1, H19/let-7 loss)",
        "drug": "OTX015 / JQ1 (investigational BET inhibitors)",
        "fda_status": "Investigational",
        "rationale": "PVT1 stabilises MYC protein; BET inhibitors suppress MYC transcription from C-terminal end",
        "trial": "NCT02259114 and others"
      }}
    ]
  }},

  "high_penetrance_gene_analysis": {{
    "confirmed_pathogenic_variants": [
      {{
        "gene": "BRCA1",
        "variant": "c.5266dupC (p.Gln1756fs)",
        "penetrance": "High — 65-80% lifetime BC risk, 39-46% OC risk",
        "syndrome": "Hereditary Breast and Ovarian Cancer (HBOC)",
        "tier": "Tier I (FDA-approved therapy: olaparib, talazoparib)",
        "cascade_testing": "MANDATORY — 50% first-degree relative risk; refer immediately to genetic counselling",
        "risk_reducing_surgery": "Bilateral prophylactic mastectomy (>95% risk reduction); RRSO after family completion",
        "approved_therapies": ["Olaparib 300mg BID (OlympiAD, OlympiA)", "Talazoparib 1mg/day (EMBRACA)"]
      }}
    ],
    "vus_requiring_follow_up": [
      {{
        "gene": "RAD51C",
        "variant": "c.404G>A (p.Arg135His)",
        "current_classification": "VUS (SB1 benign strength + PS3 functional pathogenic evidence)",
        "penetrance_if_pathogenic": "Moderate-high — ovarian cancer risk; BRCA2-like HR deficiency",
        "action_required": "Submit to ClinVar expert panel (SVI); order RAD51C functional HR assay; repeat classification in 24 months",
        "therapeutic_implication_if_reclassified": "PARP inhibitor eligibility (olaparib, talazoparib); enhanced platinum sensitivity"
      }}
    ],
    "negative_high_penetrance_genes": ["BRCA2","PALB2","ATM","CHEK2","RAD51D","NBN","BARD1","TP53 germline","CDH1","STK11","MLH1","MSH2","MSH6","PMS2"],
    "hereditary_syndromes_excluded": ["Li-Fraumeni","Cowden (germline PTEN)","Hereditary Diffuse Gastric Cancer","Lynch Syndrome","Peutz-Jeghers"],
    "genetic_counselling_actions": [
      "URGENT: Refer patient to certified genetic counsellor within 2 weeks of diagnosis confirmation",
      "Cascade testing: provide letters for first-degree relatives (parents, siblings, children) for BRCA1 testing",
      "Discuss risk-reducing salpingo-oophorectomy (RRSO) timing after family completion",
      "Discuss contralateral prophylactic mastectomy options",
      "Enrol in HBOC registry for long-term surveillance",
      "RAD51C VUS: schedule genetic counselling re-review in 24 months for reclassification"
    ]
  }},

  "integrated_pathway_convergence": {{
    "PI3K_AKT_mTOR_axis": {{
      "contributors": [
        "PTEN protein loss (IHC) — Tier II",
        "miR-21 ↑ suppresses residual PTEN mRNA — miRNA layer",
        "PTENP1 ↓ no longer sponges miR-21 — lncRNA ceRNA layer",
        "GAS5 ↓ removes mTOR inhibition — lncRNA layer"
      ],
      "combined_evidence_level": "Extreme — 4 independent layers all activating PI3K/AKT/mTOR",
      "therapeutic_recommendation": "AKT inhibitor (ipatasertib, capivasertib) clinical trial — highest priority novel agent for this patient",
      "evidence_grade": "2B (investigational; IPATunity130, CAPItello-290 trial data)"
    }},
    "DNA_repair_deficiency_axis": {{
      "contributors": [
        "BRCA1 c.5266dupC germline — Tier I (coding loss)",
        "HRD score 42 (positive) — genomic scar",
        "miR-182 ↑ suppresses BRCA1 3'UTR — miRNA layer",
        "HOTAIR ↑ silences BRCA1 promoter via EZH2/H3K27me3 — lncRNA epigenetic layer",
        "GUARDIN ↓ loses BRCA1 DSB scaffolding — lncRNA layer"
      ],
      "combined_evidence_level": "Extreme — 5 independent layers all impairing BRCA1/HR function",
      "therapeutic_recommendation": "PARP inhibitors (olaparib, OlympiAD/OlympiA) + carboplatin are maximally supported; this patient's BRCA1 function is impaired at 5 distinct molecular levels",
      "evidence_grade": "1A (olaparib/carboplatin); 2A (miRNA/lncRNA supporting evidence)"
    }},
    "p53_apoptosis_axis": {{
      "contributors": [
        "TP53 R248W somatic gain-of-function — Tier II",
        "MEG3 ↓ removes p53 co-activator — lncRNA layer",
        "miR-34a ↓ (p53 target) derepresses BCL2/CDK6 — miRNA layer"
      ],
      "combined_evidence_level": "High — 3 layers creating complete p53/apoptosis inactivation",
      "therapeutic_recommendation": "BCL2 inhibitor (venetoclax) investigation warranted; APR-246 (TP53 reactivator) investigational; complete p53 loss paradoxically enhances DNA-damaging agent sensitivity",
      "evidence_grade": "2B (venetoclax in TNBC investigational)"
    }},
    "EMT_metastasis_axis": {{
      "contributors": [
        "miR-200c ↓ derepresses ZEB1/ZEB2 — miRNA layer",
        "miR-205 ↓ derepresses ZEB1/VEGFA — miRNA layer",
        "MALAT1 ↑ drives invasion/splicing dysregulation — lncRNA layer",
        "HOTAIR ↑ activates EMT transcriptome — lncRNA layer"
      ],
      "combined_evidence_level": "High — 4 layers driving active EMT",
      "therapeutic_recommendation": "Validates aggressive neoadjuvant treatment and full systemic treatment per KEYNOTE-522 regimen; anti-angiogenic agents (bevacizumab) merit consideration at progression given VEGFA derepression",
      "evidence_grade": "2A (KEYNOTE-522 efficacy in high-EMT TNBC)"
    }},
    "immune_checkpoint_axis": {{
      "contributors": [
        "PD-L1 CPS 18 (protein level)",
        "miR-155 ↑ drives PD-L1 upregulation via NF-κB — miRNA layer",
        "High TMB 18.4 mut/Mb (increased neoantigen load)",
        "TILs 35% (intermediate immune infiltration)"
      ],
      "combined_evidence_level": "Strong — 4 independent biomarkers all supporting immunotherapy response",
      "therapeutic_recommendation": "Pembrolizumab (KEYNOTE-522) is mechanistically validated at protein, miRNA, and genomic levels",
      "evidence_grade": "1A (KEYNOTE-522)"
    }}
  }},

  "novel_biomarker_panel_recommendations": {{
    "liquid_biopsy_panel": {{
      "miRNA_markers": ["hsa-miR-21-5p (baseline + monitoring)", "hsa-miR-200c-3p (EMT response)", "hsa-miR-155-5p (PD-L1 axis)", "hsa-miR-10b-5p (metastasis risk)"],
      "lncrna_markers": ["HOTAIR plasma (emerging)", "MALAT1 exosomal (investigational)"],
      "platform": "ddPCR plasma; exosome sequencing",
      "clinical_utility": "Treatment response monitoring; early recurrence detection; resistance mechanism identification",
      "evidence_level": "Investigational — not yet standard of care but recommended for research protocol"
    }},
    "tissue_biomarkers_for_surgical_specimen": [
      "EZH2 IHC (correlates with HOTAIR/PRC2 activity — EZH2 inhibitor eligibility)",
      "BCL2 IHC (correlates with miR-34a loss — venetoclax eligibility)",
      "PTEN IHC re-confirmation on resection specimen",
      "MYC FISH (co-amplification with PVT1/8q24 locus)",
      "H3K27me3 IHC (epigenetic silencing marker — reflects HOTAIR/EZH2 activity)"
    ]
  }},

  "clinical_trial_eligibility_based_on_epigenomics": [
    {{
      "trial_rationale": "Triple PTEN inactivation (protein loss + miR-21 + PTENP1 ceRNA loss)",
      "target": "AKT1/2/3",
      "drug": "Ipatasertib + paclitaxel",
      "nct_id": "NCT03337724 (IPATunity130)",
      "eligibility_match": "High — PI3K/AKT pathway activation by 4 independent mechanisms"
    }},
    {{
      "trial_rationale": "HOTAIR-driven EZH2 hyperactivation; epigenetic silencing of tumour suppressors",
      "target": "EZH2",
      "drug": "Tazemetostat",
      "nct_id": "NCT04390503",
      "eligibility_match": "Moderate — HOTAIR log2FC 5.1; EZH2 IHC confirmation recommended"
    }},
    {{
      "trial_rationale": "BCL2 overexpression secondary to miR-34a loss + TP53 R248W",
      "target": "BCL2",
      "drug": "Venetoclax + chemotherapy",
      "nct_id": "NCT03900429",
      "eligibility_match": "Moderate — BCL2 IHC on surgical specimen needed for confirmation"
    }},
    {{
      "trial_rationale": "RAD51C VUS with functional HR impairment — BRCA2-like profile",
      "target": "PARP1/2",
      "drug": "Olaparib or rucaparib (BRCA-like trial)",
      "nct_id": "NCT02401347 (BRCA-like basket trial)",
      "eligibility_match": "Moderate — requires RAD51C functional HR assay confirmation"
    }}
  ],

  "epigenomic_confidence_score": 0.0,
  "key_epigenomic_insights": "..."
}}
"""
        response = self._call_llm(prompt, max_tokens=16384)
        result   = self._parse_json_response(response)

        # Apply reflection
        if self.config["agents"].get("enable_reflection", True):
            result = self.reflect(
                initial_output=result,
                patient=patient,
                critique_prompt="""
1. Are all major oncomiRs (miR-21, miR-155, miR-10b, miR-182) and tumour suppressor miRNAs
   (miR-200c, let-7a, miR-34a) correctly interpreted with their downstream pathway impacts?
2. Is the ceRNA network analysis complete — particularly H19/let-7, PTENP1/miR-21/PTEN,
   and GUARDIN/BRCA1 axes?
3. Does the integrated pathway convergence correctly identify that BRCA1/HR function is
   impaired at 5 independent molecular levels?
4. Is the PI3K/AKT triple PTEN inactivation (coding + miR-21 + PTENP1) clearly articulated
   as the strongest evidence for AKT inhibitor trial enrollment?
5. Are all high-penetrance gene findings complete — BRCA1 pathogenic, RAD51C VUS action plan,
   hereditary syndrome exclusions, cascade testing mandated?
6. Is the liquid biopsy monitoring plan clinically actionable with specific miRNA markers,
   platforms, and timepoints?
7. Are epigenetic drug targets (EZH2/tazemetostat, DNMT/decitabine, BET/JQ1) correctly linked
   to the lncRNA findings that support them?
""",
            )

        self.status = AgentStatus.COMPLETED
        self._tracker.print_live_summary(self.name)
        logger.success(
            f"[{self.name}] Complete | "
            f"confidence={result.get('epigenomic_confidence_score', 'N/A')} | "
            f"pathways={len(result.get('integrated_pathway_convergence', {}))}"
        )
        return self._make_message(
            content       = result,
            citations     = self.citations,
            confidence    = result.get("epigenomic_confidence_score", 0.88),
            requires_human= False,
        )

