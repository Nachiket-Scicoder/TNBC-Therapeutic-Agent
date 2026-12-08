"""
TNBC Agentic AI v2 — Main Entry Point
CLI runner with built-in token tracking and cost reporting.

Model: nvidia/nemotron-3-super-120b-a12b:free via OpenRouter
Pricing: free model tier, tracked as $0.00 estimated cost

Usage:
    python main.py --patient data/sample_patient.json
    python main.py --patient data/sample_patient.json --no-hitl
    python main.py --demo          # demo without API calls
    python main.py --mcp-server    # start MCP tool server
    python main.py --token-info    # show pricing reference
""" 

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
MODEL_NAME = "nvidia/nemotron-3-super-120b-a12b:free"


# ─── Argument parsing ─────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tnbc-ai-v2",
        description=(
            "TNBC Precision Oncology Agentic AI v2\n"
            f"Model: {MODEL_NAME} via OpenRouter\n"
            "Includes built-in token tracking and cost reporting."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with HITL review gates:
  python main.py --patient data/sample_patient.json

  # Autonomous mode (no HITL prompts — batch processing):
  python main.py --patient data/sample_patient.json --no-hitl

  # Demo mode — generates report without API calls:
  python main.py --demo

  # Start MCP oncology tool server:
  python main.py --mcp-server

  # Print token pricing reference:
  python main.py --token-info
        """,
    )
    parser.add_argument("--patient",  "-p", type=str,
                        default="data/sample_patient.json",
                        help="Path to patient JSON file")
    parser.add_argument("--no-hitl",  action="store_true",
                        help="Disable human-in-the-loop gates (autonomous mode)")
    parser.add_argument("--mcp-server", action="store_true",
                        help="Start the MCP oncology tool server")
    parser.add_argument("--demo",     action="store_true",
                        help="Run demo with pre-built context (no API key needed)")
    parser.add_argument("--token-info", action="store_true",
                        help="Print token pricing reference and exit")
    parser.add_argument("--save-context", action="store_true",
                        help="Save full agent context JSON for auditing")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="Output directory (default: outputs)")
    return parser.parse_args()


# ─── Token info display ────────────────────────────────────────────────────────

def show_token_info() -> None:
    console.print()
    console.print(Panel(
        "[bold]TNBC Agentic AI v2 — Token Pricing Reference[/bold]\n"
        f"Model: [cyan]{MODEL_NAME}[/cyan] via OpenRouter",
        border_style="cyan",
    ))

    tbl = Table(show_lines=True, title="Configured Model Pricing")
    tbl.add_column("Model",          style="cyan",  width=32)
    tbl.add_column("Input $/1M",     style="green", width=14)
    tbl.add_column("Output $/1M",    style="green", width=14)
    tbl.add_column("Provider",       style="yellow", width=12)
    tbl.add_column("Notes",          style="white",  width=28)

    tbl.add_row(MODEL_NAME, "$0.00", "$0.00", "OpenRouter", "Used in this framework")
    console.print(tbl)

    console.print()
    tbl2 = Table(show_lines=True, title="Estimated Cost per Pipeline Run (9 agents + reflection)")
    tbl2.add_column("Scenario",               style="white",  width=30)
    tbl2.add_column("Approx Tokens",          style="cyan",   width=16)
    tbl2.add_column("Configured Cost",        style="green",  width=18)

    tbl2.add_row("Minimal (no reflection)",   "~40K total",  "$0.00")
    tbl2.add_row("Standard (2-round reflect)","~70K total",  "$0.00")
    tbl2.add_row("Full (3-round + verbose)",  "~120K total", "$0.00")
    console.print(tbl2)

    console.print()
    console.print(
        "[dim]Token counts are estimates. Actual usage depends on patient data size,\n"
        "prompt lengths, and how verbose the model is in its JSON outputs.\n"
        "All token counts and costs are logged to outputs/token_report_*.json[/dim]"
    )
    console.print()


# ─── Pipeline runner ──────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> None:
    from orchestrator.orchestrator import TNBCOrchestrator

    patient_path = args.patient
    if not Path(patient_path).exists():
        console.print(f"[red]Error: Patient file not found: {patient_path}[/red]")
        sys.exit(1)

    console.print()
    console.print(Panel(
        "[bold cyan]TNBC Precision Oncology Agentic AI v2[/bold cyan]\n"
        f"[dim]Model: {MODEL_NAME} via OpenRouter | "
        "Token tracking: ENABLED[/dim]",
        border_style="cyan",
    ))
    console.print(f"[dim]Patient: {patient_path}[/dim]")
    console.print(f"[dim]HITL:    {'disabled (autonomous mode)' if args.no_hitl else 'enabled'}[/dim]")
    console.print(f"[dim]Output:  {args.output_dir}[/dim]\n")

    orchestrator = TNBCOrchestrator(disable_hitl=args.no_hitl)
    result       = orchestrator.run(patient_path)

    if args.save_context:
        ctx_path = orchestrator.save_context()
        console.print(f"[dim]Context saved: {ctx_path}[/dim]")

    # Pretty-print final result summary
    console.print("\n[bold]Pipeline Result Summary:[/bold]")
    token_s = result.get("token_summary", {})
    tbl = Table(show_lines=True, title="Run Summary")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value",  style="white")
    tbl.add_row("Status",              result.get("status","N/A"))
    tbl.add_row("Patient ID",          result.get("patient_id","N/A"))
    tbl.add_row("Elapsed",             f"{result.get('elapsed_seconds','N/A')}s")
    tbl.add_row("Model used",          token_s.get("model", MODEL_NAME))
    tbl.add_row("Total API calls",     str(token_s.get("total_api_calls","N/A")))
    tbl.add_row("Total tokens",        f"{token_s.get('total_tokens',0):,}")
    tbl.add_row("Input tokens",        f"{token_s.get('total_input_tokens',0):,}")
    tbl.add_row("Output tokens",       f"{token_s.get('total_output_tokens',0):,}")
    tbl.add_row("Reasoning tokens",    f"{token_s.get('total_reasoning_tokens',0):,}")
    tbl.add_row("Estimated cost (USD)","$" + f"{token_s.get('total_cost_usd',0):.6f}")
    tbl.add_row("Report saved",        result.get("report_path","N/A"))
    tbl.add_row("Token log saved",     result.get("token_report","N/A"))
    console.print(tbl)


# ─── MCP server ───────────────────────────────────────────────────────────────

def run_mcp_server() -> None:
    from mcp.mcp_server import run_mcp_server as _run
    console.print("[bold]Starting TNBC Oncology MCP Server (stdio transport)…[/bold]")
    asyncio.run(_run())


# ─── Demo mode ────────────────────────────────────────────────────────────────

def run_demo() -> None:
    """
    Generate a sample report and token summary from pre-built context.
    No API key required — useful for testing the output format.
    """
    from pathlib import Path
    from report.report_generator import ReportGenerator
    from utils.core import (
        load_patient, TokenTracker, AgentTokenSummary, TokenCall
    )
    import time

    console.print("\n[bold cyan]TNBC AI v2 — Demo Mode[/bold cyan]")
    console.print("[dim]Generating sample report with pre-built context (no API calls)[/dim]\n")

    patient    = load_patient("data/sample_patient.json")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # ── Build a fake tracker with realistic numbers ────────────────────────────
    TokenTracker.reset()
    tracker = TokenTracker.get_instance()

    # Simulate 9 agents × 2 calls each (run + reflection)
    demo_agents = [
        ("ClinicalDataAgent",         2847,  891, "run"),
        ("ClinicalDataAgent",         1920,  670, "reflection"),
        ("GenomicsAgent",             3102, 1043, "run"),
        ("GenomicsAgent",             2105,  730, "reflection"),
        ("EpigenomicBiomarkerAgent",  3600, 1200, "run"),
        ("EpigenomicBiomarkerAgent",  2400,  800, "reflection"),
        ("LiteratureRAGAgent",        3580, 1210, "run"),
        ("LiteratureRAGAgent",        2250,  780, "reflection"),
        ("SurgicalPlanningAgent",     2100,  850, "run"),
        ("RadiologyAgent",            2300,  910, "run"),
        ("DrugDiscoveryAgent",        3100, 1050, "run"),
        ("DrugDiscoveryAgent",        1900,  680, "reflection"),
        ("TreatmentPlanningAgent",    4200, 1680, "run"),
        ("TreatmentPlanningAgent",    2800,  990, "reflection"),
        ("CitationEvidenceAgent",     3100, 1280, "run"),
        ("ReflectionAgent",           3800, 1100, "run"),
        ("ReflectionAgent",           2900,  870, "reflection"),
        ("ReflectionAgent",           3200,  990, "reflection"),
    ]
    for agent, inp, out, ctype in demo_agents:
        tracker.record(
            agent_name    = agent,
            model         = MODEL_NAME,
            input_tokens  = inp,
            output_tokens = out,
            elapsed_sec   = round(0.8 + inp / 4000, 2),
            call_type     = ctype,
        )

    # ── Pre-built context ──────────────────────────────────────────────────────
    demo_context = {
        "EpigenomicBiomarkerAgent": {
            "content": {
                "epigenomic_summary": {
                    "layers_analysed": ["miRNA", "lncRNA", "High-penetrance genes"],
                    "total_mirnas_analysed": 9,
                    "oncomiRs_upregulated": 5,
                    "tumour_suppressor_mirnas_downregulated": 4,
                    "total_lncrnas_analysed": 9,
                    "oncogenic_lncrnas_upregulated": 5,
                    "tumour_suppressor_lncrnas_downregulated": 4,
                    "high_penetrance_genes_screened": 18,
                    "pathogenic_variants": ["BRCA1 c.5266dupC (p.Gln1756fs) — germline pathogenic"],
                    "vus_requiring_monitoring": ["RAD51C c.404G>A (p.Arg135His) — VUS, functional HR assay recommended"],
                    "overall_epigenomic_risk": "Extreme",
                },
                "mirna_analysis": {
                    "top_oncomiRs": [
                        {"mirna_id":"hsa-miR-21-5p","log2fc":4.2,"key_targets_suppressed":["PTEN","PDCD4"],"primary_pathway_impact":"PI3K/AKT hyperactivation via dual PTEN suppression (protein loss + miR-21 post-transcriptional silencing)","therapeutic_implication":"Validates AKT inhibitor trial (ipatasertib); anti-miR-21 in development"},
                        {"mirna_id":"hsa-miR-155-5p","log2fc":3.1,"key_targets_suppressed":["SHIP1","SOCS1","FOXO3a"],"primary_pathway_impact":"NF-kB-driven PD-L1 upregulation; promotes immunotherapy sensitivity; miR-155/PD-L1 mechanistic link","therapeutic_implication":"Mechanistically validates pembrolizumab — PD-L1 elevation is partly miR-155 driven"},
                        {"mirna_id":"hsa-miR-10b-5p","log2fc":2.8,"key_targets_suppressed":["HOXD10","KLF4"],"primary_pathway_impact":"Master regulator of invasion and LN metastasis; expression correlates with N1 disease in our patient","therapeutic_implication":"High metastatic potential validates aggressive systemic treatment; serum miR-10b liquid biopsy candidate"},
                        {"mirna_id":"hsa-miR-182-5p","log2fc":2.4,"key_targets_suppressed":["BRCA1 3'UTR","FOXO3a"],"primary_pathway_impact":"Suppresses BRCA1 mRNA via 3'UTR binding — creates epigenetic BRCAness COMPOUNDING the gBRCA1 coding mutation","therapeutic_implication":"5th layer of BRCA1/HR deficiency; further validates PARP inhibitor + carboplatin strategy"},
                        {"mirna_id":"hsa-miR-221-3p","log2fc":1.9,"key_targets_suppressed":["CDKN1B (p27)","ESR1"],"primary_pathway_impact":"Suppresses CDK inhibitor p27 driving cell cycle deregulation; associated with doxorubicin resistance","therapeutic_implication":"Monitor AC phase response; miR-221 elevation may reduce anthracycline efficacy; carboplatin inclusion critical"},
                    ],
                    "top_tumour_suppressor_mirnas_lost": [
                        {"mirna_id":"hsa-miR-200c-3p","log2fc":-3.6,"key_targets_derepressed":["ZEB1","ZEB2"],"primary_pathway_impact":"Most consistently downregulated miRNA in TNBC; ZEB1/ZEB2 activation drives active EMT programme and LVI (present in our patient)","therapeutic_implication":"Active EMT = high metastatic potential; validates KEYNOTE-522 aggressive neoadjuvant regimen; EMT reversal strategies under investigation"},
                        {"mirna_id":"hsa-let-7a-5p","log2fc":-2.4,"key_targets_derepressed":["KRAS","c-MYC","HMGA2"],"primary_pathway_impact":"Loss enriches CD44+/CD24- cancer stem cell population; derepresses RAS/MYC oncogenic axis","therapeutic_implication":"RAS/MYC hyperactivation; let-7 miRNA mimics investigational; cancer stem cell contribution to recurrence risk"},
                        {"mirna_id":"hsa-miR-34a-5p","log2fc":-2.2,"key_targets_derepressed":["BCL2","CDK6","c-MYC"],"primary_pathway_impact":"TP53 R248W impairs p53-driven miR-34a transcription; BCL2 derepression = apoptosis resistance — double hit","therapeutic_implication":"BCL2 overexpression targetable with venetoclax (investigational TNBC); miR-34a loss confirms complete p53/apoptosis failure"},
                        {"mirna_id":"hsa-miR-205-5p","log2fc":-3.1,"key_targets_derepressed":["ZEB1","VEGFA","HER3"],"primary_pathway_impact":"Loss promotes EMT (ZEB1), angiogenesis (VEGFA), and HER3-mediated signalling","therapeutic_implication":"VEGFA upregulation supports anti-angiogenic agents at progression; HER3 upregulation may contribute to targeted therapy resistance"},
                    ],
                    "mirna_pathway_map": {
                        "PI3K_AKT_hyperactivation": {"drivers":["miR-21 ↑ suppresses PTEN mRNA","miR-221 ↑ activates AKT"],"evidence_strength":"Strong","therapeutic_target":"AKT inhibitors (ipatasertib, capivasertib) — clinical trial"},
                        "EMT_activation": {"drivers":["miR-200c ↓ derepresses ZEB1/ZEB2","miR-205 ↓ derepresses ZEB1/VEGFA"],"evidence_strength":"Strong","therapeutic_target":"Aggressive systemic treatment; anti-angiogenic in metastatic setting"},
                        "DNA_repair_compounding": {"drivers":["miR-182 ↑ suppresses BRCA1 3'UTR"],"evidence_strength":"Moderate","therapeutic_target":"PARP inhibitors + carboplatin (additional layer of BRCA1 suppression)"},
                        "immune_axis": {"drivers":["miR-155 ↑ drives PD-L1 via NF-kB"],"evidence_strength":"Moderate","therapeutic_target":"Pembrolizumab — mechanistic validation beyond CPS score"},
                    },
                    "liquid_biopsy_monitoring_plan": {
                        "biomarkers": ["hsa-miR-21-5p","hsa-miR-200c-3p","hsa-miR-155-5p","hsa-miR-10b-5p"],
                        "platform": "Digital droplet PCR (ddPCR) plasma",
                        "timepoints": ["Baseline","After cycle 4 NAC","Post-surgery","Every 3 months follow-up"],
                        "clinical_utility": "Rising miR-21 or falling miR-200c signals early recurrence or treatment resistance before imaging evidence",
                    },
                },
                "lncrna_analysis": {
                    "top_oncogenic_lncrnas": [
                        {"gene_name":"HOTAIR","log2fc":5.1,"mechanism":"Recruits PRC2/EZH2 complex → H3K27me3 silencing of tumour suppressors including BRCA1 promoter region; drives genome-wide epigenetic reprogramming","clinical_impact":"5-fold overexpression predicts LN metastasis (N1 confirmed) and poor 5-yr OS in TNBC; HOTAIR indirectly silences BRCA1 promoter adding a 4th layer to HR deficiency","therapeutic_implication":"EZH2 inhibitors (tazemetostat, NCT04390503) may restore silenced tumour suppressors; HOTAIR is a cancer epigenetics target"},
                        {"gene_name":"MALAT1","log2fc":3.8,"mechanism":"Regulates alternative splicing by SR protein sequestration; promotes cell cycle G2/M; activates VEGF pathway under hypoxia in rapidly growing tumours","clinical_impact":"Correlates with LVI (present), N1 disease, Ki-67 >60% — all features present in our patient","therapeutic_implication":"Anti-angiogenic combination rationale at progression; MALAT1 ASO therapeutics in preclinical TNBC models"},
                        {"gene_name":"H19","log2fc":3.2,"mechanism":"ceRNA sponge for let-7 miRNA family — sequesters let-7 preventing it from suppressing KRAS/c-MYC/HMGA2; encodes miR-675 which suppresses RB1","clinical_impact":"H19 overexpression amplifies the let-7 downregulation already seen in miRNA profile — compound oncogenic loop derepressing KRAS and c-MYC simultaneously","therapeutic_implication":"Liquid biopsy serum biomarker candidate; BET inhibitors may address H19/MYC axis"},
                        {"gene_name":"PVT1","log2fc":2.4,"mechanism":"Stabilises MYC protein by blocking ubiquitin-mediated degradation; co-amplified with MYC at 8q24 locus in TNBC; activates AKT signalling","clinical_impact":"PVT1/MYC stabilisation contributes to Ki-67 85% extreme proliferation; resistance mechanism to PI3K inhibitors (MYC bypass)","therapeutic_implication":"BET bromodomain inhibitors (JQ1, OTX015) suppress MYC transcription; NCT02259114"},
                    ],
                    "top_tumour_suppressor_lncrnas_lost": [
                        {"gene_name":"MEG3","log2fc":-4.2,"mechanism":"p53 co-activator — directly contacts p53 to enhance CDKN1A, BAX, PUMA transcription; silenced by promoter hypermethylation; anti-angiogenic (suppresses VEGF)","clinical_impact":"MEG3 loss + TP53 R248W = COMPLETE functional p53 pathway inactivation. Zero apoptotic response to DNA damage — cells cannot arrest or repair.","therapeutic_implication":"Paradoxically enhances DNA-damaging agent sensitivity (cells cannot pause → damage accumulates → death); decitabine (demethylating) may restore MEG3"},
                        {"gene_name":"GUARDIN","log2fc":-2.6,"mechanism":"Scaffolds BRCA1 at DSBs; protects p53 mRNA from decay; sequesters miR-23a away from BRCA1 3'UTR","clinical_impact":"Loss creates triple genome instability: BRCA1 coding mutation + GUARDIN scaffolding loss + p53 mRNA destabilisation. Novel biomarker for extreme HR deficiency.","therapeutic_implication":"Novel predictive biomarker enriching for PARP inhibitor + platinum sensitivity; compounds gBRCA1 loss with a structural deficiency at DSB repair sites"},
                        {"gene_name":"GAS5","log2fc":-3.3,"mechanism":"GR decoy receptor preventing anti-apoptotic signalling; upregulates TRAIL death receptors; inhibits mTOR via ribosomal RNA interaction","clinical_impact":"Loss reduces TRAIL-mediated immune killing; mTOR hyperactivation (GAS5 loss + PTEN loss + PI3K dysregulation = triple mTOR activation)","therapeutic_implication":"Triple mTOR activation is strong rationale for mTOR inhibitor (everolimus) clinical trial at progression"},
                        {"gene_name":"PTENP1","log2fc":-2.1,"mechanism":"Functional pseudogene acting as ceRNA — sponges miR-21 and miR-214 away from PTEN 3'UTR, protecting PTEN mRNA expression","clinical_impact":"PTENP1 loss creates TRIPLE PTEN inactivation: (1) PTEN protein loss IHC + (2) miR-21 elevation suppresses PTEN mRNA + (3) PTENP1 no longer sponging miR-21","therapeutic_implication":"Strongest evidence for AKT inhibitor trial — 3 independent mechanisms all inactivating PTEN, maximally activating PI3K/AKT beyond what protein loss alone predicts"},
                    ],
                    "cerna_network_analysis": {
                        "H19_let7_axis": {"interaction":"H19 (↑ log2FC 3.2) sequesters let-7 miRNA family away from KRAS/c-MYC/HMGA2 mRNAs","compound_effect":"let-7 already downregulated (log2FC -2.4) AND H19 sponges any remaining let-7 — feed-forward loop","net_pathway_impact":"KRAS/c-MYC derepression — extreme proliferative drive contributing to Ki-67 85%","therapeutic_implication":"BET bromodomain inhibitors targeting MYC; BET inhibitor eligibility if tumour progresses"},
                        "PTENP1_miR21_PTEN_axis": {"interaction":"PTENP1 (↓ log2FC -2.1) normally sponges miR-21; loss frees miR-21 (↑ log2FC 4.2) to suppress PTEN mRNA","compound_effect":"Triple PTEN inactivation: protein loss (IHC) + miR-21 mRNA suppression + PTENP1 ceRNA loss","net_pathway_impact":"Maximal PI3K/AKT/mTOR activation — exceeds predictions from protein IHC alone","therapeutic_implication":"Ipatasertib (NCT03337724) or capivasertib (NCT04305496) trial enrollment — highest priority novel agent"},
                        "GUARDIN_BRCA1_axis": {"interaction":"GUARDIN (↓ log2FC -2.6) scaffolds BRCA1 nuclear foci at DSBs; sequesters miR-23a from BRCA1 3'UTR","compound_effect":"gBRCA1 coding mutation (functional loss) + GUARDIN scaffolding loss = compound HR failure at DSB sites","net_pathway_impact":"5-layer BRCA1/HR deficiency: coding mutation + miR-182 suppression + HOTAIR epigenetic silencing + GUARDIN scaffolding loss + HRD score 42","therapeutic_implication":"Unprecedented depth of BRCA1/HR deficiency validates maximum PARP inhibitor + platinum intensity"},
                    },
                    "epigenetic_drug_targets": [
                        {"target":"EZH2 (activated by HOTAIR)","drug":"Tazemetostat (Tazverik)","fda_status":"FDA approved EHE/FL; investigational TNBC","rationale":"HOTAIR log2FC 5.1 drives EZH2 hyperactivation silencing tumour suppressors including BRCA1 promoter","trial":"NCT04390503"},
                        {"target":"DNMT/methylation (MEG3 silencing)","drug":"Decitabine (5-aza-dC)","fda_status":"FDA approved MDS; investigational BC combination","rationale":"MEG3 silenced by promoter hypermethylation; decitabine may restore MEG3/p53 co-activation","trial":"Combination with PARP inhibitors under investigation"},
                        {"target":"BET bromodomain/MYC (PVT1, H19/let-7 axis)","drug":"OTX015 / JQ1","fda_status":"Investigational","rationale":"PVT1 stabilises MYC protein; H19/let-7 loss further derepresses MYC; BET inhibitors suppress MYC transcription","trial":"NCT02259114"},
                    ],
                },
                "high_penetrance_gene_analysis": {
                    "confirmed_pathogenic_variants": [
                        {"gene":"BRCA1","variant":"c.5266dupC (p.Gln1756fs)","penetrance":"High — 65-80% lifetime BC risk, 39-46% OC risk","syndrome":"Hereditary Breast and Ovarian Cancer (HBOC)","tier":"Tier I — FDA-approved therapy available","cascade_testing":"MANDATORY — 50% first-degree relative risk; urgent genetic counselling referral","approved_therapies":["Olaparib 300mg BID (OlympiAD, OlympiA) — FDA approved","Talazoparib 1mg/day (EMBRACA) — FDA approved"]},
                    ],
                    "vus_requiring_follow_up": [
                        {"gene":"RAD51C","variant":"c.404G>A (p.Arg135His)","current_classification":"VUS (SB1 + PS3 functional evidence — borderline)","penetrance_if_pathogenic":"Moderate-high — ovarian cancer risk; BRCA2-like HR deficiency","action_required":"Submit to SVI/ClinVar expert panel; order RAD51C functional HR activity assay; repeat classification in 24 months"},
                    ],
                    "negative_high_penetrance_genes": ["BRCA2","PALB2","ATM","CHEK2","RAD51D","NBN","BARD1","BRIP1","TP53 germline","CDH1","STK11","MLH1","MSH2","MSH6","PMS2","EPCAM"],
                    "hereditary_syndromes_excluded": ["Li-Fraumeni Syndrome","Cowden/PHTS (germline PTEN)","HDGC (CDH1)","Lynch Syndrome","Peutz-Jeghers (STK11)","Fanconi Anemia (biallelic BRCA1/2)"],
                    "genetic_counselling_actions": [
                        "URGENT: Refer to certified genetic counsellor within 2 weeks of diagnosis",
                        "Cascade testing: provide letters for all first-degree relatives for BRCA1 testing (50% carrier risk)",
                        "Discuss risk-reducing salpingo-oophorectomy (RRSO) after family completion — reduces OC risk from 39% to <1%",
                        "Discuss contralateral prophylactic mastectomy — reduces future contralateral BC risk from ~50% to <5%",
                        "Enrol in HBOC registry for long-term surveillance protocol (annual MRI, enhanced screening)",
                        "RAD51C VUS: schedule genetic re-review in 24 months; order functional HR assay",
                    ],
                },
                "integrated_pathway_convergence": {
                    "PI3K_AKT_mTOR_axis": {"contributors":["PTEN protein loss (IHC)","miR-21 ↑ suppresses PTEN mRNA (miRNA layer)","PTENP1 ↓ no longer sponges miR-21 (lncRNA ceRNA layer)","GAS5 ↓ removes mTOR inhibition (lncRNA layer)"],"combined_evidence_level":"Extreme — 4 independent layers all maximally activating PI3K/AKT/mTOR","therapeutic_recommendation":"AKT inhibitor (ipatasertib, capivasertib) clinical trial — highest priority novel agent","evidence_grade":"2B (investigational; IPATunity130, CAPItello-290)"},
                    "DNA_repair_deficiency_axis": {"contributors":["gBRCA1 c.5266dupC coding loss (Tier I)","HRD score 42 (genomic scar)","miR-182 ↑ suppresses BRCA1 3'UTR (miRNA layer)","HOTAIR ↑ silences BRCA1 promoter via EZH2/H3K27me3 (lncRNA epigenetic)","GUARDIN ↓ loses BRCA1 DSB scaffolding (lncRNA structural)"],"combined_evidence_level":"Extreme — 5 independent molecular layers all impairing BRCA1/HR function","therapeutic_recommendation":"Olaparib (OlympiAD/OlympiA) + carboplatin are maximally supported — BRCA1 function impaired at 5 distinct levels","evidence_grade":"1A (olaparib); 2A (miRNA/lncRNA supporting evidence)"},
                    "p53_apoptosis_axis": {"contributors":["TP53 R248W somatic gain-of-function (Tier II)","MEG3 ↓ removes p53 co-activator (lncRNA layer)","miR-34a ↓ derepresses BCL2/CDK6 (miRNA layer — p53 target)"],"combined_evidence_level":"High — 3 layers creating complete p53/apoptosis pathway inactivation","therapeutic_recommendation":"BCL2 inhibitor (venetoclax) investigation warranted; complete p53 failure paradoxically enhances DNA-damaging agent sensitivity","evidence_grade":"2B (venetoclax in TNBC investigational)"},
                    "EMT_metastasis_axis": {"contributors":["miR-200c ↓ derepresses ZEB1/ZEB2 (miRNA layer)","miR-205 ↓ derepresses ZEB1/VEGFA (miRNA layer)","MALAT1 ↑ drives splicing dysregulation and invasion (lncRNA)","HOTAIR ↑ activates EMT transcriptome (lncRNA)"],"combined_evidence_level":"High — 4 layers driving active EMT programme","therapeutic_recommendation":"Active EMT validates aggressive KEYNOTE-522 neoadjuvant; anti-angiogenic agents at metastatic progression (VEGFA derepression)","evidence_grade":"2A (KEYNOTE-522 efficacy in high-EMT TNBC)"},
                    "immune_checkpoint_axis": {"contributors":["PD-L1 CPS 18 (protein)","miR-155 ↑ drives PD-L1 via NF-kB (miRNA mechanism)","TMB 18.4 mut/Mb High (neoantigen load)","TILs 35% (intermediate immune infiltration)"],"combined_evidence_level":"Strong — 4 biomarkers across protein, miRNA, and genomic layers validating immunotherapy response","therapeutic_recommendation":"Pembrolizumab (KEYNOTE-522) validated at protein, miRNA-mechanistic, and genomic levels simultaneously","evidence_grade":"1A (KEYNOTE-522)"},
                },
                "clinical_trial_eligibility_based_on_epigenomics": [
                    {"trial_rationale":"Triple PTEN inactivation (PTEN IHC + miR-21 + PTENP1 ceRNA loss)","target":"AKT1/2/3","drug":"Ipatasertib + paclitaxel","nct_id":"NCT03337724 (IPATunity130)","eligibility_match":"High"},
                    {"trial_rationale":"HOTAIR-driven EZH2 hyperactivation; epigenetic tumour suppressor silencing","target":"EZH2","drug":"Tazemetostat","nct_id":"NCT04390503","eligibility_match":"Moderate — EZH2 IHC confirmation recommended"},
                    {"trial_rationale":"BCL2 overexpression from miR-34a loss + TP53 R248W compound apoptosis failure","target":"BCL2","drug":"Venetoclax + chemotherapy","nct_id":"NCT03900429","eligibility_match":"Moderate — BCL2 IHC on surgical specimen needed"},
                    {"trial_rationale":"RAD51C VUS with functional HR impairment suggesting BRCA2-like sensitivity","target":"PARP1/2","drug":"Olaparib or rucaparib (BRCA-like basket)","nct_id":"NCT02401347","eligibility_match":"Moderate — requires RAD51C functional assay confirmation"},
                ],
                "novel_biomarker_panel_recommendations": {
                    "liquid_biopsy_panel": {"miRNA_markers":["hsa-miR-21-5p","hsa-miR-200c-3p","hsa-miR-155-5p","hsa-miR-10b-5p"],"platform":"ddPCR plasma + exosome sequencing","clinical_utility":"Treatment response monitoring; early recurrence detection"},
                    "tissue_biomarkers_for_surgical_specimen": ["EZH2 IHC (HOTAIR/PRC2 activity)","BCL2 IHC (miR-34a loss)","MYC FISH (PVT1/8q24 co-amplification)","H3K27me3 IHC (epigenetic silencing marker)","PTEN IHC re-confirmation"],
                },
                "epigenomic_confidence_score": 0.92,
                "key_epigenomic_insights": "The integrated miRNA + lncRNA + HPG analysis reveals extreme genomic instability driven by 5-layer BRCA1/HR deficiency and 4-layer PI3K/AKT hyperactivation. These epigenomic findings independently validate and mechanistically explain the treatment plan at every level: KEYNOTE-522 neoadjuvant (miR-155/PD-L1 axis + immune activation), olaparib (5-layer HR deficiency), carboplatin (HRD+ compounded by miR-182/HOTAIR), and support novel clinical trial enrollment (ipatasertib for triple PTEN inactivation; tazemetostat for HOTAIR/EZH2 axis). RAD51C VUS and liquid biopsy monitoring are actionable near-term recommendations.",
            },
            "citations": [],
            "confidence": 0.92,
            "requires_human": False,
            "token_usage": {"agent":"EpigenomicBiomarkerAgent","calls":2,"total_input":7200,"total_output":2400,"total_tokens":9600,"total_cost_usd":0.01536},
        },
        "ClinicalDataAgent": {
            "content": {
                "clinical_summary": {
                    "tnbc_molecular_subtype": "BL1",
                    "molecular_subtype_rationale": "High DDR gene expression consistent with BL1 per Lehmann 2016.",
                    "stage_description": "Stage IIB (T2N1M0) — locally advanced with nodal involvement",
                    "tumor_characteristics": {"size_cm":3.2,"grade":"Grade 3","lymphovascular_invasion":True,"tils_level":"Intermediate 10-60%","immune_phenotype":"Inflamed"},
                },
                "risk_stratification": {
                    "overall_risk": "High",
                    "recurrence_risk_5yr": "35-45%",
                    "risk_factors": ["Stage IIB (T2N1)", "gBRCA1 pathogenic mutation","Grade 3, Ki-67 85%","Lymphovascular invasion","PTEN loss"],
                },
                "eligibility_assessment": {
                    "neoadjuvant_eligible": True,"immunotherapy_eligible": True,
                    "parp_inhibitor_eligible": True,"surgical_candidate": True,
                    "radiation_candidate": True,"clinical_trial_criteria": {"eligible": True},
                },
                "biomarker_profile": {
                    "actionable_biomarkers": [
                        {"biomarker":"PD-L1 CPS","value":"18","therapeutic_implication":"Pembrolizumab eligible (KEYNOTE-522)"},
                        {"biomarker":"BRCA1 germline","value":"Pathogenic c.5266dupC","therapeutic_implication":"Olaparib/Talazoparib eligible (OlympiAD, OlympiA)"},
                        {"biomarker":"HRD Score","value":"42 (Positive)","therapeutic_implication":"Enhanced platinum + PARP benefit"},
                    ]
                },
                "treatment_intent": "Curative",
                "clinical_urgency": "Routine",
                "flags_for_tumor_board": [
                    "gBRCA1 germline: genetic counselling + cascade family testing mandatory",
                    "Discuss contralateral prophylactic mastectomy",
                    "Fertility counselling: premenopausal, gonadotoxic regimen",
                ],
                "confidence_score": 0.92,
            },
            "citations": [], "confidence": 0.92, "requires_human": False,
            "token_usage": {"agent":"ClinicalDataAgent","calls":2,"total_input":4767,"total_output":1561,"total_tokens":6328,"total_cost_usd":0.00908},
        },
        "GenomicsAgent": {
            "content": {
                "genomic_summary": {"total_variants_identified":4,"clinically_actionable_variants":3,
                    "germline_pathogenic":["BRCA1 c.5266dupC"],"somatic_pathogenic":["TP53 R248W","PTEN loss"]},
                "pathway_analysis": {
                    "dna_damage_repair": {"status":"Deficient","hrd_score":42,"hrd_classification":"HRD-Positive",
                        "therapeutic_implication":"PARP inhibitor + carboplatin combination expected to provide superior benefit."},
                    "immune_evasion": {"pdl1_cps":18,"tmb_classification":"High","msi_status":"MSS","tils_percent":35,
                        "immunotherapy_prediction":"Likely responsive"},
                },
                "therapeutic_targets": [
                    {"target":"PARP1/2","rationale":"gBRCA1 pathogenic mutation → HRD","drugs":["Olaparib","Talazoparib"],"eligibility":"Confirmed eligible","evidence_grade":"1A","trial_references":["OlympiAD","OlympiA","EMBRACA"]},
                    {"target":"PD-1","rationale":"PD-L1 CPS 18, High TMB, BL1 subtype","drugs":["Pembrolizumab"],"eligibility":"Confirmed eligible","evidence_grade":"1A","trial_references":["KEYNOTE-522"]},
                    {"target":"TROP-2","rationale":">85% TNBC expresses TROP-2","drugs":["Sacituzumab govitecan"],"eligibility":"Confirm TROP-2 IHC","evidence_grade":"1A","trial_references":["ASCENT"]},
                ],
                "germline_counseling": {"genetic_counseling_recommended":True,"cascade_testing_recommendations":"All first-degree female relatives should undergo BRCA1/2 testing."},
                "genomic_confidence_score": 0.94,
            },
            "citations": [], "confidence": 0.94, "requires_human": False,
            "token_usage": {"agent":"GenomicsAgent","calls":2,"total_input":5207,"total_output":1773,"total_tokens":6980,"total_cost_usd":0.01125},
        },
        "LiteratureRAGAgent": {
            "content": {
                "evidence_synthesis": {"total_relevant_trials":8,"level_1a_trials":["KEYNOTE-522","ASCENT","OlympiAD","EMBRACA","CREATE-X","OlympiA"]},
                "treatment_evidence_by_modality": {
                    "neoadjuvant_chemotherapy_immunotherapy": {"best_evidence":"KEYNOTE-522 (pCR 64.8%, EFS HR=0.63)","key_trials":["KEYNOTE-522","NeoPACT"],"recommended_regimen":"Pembrolizumab + paclitaxel/carboplatin → pembrolizumab + AC","evidence_grade":"1A"},
                    "parp_inhibition": {"best_evidence":"OlympiAD (PFS HR=0.58) + OlympiA (iDFS HR=0.58)","key_trials":["OlympiAD","EMBRACA","OlympiA"],"evidence_grade":"1A","biomarker_dependency":"gBRCA1/2 pathogenic variant"},
                    "adc_therapy": {"best_evidence":"ASCENT (OS HR=0.48)","key_trials":["ASCENT"],"evidence_grade":"1A"},
                    "adjuvant_therapy": {"best_evidence":"CREATE-X (TNBC OS HR=0.52)","key_trials":["CREATE-X"],"evidence_grade":"1A"},
                },
                "clinical_trials_recommended": [
                    {"trial_name":"KEYNOTE-904","nct_id":"NCT04967456","intervention":"SG ± pembrolizumab in mTNBC","eligibility_match":"High","phase":"Phase III","rationale":"Biomarker-rich, treatment-naïve"},
                    {"trial_name":"TROPION-Breast02","nct_id":"NCT05374512","intervention":"Dato-DXd vs chemotherapy","eligibility_match":"High","phase":"Phase III","rationale":"TROP-2 targeted, mTNBC"},
                ],
                "literature_confidence_score": 0.90,
                "key_evidence_summary": "All primary recommendations supported by Phase III Level 1A RCT evidence (KEYNOTE-522, OlympiAD, OlympiA, CREATE-X, ASCENT).",
            },
            "citations": [], "confidence": 0.90, "requires_human": False,
            "token_usage": {"agent":"LiteratureRAGAgent","calls":2,"total_input":5830,"total_output":1990,"total_tokens":7820,"total_cost_usd":0.01262},
        },
        "SurgicalPlanningAgent": {
            "content": {
                "surgical_plan": {
                    "recommended_surgery": "Lumpectomy preferred if post-NAC response permits; modified radical mastectomy if BCS criteria not met",
                    "surgery_type": "BCS (preferred) or Mastectomy",
                    "timing": "3-4 weeks after final neoadjuvant cycle",
                    "rationale": "Patient prefers breast conservation; downstaging with NAC expected.",
                    "lymph_node_management": {"approach":"SLNB with dual-dye technique (≥3 nodes per ACOSOG Z1071)","alnd_indication":"If SLNB inadequate or persistent nodal disease"},
                    "brca_carrier_considerations": {"contralateral_prophylactic_mastectomy":"Discuss: lifetime contralateral BC risk ~50-70%","oophorectomy_discussion":"RRSO after family completion","genetic_counseling_required":True},
                    "post_surgical_pathology": {"required_assessments":["pCR (ypT0/is ypN0)","RCB scoring","TILs on residual tumour","TROP-2 IHC","Final receptor status"]},
                    "surgical_confidence_score": 0.88,
                    "tumor_board_discussion_points": ["BCS vs mastectomy: final decision post-NAC MRI","Contralateral prophylactic mastectomy discussion","Reconstruction timing if PMRT planned"],
                }
            },
            "citations": [], "confidence": 0.88, "requires_human": True,
            "token_usage": {"agent":"SurgicalPlanningAgent","calls":1,"total_input":2100,"total_output":850,"total_tokens":2950,"total_cost_usd":0.00508},
        },
        "RadiologyAgent": {
            "content": {
                "radiation_indication": {"rt_recommended":True,"indication":"Post-lumpectomy WBI mandatory (ASTRO/NCCN Cat 1); Post-mastectomy PMRT for T2N1","evidence_grade":"1A"},
                "radiation_plan": {
                    "scenario_A_post_lumpectomy": {
                        "treatment": "Whole Breast Irradiation + Tumour Bed Boost + Regional Nodal RT",
                        "whole_breast": {"dose":"40 Gy","fractions":"15 fractions (3 weeks)","technique":"IMRT/VMAT with DIBH","schedule":"START B hypofractionated"},
                        "boost": {"indication":"TNBC Grade 3, Ki-67 85%, LVI","dose":"10-16 Gy","fractions":"5-8 fractions","technique":"Electron/photon boost"},
                    },
                    "scenario_B_post_mastectomy": {
                        "treatment": "PMRT + Regional Nodal Irradiation",
                        "chest_wall": {"dose":"45-50.4 Gy","fractions":"25-28 fractions","technique":"Electrons with bolus"},
                    },
                    "recommended_scenario": "Depends on surgical approach — see surgical plan",
                },
                "radiation_confidence_score": 0.90,
            },
            "citations": [], "confidence": 0.90, "requires_human": True,
            "token_usage": {"agent":"RadiologyAgent","calls":1,"total_input":2300,"total_output":910,"total_tokens":3210,"total_cost_usd":0.00548},
        },
        "DrugDiscoveryAgent": {
            "content": {
                "personalized_drug_priority_ranking": [
                    {"rank":1,"drug":"Pembrolizumab (KEYNOTE-522 neoadjuvant)","rationale":"Stage IIB, PD-L1 CPS 18 — NCCN Category 1"},
                    {"rank":2,"drug":"Olaparib (OlympiA adjuvant/maintenance)","rationale":"gBRCA1 pathogenic mutation — NCCN Category 1"},
                    {"rank":3,"drug":"Capecitabine (CREATE-X, if residual disease)","rationale":"Standard-of-care for TNBC residual disease — NCCN Category 1"},
                    {"rank":4,"drug":"Sacituzumab govitecan (ASCENT, if progression)","rationale":"mTNBC ≥2 prior lines, TROP-2 targeted — NCCN Category 1"},
                ],
                "synthetic_lethality_analysis": {
                    "brca_parp_synthetic_lethality": {"applicable":True,"mechanism":"BRCA1 loss → impaired HR → PARP-dependent repair → PARP inhibition = synthetic lethality","combination_potential":"PARP + pembrolizumab (TOPACIO): cGAS-STING immune priming from dsDNA release"},
                },
                "drug_drug_interaction_analysis": {
                    "planned_regimen": "Pembrolizumab + Paclitaxel/Carboplatin → AC → Olaparib maintenance",
                    "critical_interactions": [{"drugs":"Olaparib + strong CYP3A4 inhibitors","severity":"Major","management":"Reduce olaparib to 150mg BID; avoid strong inhibitors"}],
                    "safe_combinations": ["Pembrolizumab + Paclitaxel","Carboplatin + Pembrolizumab"],
                },
                "novel_approach_recommendations": [
                    {"approach":"Olaparib adjuvant (OlympiA)","rationale":"gBRCA1 mutation + high-risk — 42% reduction in distant recurrence","evidence_grade":"1A","recommendation_strength":"Strong"},
                ],
                "drug_discovery_confidence_score": 0.89,
            },
            "citations": [], "confidence": 0.89, "requires_human": False,
            "token_usage": {"agent":"DrugDiscoveryAgent","calls":2,"total_input":5000,"total_output":1730,"total_tokens":6730,"total_cost_usd":0.01085},
        },
        "TreatmentPlanningAgent": {
            "content": {
                "treatment_intent": "Curative",
                "plan_rationale": "Stage IIB gBRCA1-mutated PD-L1+ TNBC (BL1). KEYNOTE-522 neoadjuvant + OlympiA/CREATE-X adjuvant per NCCN 2024 Category 1.",
                "treatment_sequence": {
                    "phase_1_neoadjuvant": {
                        "duration": "24 weeks",
                        "regimen": {
                            "name": "Pembrolizumab + Paclitaxel/Carboplatin (12 wks) → Pembrolizumab + AC (4 cycles)",
                            "drugs": [
                                {"drug":"Pembrolizumab","dose":"200mg IV","schedule":"Q3W","duration":"8 cycles total"},
                                {"drug":"Paclitaxel","dose":"80mg/m² IV","schedule":"Weekly × 12","duration":"12 weeks"},
                                {"drug":"Carboplatin","dose":"AUC 5 IV","schedule":"Q3W × 4","duration":"12 weeks"},
                                {"drug":"Doxorubicin","dose":"60mg/m² IV","schedule":"Q3W × 4","duration":"12 weeks"},
                                {"drug":"Cyclophosphamide","dose":"600mg/m² IV","schedule":"Q3W × 4","duration":"12 weeks"},
                            ],
                            "evidence_grade": "1A",
                            "trial_reference": "KEYNOTE-522",
                            "rationale": "PD-L1 CPS 18, Stage IIB TNBC, treatment-naïve, gBRCA1. pCR 64.8% vs 51.2%; EFS HR=0.63.",
                        },
                        "response_assessment": "MRI at week 12; PET-CT if clinical concern.",
                    },
                    "phase_2_surgery": {
                        "procedure": "Lumpectomy preferred if post-NAC response permits; modified radical mastectomy if BCS criteria not met",
                        "timing": "3-4 weeks after final neoadjuvant cycle",
                        "pathologic_response_assessment": "pCR (ypT0/is ypN0) + RCB scoring + TROP-2 IHC mandatory",
                    },
                    "phase_3_adjuvant_radiation": {
                        "indication": "Post-lumpectomy WBI mandatory; PMRT for T2N1 per MDT",
                        "regimen": {"name":"WBI 40 Gy/15fx + boost 10-16 Gy (START B)","dose":"40 Gy + 10-16 Gy","fractions":"15 + 5-8","evidence_grade":"1A"},
                    },
                    "phase_4_adjuvant_systemic": {
                        "if_pcr_achieved": {"regimen":"Continue pembrolizumab to 17 total cycles (KEYNOTE-522)","evidence_grade":"1A"},
                        "if_residual_disease": {
                            "regimen": "Capecitabine (CREATE-X) × 8 cycles + Olaparib (OlympiA) × 12 months",
                            "drugs": [
                                {"drug":"Capecitabine","dose":"1250mg/m² BID","schedule":"D1-14 Q3W","duration":"8 cycles"},
                                {"drug":"Olaparib","dose":"300mg BID","schedule":"Continuous","duration":"12 months"},
                            ],
                            "evidence_grade": "1A",
                            "trials": ["CREATE-X (Masuda et al. NEJM 2017)","OlympiA (Tutt et al. NEJM 2021)"],
                        },
                    },
                    "phase_5_maintenance": {
                        "parp_inhibitor_maintenance": {
                            "drug":"Olaparib","dose":"300mg BID",
                            "indication":"gBRCA1 germline pathogenic mutation","duration":"12 months (OlympiA protocol)","evidence_grade":"1A",
                            "monitoring":["CBC Q4W","Renal function Q3M","MDS/AML risk counselling annual"],
                        }
                    },
                },
                "human_review_flags": [
                    "gBRCA1 germline: genetic counselling mandatory before olaparib initiation",
                    "Dual residual disease path (capecitabine + olaparib): tumour board consensus required",
                    "Fertility counselling: premenopausal patient on gonadotoxic regimen",
                ],
                "requires_human_approval": True,
                "plan_confidence_score": 0.91,
                "overall_plan_summary": "Curative-intent plan for Stage IIB gBRCA1-mutated PD-L1+ TNBC (BL1). KEYNOTE-522 neoadjuvant → surgery → RT → pembrolizumab adjuvant (if pCR) or capecitabine + olaparib (if residual) → olaparib 12-month maintenance. All NCCN Category 1.",
            },
            "citations": [], "confidence": 0.91, "requires_human": True,
            "token_usage": {"agent":"TreatmentPlanningAgent","calls":2,"total_input":7000,"total_output":2670,"total_tokens":9670,"total_cost_usd":0.01628},
        },
        "CitationEvidenceAgent": {
            "content": {
                "evidence_compilation": {"total_citations":8,"grade_1a_citations":6,"grade_2a_citations":2,"overall_evidence_strength":"Strong"},
                "evidence_quality_assessment": {"overall_grade":"High — majority Grade 1A Phase III RCT evidence","proportion_1a_evidence":"75%","gaps_identified":["Optimal sequencing of olaparib + capecitabine not RCT-established"]},
                "numbered_citation_list": [],
                "evidence_synthesis_conclusion": "All primary recommendations align with NCCN 2024 Category 1 and ESMO 2024 Grade A guidelines for Stage IIB gBRCA1-mutated PD-L1+ TNBC.",
                "citation_confidence_score": 0.95,
            },
            "citations": [], "confidence": 0.95, "requires_human": False,
            "token_usage": {"agent":"CitationEvidenceAgent","calls":1,"total_input":3100,"total_output":1280,"total_tokens":4380,"total_cost_usd":0.00760},
        },
        "ReflectionAgent": {
            "content": {
                "reflection_summary": {
                    "rounds_completed":3,"overall_quality_score":0.91,"quality_assessment":"Excellent",
                    "total_issues_identified":2,"total_corrections_applied":2,
                },
                "all_issues_found": [
                    "Clarified olaparib context: adjuvant/maintenance in early gBRCA1 per OlympiA (not metastatic)",
                    "Added comprehensive cardiac monitoring covering anthracycline + pembrolizumab phases",
                ],
                "all_corrections_made": [
                    "Olaparib role confirmed as adjuvant maintenance (OlympiA protocol) for early BC",
                    "Cardiac echo timeline expanded: baseline, after AC, 12 months, annual × 5",
                ],
                "final_recommendation": "APPROVED FOR HUMAN REVIEW",
                "mandatory_human_review_items": [
                    "Confirm gBRCA1 via CLIA-certified laboratory before olaparib initiation",
                    "MDT tumour board: BCS vs mastectomy decision post-NAC MRI",
                    "Radiation oncology consultation: cardiac dose constraints (DIBH, left-sided)",
                    "Fertility counselling: premenopausal, gonadotoxic regimen",
                    "Genetic counselling: cascade family testing for all first-degree relatives",
                ],
                "overall_quality_score": 0.91,
                "_reflection_agent_complete": True,
            },
            "citations": [], "confidence": 0.91, "requires_human": True,
            "token_usage": {"agent":"ReflectionAgent","calls":3,"total_input":9900,"total_output":2960,"total_tokens":12860,"total_cost_usd":0.01975},
        },
    }

    # ── Generate report ────────────────────────────────────────────────────────
    rg = ReportGenerator()
    report_path = rg.generate(
        patient        = patient,
        context        = demo_context,
        hitl_decisions = {"total_decisions":0,"approved":0,"rejected":0,"decisions":[]},
        token_tracker  = tracker,
        output_dir     = output_dir,
    )

    # Print final token dashboard
    tracker.print_final_report()

    # Save token JSON
    tok_path = output_dir / f"token_report_demo_{patient.patient_id}.json"
    tracker.save_json(str(tok_path))

    console.print(f"\n[bold green]Demo complete[/bold green]")
    console.print(f"[bold]Report :[/bold] {report_path}")
    console.print(f"[bold]Tokens :[/bold] {tok_path}")
    console.print(
        f"\n[dim]Total tokens: {tracker.total_tokens:,} | "
        f"Estimated cost: ${tracker.total_cost_usd:.5f} USD | "
        f"Model: {MODEL_NAME}[/dim]\n"
    )


# ─── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.token_info:
        show_token_info()
        sys.exit(0)
    elif args.demo:
        run_demo()
    elif args.mcp_server:
        run_mcp_server()
    else:
        run_pipeline(args)


if __name__ == "__main__":
    main()

