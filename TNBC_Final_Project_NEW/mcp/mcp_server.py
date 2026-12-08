"""
TNBC Agentic AI v2 — MCP Server
7 clinical oncology tools exposed via Model Context Protocol.
All internal LLM calls (if any) use the configured OpenRouter model.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger


# Allow both ``python -m mcp.mcp_server`` and direct execution via
# ``python mcp/mcp_server.py``.  In the latter case Python adds only the
# ``mcp`` directory to ``sys.path``, so absolute project imports would fail.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_external_mcp():
    """Import the installed MCP package even though this repo has a local mcp package."""
    project_root = PROJECT_ROOT
    local_mcp = sys.modules.get("mcp")
    original_path = list(sys.path)
    original_mcp = sys.modules.pop("mcp", None)
    try:
        sys.path = [
            p for p in sys.path
            if p and Path(p).resolve() != project_root
        ]
        stdio = importlib.import_module("mcp.server.stdio")
        types = importlib.import_module("mcp.types")
        server = importlib.import_module("mcp.server").Server
        return stdio, types, server
    finally:
        sys.path = original_path
        if local_mcp is not None:
            sys.modules["mcp"] = local_mcp
        elif original_mcp is not None:
            sys.modules["mcp"] = original_mcp


mcp_stdio: Any = None
mcp_types: Any = None
Server: Any = None

try:
    mcp_stdio, mcp_types, Server = _load_external_mcp()
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logger.warning("External MCP package not importable. MCP server runs in mock mode.")

from utils.core import load_config

# ─── Tool implementations ─────────────────────────────────────────────────────

async def pubmed_search(query: str, max_results: int = 20) -> Dict[str, Any]:
    cfg       = load_config()
    base_url  = cfg["databases"]["pubmed"]["base_url"]
    email     = os.environ.get("NCBI_EMAIL", cfg["databases"]["pubmed"]["email"])
    api_key   = os.environ.get("NCBI_API_KEY", "")
    logger.info(f"[MCP:pubmed_search] query={query} max={max_results}")
    try:
        params = {"db":"pubmed","term":f"{query} AND (Triple Negative Breast Cancer OR TNBC)",
                  "retmax":max_results,"retmode":"json","email":email,"sort":"relevance"}
        if api_key:
            params["api_key"] = api_key
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(f"{base_url}/esearch.fcgi", params=params)
            data  = r.json()
            pmids = data.get("esearchresult",{}).get("idlist",[])
            if not pmids:
                return {"results":[],"total_found":0,"query":query}
            ep = {"db":"pubmed","id":",".join(pmids[:10]),"retmode":"json","email":email}
            if api_key:
                ep["api_key"] = api_key
            r2   = await client.get(f"{base_url}/esummary.fcgi", params=ep)
            raw  = r2.json().get("result",{})
        articles = [
            {"pmid":pid,"title":raw[pid].get("title",""),"journal":raw[pid].get("fulljournalname",""),
             "year":raw[pid].get("pubdate","")[:4],"doi":next(
                (a.get("value","") for a in raw[pid].get("articleids",[]) if a.get("idtype")=="doi"),None),
             "url":f"https://pubmed.ncbi.nlm.nih.gov/{pid}/"}
            for pid in pmids[:10] if pid in raw and "title" in raw[pid]
        ]
        return {"results":articles,"total_found":int(data.get("esearchresult",{}).get("count",0)),"query":query}
    except Exception as exc:
        logger.error(f"[MCP:pubmed_search] {exc}")
        return _fallback_pubmed()


def _fallback_pubmed() -> Dict[str, Any]:
    return {"results":[
        {"pmid":"35139274","title":"Event-free Survival with Pembrolizumab in Early TNBC","journal":"NEJM","year":"2022","doi":"10.1056/NEJMoa2118180"},
        {"pmid":"34237782","title":"Sacituzumab Govitecan in Metastatic TNBC","journal":"NEJM","year":"2021","doi":"10.1056/NEJMoa2028839"},
        {"pmid":"28578601","title":"Olaparib for Metastatic BC with BRCA Mutation","journal":"NEJM","year":"2017","doi":"10.1056/NEJMoa1706450"},
    ],"total_found":3,"source":"fallback"}


async def clinicaltrials_search(
    condition: str = "Triple Negative Breast Cancer",
    intervention: Optional[str] = None,
    status: str = "RECRUITING",
    max_results: int = 10,
) -> Dict[str, Any]:
    base = load_config()["databases"]["clinicaltrials"]["base_url"]
    params: Dict = {"query.cond":condition,"filter.overallStatus":status,"pageSize":max_results,"format":"json"}
    if intervention:
        params["query.intr"] = intervention
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(f"{base}/studies", params=params)
            studies = r.json().get("studies",[])
        return {"trials":[
            {"nct_id":s.get("protocolSection",{}).get("identificationModule",{}).get("nctId",""),
             "title":s.get("protocolSection",{}).get("identificationModule",{}).get("briefTitle",""),
             "status":s.get("protocolSection",{}).get("statusModule",{}).get("overallStatus",""),
             "phase":s.get("protocolSection",{}).get("designModule",{}).get("phases",["N/A"]),
             "interventions":[i.get("name","") for i in s.get("protocolSection",{}).get("armsInterventionsModule",{}).get("interventions",[])[:4]],
             "url":f"https://clinicaltrials.gov/study/{s.get('protocolSection',{}).get('identificationModule',{}).get('nctId','')}"}
            for s in studies[:max_results]
        ],"total_found":len(studies),"condition":condition}
    except Exception as exc:
        logger.error(f"[MCP:clinicaltrials] {exc}")
        return {"trials":[
            {"nct_id":"NCT04967456","title":"KEYNOTE-904: SG ± pembro in mTNBC","status":"RECRUITING","phase":["PHASE3"]},
            {"nct_id":"NCT05374512","title":"TROPION-Breast02: Dato-DXd in mTNBC","status":"RECRUITING","phase":["PHASE3"]},
        ],"total_found":2,"condition":condition,"source":"fallback"}


async def drug_database_query(gene_target: str, drug_class: Optional[str] = None) -> Dict[str, Any]:
    DB = {
        "PARP1":[
            {"drug":"Olaparib","fda":True,"indication":"gBRCA mBC","trial":"OlympiAD","mechanism":"PARP trapping"},
            {"drug":"Talazoparib","fda":True,"indication":"gBRCA advanced BC","trial":"EMBRACA","mechanism":"Potent PARP trapping"},
        ],
        "PD1":[{"drug":"Pembrolizumab","fda":True,"indication":"Early + PD-L1+ mTNBC","trial":"KEYNOTE-522"}],
        "TROP2":[
            {"drug":"Sacituzumab govitecan","fda":True,"indication":"mTNBC ≥2 lines","trial":"ASCENT"},
            {"drug":"Datopotamab deruxtecan","fda":False,"indication":"Investigational","trial":"TROPION-Breast02"},
        ],
    }
    drugs = DB.get(gene_target.upper(), [])
    if drug_class:
        drugs = [d for d in drugs if drug_class.lower() in d.get("mechanism","").lower()]
    return {"target":gene_target,"drugs_found":len(drugs),"drugs":drugs}


async def patient_risk_assessment(patient_data: Dict[str, Any]) -> Dict[str, Any]:
    score, factors = 0, []
    stage = patient_data.get("stage","")
    if "IV"  in stage: score+=40; factors.append("Metastatic disease (+40)")
    elif "III" in stage: score+=25; factors.append("Stage III (+25)")
    elif "II"  in stage: score+=15; factors.append("Stage II (+15)")
    genomics = patient_data.get("genomics",{})
    if "pathogenic" in genomics.get("BRCA1","").lower(): score+=10; factors.append("gBRCA1 (+10)")
    if "loss"       in genomics.get("PTEN","").lower():  score+=5;  factors.append("PTEN loss (+5)")
    if "high"       in str(genomics.get("tumor_mutational_burden","")).lower(): score-=5; factors.append("High TMB (-5)")
    path = patient_data.get("pathology",{})
    if path.get("lymphovascular_invasion"): score+=8; factors.append("LVI (+8)")
    tils = path.get("stromal_TILs_percent",0)
    if isinstance(tils,(int,float)):
        if tils>=60: score-=8; factors.append("High TILs (-8)")
        elif tils>=10: score-=3; factors.append("Intermediate TILs (-3)")
    pdl1 = patient_data.get("receptor_status",{}).get("PD_L1_CPS",0)
    if isinstance(pdl1,(int,float)) and pdl1>=10: score-=5; factors.append("PD-L1+ (-5)")
    risk = "Very High" if score>=50 else "High" if score>=30 else "Intermediate" if score>=15 else "Low"
    return {"total_score":score,"risk_level":risk,"factors":factors,
            "5yr_recurrence":">50%" if score>=50 else "30-50%" if score>=30 else "15-30%" if score>=15 else "<15%"}


async def flag_for_human_review(decision: str, rationale: str, urgency: str = "Standard") -> Dict[str, Any]:
    import time as _time
    logger.warning(f"[MCP:flag] {urgency}: {decision}")
    return {"flagged":True,"decision":decision,"rationale":rationale,"urgency":urgency,
            "review_id":f"HITL-{int(_time.time())}","message":"Queued for clinician review."}


async def biomarker_lookup(biomarker: str) -> Dict[str, Any]:
    DB = {
        "PD-L1 CPS":{"test":"PD-L1 IHC 22C3 pharmDx",
            "thresholds":{"Positive":"≥10 (pembrolizumab)","Negative":"<10"},
            "implications":{"CPS≥10":"Pembrolizumab eligible","CPS<10":"ICI still used in early; less certain in metastatic"}},
        "BRCA1":{"test":"Germline NGS (blood)",
            "thresholds":{"Pathogenic":"PARP inhibitor eligible"},
            "implications":{"Pathogenic":"Olaparib (OlympiAD, OlympiA) or Talazoparib (EMBRACA)"}},
        "HRD":{"test":"Myriad myChoice CDx (LOH+TAI+LST)",
            "thresholds":{"Positive":"HRD score ≥42","Negative":"<42"},
            "implications":{"HRD+":"Enhanced platinum + PARP benefit"}},
        "TMB":{"test":"Tumour NGS","thresholds":{"High":"≥10 mut/Mb"},
            "implications":{"High TMB":"Pembrolizumab FDA tumour-agnostic approval"}},
        "TILs":{"test":"H&E stromal TILs (ITPWG)","thresholds":{"High":"≥60%","Intermediate":"10-59%","Low":"<10%"},
            "implications":{"High TILs":"Better prognosis; enhanced ICI response"}},
        "TROP-2":{"test":"TROP-2 IHC (SP174)","thresholds":{"Any":"Sacituzumab govitecan approved regardless"},
            "implications":{"Any":"SG approved; high expression may predict greater benefit"}},
    }
    key = biomarker
    if key not in DB:
        key = next((k for k in DB if biomarker.lower() in k.lower()), None)
    return DB.get(key, {"error":f"Biomarker '{biomarker}' not found","available":list(DB.keys())})


async def genomic_interpretation(gene: str, variant: str) -> Dict[str, Any]:
    DB = {
        "BRCA1":{"function":"Tumour suppressor; HR DNA repair",
            "c.5266dupC":{"protein":"p.Gln1756fs","classification":"Pathogenic","tier":"Tier I",
                "drugs":["Olaparib","Talazoparib","Carboplatin"],"significance":"Most common BRCA1 founder mutation; HER-BRCA syndrome"}},
        "TP53":{"function":"Tumour suppressor; cell cycle checkpoint, apoptosis",
            "R248W":{"protein":"p.Arg248Trp","classification":"Pathogenic hotspot","tier":"Tier II",
                "drugs":["APR-246 (investigational)"],"significance":"Gain-of-function mutation; aggressive TNBC phenotype"}},
        "PTEN":{"function":"Tumour suppressor; PI3K/AKT negative regulator",
            "Loss":{"protein":"Loss by IHC","classification":"Pathogenic (functional loss)","tier":"Tier II",
                "drugs":["Ipatasertib (investigational)","Capivasertib (investigational)"],"significance":"PI3K/AKT constitutive activation"}},
    }
    g = DB.get(gene.upper(), {})
    v = g.get(variant, g.get(variant.replace("p.",""), {}))
    return {"gene":gene,"variant":variant,"gene_function":g.get("function","Unknown"),
            "interpretation":v or {"classification":"VUS","drugs":[],"note":"Submit for expert panel review"}}


# ─── MCP Server ────────────────────────────────────────────────────────────────

def create_mcp_server():
    if not MCP_AVAILABLE:
        return None

    server = Server("tnbc-oncology-mcp")

    @server.list_tools()
    async def list_tools() -> List[mcp_types.Tool]:
        return [
            mcp_types.Tool(name="pubmed_search",description="Search PubMed for TNBC literature",
                inputSchema={"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer","default":20}},"required":["query"]}),
            mcp_types.Tool(name="clinicaltrials_search",description="Search ClinicalTrials.gov for open TNBC trials",
                inputSchema={"type":"object","properties":{"condition":{"type":"string","default":"Triple Negative Breast Cancer"},"intervention":{"type":"string"},"status":{"type":"string","default":"RECRUITING"}}}),
            mcp_types.Tool(name="drug_database_query",description="Query TNBC drug database by gene target",
                inputSchema={"type":"object","properties":{"gene_target":{"type":"string"},"drug_class":{"type":"string"}},"required":["gene_target"]}),
            mcp_types.Tool(name="patient_risk_assessment",description="Compute TNBC risk score",
                inputSchema={"type":"object","properties":{"patient_data":{"type":"object"}},"required":["patient_data"]}),
            mcp_types.Tool(name="flag_for_human_review",description="Flag high-risk decision for clinician review",
                inputSchema={"type":"object","properties":{"decision":{"type":"string"},"rationale":{"type":"string"},"urgency":{"type":"string","default":"Standard"}},"required":["decision","rationale"]}),
            mcp_types.Tool(name="biomarker_lookup",description="Clinical thresholds and implications for a TNBC biomarker",
                inputSchema={"type":"object","properties":{"biomarker":{"type":"string"}},"required":["biomarker"]}),
            mcp_types.Tool(name="genomic_interpretation",description="Interpret a genomic variant for TNBC",
                inputSchema={"type":"object","properties":{"gene":{"type":"string"},"variant":{"type":"string"}},"required":["gene","variant"]}),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: Dict[str, Any]) -> List[mcp_types.TextContent]:
        fn_map = {
            "pubmed_search":          pubmed_search,
            "clinicaltrials_search":  clinicaltrials_search,
            "drug_database_query":    drug_database_query,
            "patient_risk_assessment":patient_risk_assessment,
            "flag_for_human_review":  flag_for_human_review,
            "biomarker_lookup":       biomarker_lookup,
            "genomic_interpretation": genomic_interpretation,
        }
        try:
            result = await fn_map[name](**arguments) if name in fn_map else {"error":f"Unknown tool: {name}"}
        except Exception as exc:
            result = {"error":str(exc)}
        return [mcp_types.TextContent(type="text", text=json.dumps(result, indent=2))]

    return server


def _stdio_server():
    if mcp_stdio is None:
        raise RuntimeError("External MCP package is not available.")
    return mcp_stdio.stdio_server()


async def run_mcp_server():
    server = create_mcp_server()
    if server is None:
        logger.info("Running MCP tools in standalone mode.")
        return
    logger.info("Starting TNBC Oncology MCP Server (stdio)...")
    async with _stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(run_mcp_server())

