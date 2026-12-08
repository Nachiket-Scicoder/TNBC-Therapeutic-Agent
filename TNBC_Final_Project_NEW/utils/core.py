"""
TNBC Agentic AI v2 — Core Utilities
Includes: data models, enums, config loader, logger, and the
centralised TokenTracker that records every API call cost.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

DEFAULT_LLM_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"


# ─── Enums ────────────────────────────────────────────────────────────────────

class AgentStatus(str, Enum):
    IDLE            = "idle"
    RUNNING         = "running"
    WAITING         = "waiting"
    COMPLETED       = "completed"
    FAILED          = "failed"
    AWAITING_HUMAN  = "awaiting_human"


class EvidenceGrade(str, Enum):
    GRADE_1A = "1A"
    GRADE_1B = "1B"
    GRADE_2A = "2A"
    GRADE_2B = "2B"
    GRADE_3  = "3"
    GRADE_4  = "4"
    GRADE_5  = "5"


class TreatmentModality(str, Enum):
    CHEMOTHERAPY    = "chemotherapy"
    IMMUNOTHERAPY   = "immunotherapy"
    TARGETED        = "targeted_therapy"
    SURGERY         = "surgery"
    RADIATION       = "radiation"
    ADC             = "antibody_drug_conjugate"
    PARP_INHIBITOR  = "parp_inhibitor"
    NEOADJUVANT     = "neoadjuvant"
    ADJUVANT        = "adjuvant"
    CLINICAL_TRIAL  = "clinical_trial"
    SUPPORTIVE_CARE = "supportive_care"


# ─── Token Tracking ───────────────────────────────────────────────────────────

@dataclass
class TokenCall:
    """Record for a single LLM API call."""
    call_id:        str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent_name:     str   = ""
    call_type:      str   = "run"          # run | reflection | tool
    model:          str   = ""
    input_tokens:   int   = 0
    output_tokens:  int   = 0
    reasoning_tokens:int  = 0
    total_tokens:   int   = 0
    input_cost_usd: float = 0.0
    output_cost_usd:float = 0.0
    total_cost_usd: float = 0.0
    elapsed_sec:    float = 0.0
    timestamp:      str   = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id":         self.call_id,
            "agent":           self.agent_name,
            "type":            self.call_type,
            "model":           self.model,
            "tokens": {
                "input":       self.input_tokens,
                "output":      self.output_tokens,
                "reasoning":   self.reasoning_tokens,
                "total":       self.total_tokens,
            },
            "cost_usd": {
                "input":       round(self.input_cost_usd,  6),
                "output":      round(self.output_cost_usd, 6),
                "total":       round(self.total_cost_usd,  6),
            },
            "elapsed_sec":     self.elapsed_sec,
            "timestamp":       self.timestamp,
        }


@dataclass
class AgentTokenSummary:
    """Aggregated token usage for one agent (may span multiple calls)."""
    agent_name:       str   = ""
    total_calls:      int   = 0
    total_input:      int   = 0
    total_output:     int   = 0
    total_reasoning:  int   = 0
    total_tokens:     int   = 0
    total_cost_usd:   float = 0.0


class TokenTracker:
    """
    Singleton-style token tracker shared across all agents.

    Usage:
        tracker = TokenTracker.get_instance()
        tracker.record(call)            # called inside BaseAgent._call_llm()
        tracker.print_live_summary()    # called after each agent completes
        tracker.print_final_report()    # called at end of pipeline
    """

    _instance: Optional["TokenTracker"] = None

    def __init__(
        self,
        input_per_1k: float = 0.0,
        output_per_1k: float = 0.0,
        model: str = DEFAULT_LLM_MODEL,
    ):
        self.input_per_1k  = input_per_1k
        self.output_per_1k = output_per_1k
        self.model = model
        self._calls: List[TokenCall] = []
        self._pipeline_start = time.perf_counter()

    @classmethod
    def get_instance(cls) -> "TokenTracker":
        if cls._instance is None:
            cfg = load_config()
            llm = cfg.get("llm", {})
            pricing = llm.get("pricing", {})
            cls._instance = cls(
                input_per_1k  = pricing.get("input_per_1k",  0.0),
                output_per_1k = pricing.get("output_per_1k", 0.0),
                model         = llm.get("model", DEFAULT_LLM_MODEL),
            )
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset singleton — useful between test runs."""
        cls._instance = None

    # ── Recording ──────────────────────────────────────────────────────────────

    def record(
        self,
        agent_name:    str,
        model:         str,
        input_tokens:  int,
        output_tokens: int,
        elapsed_sec:   float,
        call_type:     str = "run",
        reasoning_tokens: int = 0,
    ) -> TokenCall:
        """Create, store and return a TokenCall record."""
        total   = input_tokens + output_tokens
        i_cost  = (input_tokens  / 1000) * self.input_per_1k
        o_cost  = (output_tokens / 1000) * self.output_per_1k
        t_cost  = i_cost + o_cost

        call = TokenCall(
            agent_name      = agent_name,
            call_type       = call_type,
            model           = model,
            input_tokens    = input_tokens,
            output_tokens   = output_tokens,
            reasoning_tokens= reasoning_tokens,
            total_tokens    = total,
            input_cost_usd  = i_cost,
            output_cost_usd = o_cost,
            total_cost_usd  = t_cost,
            elapsed_sec     = round(elapsed_sec, 2),
        )
        self._calls.append(call)
        logger.debug(
            f"[TokenTracker] {agent_name} | {call_type} | "
            f"in={input_tokens:,} out={output_tokens:,} "
            f"reasoning={reasoning_tokens:,} total={total:,} | "
            f"cost=${t_cost:.5f} | {elapsed_sec:.2f}s"
        )
        return call

    # ── Aggregation ────────────────────────────────────────────────────────────

    @property
    def all_calls(self) -> List[TokenCall]:
        return list(self._calls)

    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self._calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self._calls)

    @property
    def total_reasoning_tokens(self) -> int:
        return sum(c.reasoning_tokens for c in self._calls)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(c.total_cost_usd for c in self._calls)

    @property
    def total_api_calls(self) -> int:
        return len(self._calls)

    @property
    def pipeline_elapsed_sec(self) -> float:
        return round(time.perf_counter() - self._pipeline_start, 1)

    def per_agent_summary(self) -> List[AgentTokenSummary]:
        """Return one AgentTokenSummary per unique agent name."""
        agents: Dict[str, AgentTokenSummary] = {}
        for c in self._calls:
            if c.agent_name not in agents:
                agents[c.agent_name] = AgentTokenSummary(agent_name=c.agent_name)
            s = agents[c.agent_name]
            s.total_calls    += 1
            s.total_input    += c.input_tokens
            s.total_output   += c.output_tokens
            s.total_reasoning+= c.reasoning_tokens
            s.total_tokens   += c.total_tokens
            s.total_cost_usd += c.total_cost_usd
        return sorted(agents.values(), key=lambda x: x.total_cost_usd, reverse=True)

    # ── Display ────────────────────────────────────────────────────────────────

    def print_live_summary(self, agent_name: str) -> None:
        """Print a one-line token summary after each agent completes."""
        agent_calls = [c for c in self._calls if c.agent_name == agent_name]
        if not agent_calls:
            return
        a_in  = sum(c.input_tokens  for c in agent_calls)
        a_out = sum(c.output_tokens for c in agent_calls)
        a_reasoning = sum(c.reasoning_tokens for c in agent_calls)
        a_cost= sum(c.total_cost_usd for c in agent_calls)
        pipe_cost = self.total_cost_usd
        logger.info(
            f"[Tokens] {agent_name:30s} | "
            f"in={a_in:>6,} out={a_out:>6,} reason={a_reasoning:>6,} | "
            f"cost=${a_cost:.5f} | "
            f"pipeline_total=${pipe_cost:.5f}"
        )

    def print_final_report(self) -> str:
        """
        Print and return a formatted token usage report.
        Shown at the end of the pipeline run.
        """
        lines = []
        sep = "-" * 76

        lines.append("")
        lines.append("+" + "=" * 76 + "+")
        lines.append("|" + "  TOKEN USAGE & COST REPORT - TNBC Agentic AI v2".center(76) + "|")
        lines.append("|" + f"  Model: {self.model}  |  Run completed: {datetime.now().strftime('%Y-%m-%d %H:%M')}".center(76) + "|")
        lines.append("+" + "=" * 76 + "+")

        # Per-agent breakdown
        lines.append("|" + "  PER-AGENT BREAKDOWN".ljust(76) + "|")
        lines.append("|" + sep + "|")
        header = f"  {'Agent':<32} {'Calls':>5} {'Input':>8} {'Output':>8} {'Total':>8}  {'Cost USD':>10}"
        lines.append("|" + header.ljust(76) + "|")
        lines.append("|" + sep + "|")

        for s in self.per_agent_summary():
            row = (
                f"  {s.agent_name:<32} "
                f"{s.total_calls:>5} "
                f"{s.total_input:>8,} "
                f"{s.total_output:>8,} "
                f"{s.total_tokens:>8,}  "
                f"${s.total_cost_usd:>9.5f}"
            )
            lines.append("|" + row.ljust(76) + "|")

        lines.append("|" + sep + "|")

        # Totals
        total_row = (
            f"  {'TOTAL':<32} "
            f"{self.total_api_calls:>5} "
            f"{self.total_input_tokens:>8,} "
            f"{self.total_output_tokens:>8,} "
            f"{self.total_tokens:>8,}  "
            f"${self.total_cost_usd:>9.5f}"
        )
        lines.append("|" + total_row.ljust(76) + "|")
        lines.append("+" + "=" * 76 + "+")

        # Summary metrics
        lines.append("|" + "  SUMMARY METRICS".ljust(76) + "|")
        lines.append("|" + sep + "|")
        lines.append("|" + f"  Total API calls         : {self.total_api_calls}".ljust(76) + "|")
        lines.append("|" + f"  Total input tokens      : {self.total_input_tokens:,}".ljust(76) + "|")
        lines.append("|" + f"  Total output tokens     : {self.total_output_tokens:,}".ljust(76) + "|")
        lines.append("|" + f"  Total reasoning tokens  : {self.total_reasoning_tokens:,}".ljust(76) + "|")
        lines.append("|" + f"  Total tokens            : {self.total_tokens:,}".ljust(76) + "|")
        lines.append("|" + f"  Total cost (USD)        : ${self.total_cost_usd:.6f}".ljust(76) + "|")
        lines.append("|" + f"  Pipeline elapsed        : {self.pipeline_elapsed_sec}s".ljust(76) + "|")
        lines.append("|" + sep + "|")

        # Pricing reference
        lines.append("|" + "  PRICING REFERENCE".ljust(76) + "|")
        lines.append("|" + f"  Input  : ${self.input_per_1k * 1000:.2f} / 1M tokens  (${self.input_per_1k:.5f} / 1K)".ljust(76) + "|")
        lines.append("|" + f"  Output : ${self.output_per_1k * 1000:.2f} / 1M tokens  (${self.output_per_1k:.5f} / 1K)".ljust(76) + "|")
        lines.append("+" + "=" * 76 + "+")
        lines.append("")

        report = "\n".join(lines)
        print(report)
        return report

    def to_dict(self) -> Dict[str, Any]:
        """Serialise full tracker state to dict (for report embedding)."""
        return {
            "model":               self.model,
            "total_api_calls":     self.total_api_calls,
            "total_input_tokens":  self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_tokens":        self.total_tokens,
            "total_cost_usd":      round(self.total_cost_usd, 6),
            "pipeline_elapsed_sec":self.pipeline_elapsed_sec,
            "pricing": {
                "input_per_1k_usd":  self.input_per_1k,
                "output_per_1k_usd": self.output_per_1k,
            },
            "per_agent": [
                {
                    "agent":         s.agent_name,
                    "calls":         s.total_calls,
                    "input_tokens":  s.total_input,
                    "output_tokens": s.total_output,
                    "reasoning_tokens": s.total_reasoning,
                    "total_tokens":  s.total_tokens,
                    "cost_usd":      round(s.total_cost_usd, 6),
                }
                for s in self.per_agent_summary()
            ],
            "all_calls": [c.to_dict() for c in self._calls],
        }

    def save_json(self, path: str) -> None:
        """Persist full token report to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"[TokenTracker] Report saved: {path}")


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class Citation:
    citation_id:    str            = field(default_factory=lambda: str(uuid.uuid4())[:8])
    pmid:           Optional[str]  = None
    title:          str            = ""
    authors:        List[str]      = field(default_factory=list)
    journal:        str            = ""
    year:           int            = 0
    doi:            Optional[str]  = None
    abstract:       str            = ""
    evidence_grade: EvidenceGrade  = EvidenceGrade.GRADE_3
    trial_name:     Optional[str]  = None
    n_patients:     Optional[int]  = None
    key_finding:    str            = ""
    url:            Optional[str]  = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_id":   self.citation_id,
            "pmid":          self.pmid,
            "title":         self.title,
            "authors":       self.authors,
            "journal":       self.journal,
            "year":          self.year,
            "doi":           self.doi,
            "evidence_grade":self.evidence_grade.value,
            "trial_name":    self.trial_name,
            "n_patients":    self.n_patients,
            "key_finding":   self.key_finding,
            "url":           self.url,
        }

    def apa_format(self) -> str:
        auth = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            auth += " et al."
        doi_str = f" https://doi.org/{self.doi}" if self.doi else ""
        return f"{auth} ({self.year}). {self.title}. *{self.journal}*.{doi_str}"


@dataclass
class TreatmentRecommendation:
    recommendation_id:     str               = field(default_factory=lambda: str(uuid.uuid4())[:8])
    modality:              TreatmentModality = TreatmentModality.CHEMOTHERAPY
    regimen_name:          str               = ""
    drugs:                 List[str]         = field(default_factory=list)
    dosing:                str               = ""
    indication:            str               = ""
    rationale:             str               = ""
    evidence_grade:        EvidenceGrade     = EvidenceGrade.GRADE_2A
    citations:             List[Citation]    = field(default_factory=list)
    biomarkers_required:   List[str]         = field(default_factory=list)
    contraindications:     List[str]         = field(default_factory=list)
    expected_outcomes:     Dict[str, str]    = field(default_factory=dict)
    side_effects:          List[str]         = field(default_factory=list)
    monitoring_requirements:List[str]        = field(default_factory=list)
    priority_rank:         int               = 1
    confidence_score:      float             = 0.0
    human_approved:        bool              = False


@dataclass
class AgentMessage:
    message_id:          str            = field(default_factory=lambda: str(uuid.uuid4()))
    sender:              str            = ""
    recipient:           str            = "orchestrator"
    message_type:        str            = "result"
    content:             Dict[str, Any] = field(default_factory=dict)
    timestamp:           str            = field(default_factory=lambda: datetime.utcnow().isoformat())
    citations:           List[Citation] = field(default_factory=list)
    confidence:          float          = 0.0
    requires_human_review:bool          = False
    token_usage:         Optional[Dict] = None   # NEW — attached token snapshot


@dataclass
class PatientProfile:
    patient_id:      str
    age:             int
    stage:           str
    tnm:             Dict[str, str]
    receptor_status: Dict[str, str]
    genomics:        Dict[str, str]
    imaging:         Dict[str, str]
    pathology:       Dict[str, Any]
    comorbidities:   Dict[str, Any]
    labs:            Dict[str, Any]
    preferences:     Dict[str, Any]
    prior_treatments:List[str]       = field(default_factory=list)

    # Store the raw full dict so agents can access diagnosis sub-fields
    _raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatientProfile":
        return cls(
            patient_id       = data["patient_id"],
            age              = data["demographics"]["age"],
            stage            = data["diagnosis"]["stage"],
            tnm              = data["diagnosis"]["tnm_staging"],
            receptor_status  = data["receptor_status"],
            genomics         = data["genomics"],
            imaging          = data["imaging"],
            pathology        = data["pathology"],
            comorbidities    = data["comorbidities"],
            labs             = data["labs"],
            preferences      = data.get("preferences", {}),
            prior_treatments = data.get("prior_treatments", []),
            _raw             = data,
        )

    @property
    def tumor_size_cm(self) -> float:
        return self._raw.get("diagnosis", {}).get("tumor_size_cm", 0.0)


# ─── Config / Patient Loaders ─────────────────────────────────────────────────

_config_cache: Optional[Dict] = None


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    global _config_cache
    if _config_cache is None:
        path = Path(config_path)
        if not path.exists():
            for parent in Path(__file__).parents:
                candidate = parent / config_path
                if candidate.exists():
                    path = candidate
                    break
        with open(path, "r") as f:
            _config_cache = yaml.safe_load(f)
    return _config_cache


def load_patient(path: str) -> PatientProfile:
    with open(path, "r") as f:
        data = json.load(f)
    return PatientProfile.from_dict(data)


# ─── Logger ───────────────────────────────────────────────────────────────────

def setup_logger(log_dir: str = "logs", level: str = "INFO") -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / f"tnbc_ai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger.remove()
    logger.add(
        log_file,
        rotation="50 MB",
        retention="30 days",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    )
    logger.add(
        lambda msg: print(msg, end=""),
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan> | {message}",
        colorize=True,
    )


# ─── Misc helpers ─────────────────────────────────────────────────────────────

def safe_json(obj: Any) -> str:
    def default(o):
        if hasattr(o, "to_dict"):
            return o.to_dict()
        if hasattr(o, "__dict__"):
            return o.__dict__
        return str(o)
    return json.dumps(obj, indent=2, default=default)
