"""
TNBC Agentic AI v2 — Main Orchestrator
Coordinates 9 agents in sequence, manages HITL gates,
and displays live + final token usage reports.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from agents.citation_evidence_agent      import CitationEvidenceAgent
from agents.clinical_data_agent          import ClinicalDataAgent
from agents.drug_discovery_agent         import DrugDiscoveryAgent
from agents.epigenomic_biomarker_agent   import EpigenomicBiomarkerAgent
from agents.genomics_agent               import GenomicsAgent
from agents.literature_rag_agent         import LiteratureRAGAgent
from agents.radiology_agent              import RadiologyAgent
from agents.reflection_agent             import ReflectionAgent
from agents.surgical_planning_agent      import SurgicalPlanningAgent
from agents.treatment_planning_agent     import TreatmentPlanningAgent
from human_in_loop.hitl_manager     import HumanInLoopManager
from report.report_generator        import ReportGenerator
from utils.core import (
    AgentMessage,
    AgentStatus,
    PatientProfile,
    TokenTracker,
    DEFAULT_LLM_MODEL,
    load_config,
    load_patient,
    safe_json,
    setup_logger,
)

console = Console()


class TNBCOrchestrator:
    """
    Supervisor orchestrator for the TNBC Precision Oncology Agentic AI v2.

    New in v2:
    - TokenTracker singleton shared across all 9 agents
    - Live per-agent token lines printed after every agent completes
    - Final cost dashboard printed at pipeline end
    - Token report JSON saved to outputs/
    - Full report embeds token summary section
    - All LLM calls use the configured OpenRouter model
    """

    def __init__(self, disable_hitl: bool = False):
        self.config     = load_config()
        setup_logger(
            log_dir=self.config["system"].get("log_dir", "logs"),
            level   =self.config["system"].get("log_level", "INFO"),
        )
        self.output_dir = Path(self.config["system"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Reset tracker so each run starts fresh
        TokenTracker.reset()
        self._tracker = TokenTracker.get_instance()

        # ── Instantiate agents (all use the configured Nemotron model) ───────
        logger.info(
            f"Initialising TNBC Agentic AI v2 framework "
            f"(model: {self.config.get('llm', {}).get('model', DEFAULT_LLM_MODEL)})"
        )
        self.agents = {
            "ClinicalDataAgent":         ClinicalDataAgent(),
            "GenomicsAgent":             GenomicsAgent(),
            "EpigenomicBiomarkerAgent":  EpigenomicBiomarkerAgent(),
            "LiteratureRAGAgent":        LiteratureRAGAgent(),
            "SurgicalPlanningAgent":     SurgicalPlanningAgent(),
            "RadiologyAgent":            RadiologyAgent(),
            "DrugDiscoveryAgent":        DrugDiscoveryAgent(),
            "TreatmentPlanningAgent":    TreatmentPlanningAgent(),
            "CitationEvidenceAgent":     CitationEvidenceAgent(),
            "ReflectionAgent":           ReflectionAgent(),
        }

        self.hitl = HumanInLoopManager()
        if disable_hitl:
            self.hitl.enabled = False
            logger.info("HITL disabled — autonomous mode")

        self.report_gen     = ReportGenerator()
        self.shared_context: Dict[str, Any] = {}
        self._pipeline_start = 0.0
        logger.info(f"Orchestrator ready. {len(self.agents)} agents initialised.")

    # ── Main entry ────────────────────────────────────────────────────────────

    def run(self, patient_path: str) -> Dict[str, Any]:
        self._pipeline_start = time.perf_counter()
        console.print()
        console.print(Panel(
            "[bold magenta]TNBC Precision Oncology Agentic AI v2[/bold magenta]\n"
            f"[dim]Model: {self._tracker.model} via OpenRouter[/dim]",
            border_style="magenta",
        ))

        # Load patient
        logger.info(f"Loading patient: {patient_path}")
        patient = load_patient(patient_path)
        console.print(f"\n[bold]Patient:[/bold] {patient.patient_id} | Stage: {patient.stage}\n")

        # ── Phase 1: Foundation ───────────────────────────────────────────────
        console.print("[bold cyan]Phase 1 — Foundation Analysis[/bold cyan]")
        self._run_agent("ClinicalDataAgent",         patient)
        self._run_agent("GenomicsAgent",             patient)
        self._run_agent("EpigenomicBiomarkerAgent",  patient)   # NEW — miRNA/lncRNA/HPG
        self._run_agent("LiteratureRAGAgent",        patient)

        # HITL Gate 1
        if self.hitl.enabled:
            dec = self.hitl.gate_clinical_analysis(
                self.shared_context["ClinicalDataAgent"], patient.patient_id
            )
            if dec.decision == "rejected":
                return self._abort(patient.patient_id, dec.notes)

        # ── Phase 2: Modality planning ────────────────────────────────────────
        console.print("\n[bold cyan]Phase 2 — Modality-Specific Planning[/bold cyan]")
        self._run_agent("SurgicalPlanningAgent", patient)
        self._run_agent("RadiologyAgent",        patient)
        self._run_agent("DrugDiscoveryAgent",    patient)

        # ── Phase 3: Master plan ──────────────────────────────────────────────
        console.print("\n[bold cyan]Phase 3 — Master Treatment Plan[/bold cyan]")
        self._run_agent("TreatmentPlanningAgent", patient)

        # HITL Gate 2
        if self.hitl.enabled:
            dec = self.hitl.gate_treatment_plan(
                self.shared_context["TreatmentPlanningAgent"], patient.patient_id
            )
            if dec.decision == "rejected":
                return self._abort(patient.patient_id, dec.notes)

        # ── Phase 4: Evidence + reflection ───────────────────────────────────
        console.print("\n[bold cyan]Phase 4 — Evidence Compilation & Reflection[/bold cyan]")
        self._run_agent("CitationEvidenceAgent", patient)
        self._run_agent("ReflectionAgent",       patient)

        # HITL Gate 3
        if self.hitl.enabled:
            dec = self.hitl.gate_final_report(
                self.shared_context["ReflectionAgent"], patient.patient_id
            )
            if dec.decision == "rejected":
                return self._abort(patient.patient_id, dec.notes)

        # ── Phase 5: Report ───────────────────────────────────────────────────
        console.print("\n[bold cyan]Phase 5 — Generating Treatment Report[/bold cyan]")
        report_path = self._generate_report(patient)

        # ── Final token dashboard ─────────────────────────────────────────────
        token_report_str = self._tracker.print_final_report()
        token_json_path  = self.output_dir / f"token_report_{patient.patient_id}.json"
        self._tracker.save_json(str(token_json_path))

        elapsed = time.perf_counter() - self._pipeline_start
        console.print(f"\n[bold green]Pipeline complete in {elapsed:.1f}s[/bold green]")
        console.print(f"[bold]Report  :[/bold] {report_path}")
        console.print(f"[bold]Tokens  :[/bold] {token_json_path}\n")

        return {
            "patient_id":      patient.patient_id,
            "status":          "completed",
            "elapsed_seconds": round(elapsed, 1),
            "report_path":     str(report_path),
            "token_report":    str(token_json_path),
            "token_summary": {
                "total_api_calls":     self._tracker.total_api_calls,
                "total_input_tokens":  self._tracker.total_input_tokens,
                "total_output_tokens": self._tracker.total_output_tokens,
                "total_reasoning_tokens": self._tracker.total_reasoning_tokens,
                "total_tokens":        self._tracker.total_tokens,
                "total_cost_usd":      round(self._tracker.total_cost_usd, 6),
                "model":               self._tracker.model,
            },
            "hitl_decisions": self.hitl.get_decisions_summary(),
            "agents_run":     list(self.agents.keys()),
        }

    # ── Agent execution ────────────────────────────────────────────────────────

    def _run_agent(self, agent_name: str, patient: PatientProfile) -> None:
        agent = self.agents[agent_name]
        with Progress(
            SpinnerColumn(),
            TextColumn(f"[bold blue]{agent_name}[/bold blue] | {agent.role_description[:55]}…"),
            TimeElapsedColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task("running", total=None)
            try:
                agent.status = AgentStatus.RUNNING
                message: AgentMessage = agent.run(patient, self.shared_context)
                agent.status = AgentStatus.COMPLETED

                self.shared_context[agent_name] = {
                    "content":        message.content,
                    "citations":      message.citations,
                    "confidence":     message.confidence,
                    "requires_human": message.requires_human_review,
                    "token_usage":    message.token_usage,
                    "timestamp":      message.timestamp,
                }
                progress.update(task, description=f"[bold green]{agent_name} complete[/bold green]")
                logger.success(
                    f"[Orchestrator] {agent_name} done | "
                    f"confidence={message.confidence:.2f} | "
                    f"pipeline_cost=${self._tracker.total_cost_usd:.5f}"
                )
            except Exception as exc:
                agent.status = AgentStatus.FAILED
                logger.error(f"[Orchestrator] {agent_name} FAILED: {exc}")
                self.shared_context[agent_name] = {
                    "content":        {"error": str(exc)},
                    "citations":      [],
                    "confidence":     0.0,
                    "requires_human": True,
                    "token_usage":    None,
                    "timestamp":      datetime.utcnow().isoformat(),
                }

    def _generate_report(self, patient: PatientProfile) -> Path:
        return self.report_gen.generate(
            patient         = patient,
            context         = self.shared_context,
            hitl_decisions  = self.hitl.get_decisions_summary(),
            token_tracker   = self._tracker,
            output_dir      = self.output_dir,
        )

    def _abort(self, patient_id: str, reason: str) -> Dict[str, Any]:
        logger.warning(f"Pipeline aborted: {reason}")
        partial = self.output_dir / f"{patient_id}_partial.json"
        with open(partial, "w") as f:
            f.write(safe_json(self.shared_context))
        return {"patient_id": patient_id, "status": "aborted",
                "reason": reason, "partial_saved": str(partial)}

    def save_context(self, path: Optional[str] = None) -> str:
        p = path or str(self.output_dir / "full_context.json")
        with open(p, "w") as f:
            f.write(safe_json(self.shared_context))
        return p

