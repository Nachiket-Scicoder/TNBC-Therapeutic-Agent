"""TNBC Agentic AI v2 — Human-in-the-Loop Manager"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from utils.core import AgentMessage, load_config

console = Console()


class HITLDecision:
    def __init__(self, agent: str, item: str, decision: str,
                 notes: str = "", reviewer: str = "Attending Oncologist"):
        self.agent     = agent
        self.item      = item
        self.decision  = decision
        self.notes     = notes
        self.reviewer  = reviewer
        self.timestamp = datetime.utcnow().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


class HumanInLoopManager:

    def __init__(self):
        self.config       = load_config()
        self.hitl_config  = self.config.get("human_in_loop", {})
        self.enabled      = self.hitl_config.get("enabled", True)
        self.timeout      = self.hitl_config.get("timeout_seconds", 300)
        self.decisions:   List[HITLDecision] = []
        out_dir = Path(self.config["system"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = out_dir / "hitl_review_log.json"

    # ── Gates ─────────────────────────────────────────────────────────────────

    def gate_clinical_analysis(self, msg: AgentMessage, patient_id: str) -> HITLDecision:
        content = msg.content
        clinical = content.get("clinical_summary", {})
        risk     = content.get("risk_stratification", {})

        self._header("GATE 1 — CLINICAL ANALYSIS REVIEW", "blue")
        tbl = Table(title=f"Patient {patient_id} — Clinical Summary", show_lines=True)
        tbl.add_column("Parameter", style="cyan", width=32)
        tbl.add_column("AI Assessment", style="white")
        tbl.add_row("TNBC Molecular Subtype", clinical.get("tnbc_molecular_subtype", "N/A"))
        tbl.add_row("Overall Risk",            risk.get("overall_risk", "N/A"))
        tbl.add_row("5yr Recurrence Risk",     risk.get("recurrence_risk_5yr", "N/A"))
        tbl.add_row("Treatment Intent",        content.get("treatment_intent", "N/A"))
        tbl.add_row("Clinical Urgency",        content.get("clinical_urgency", "N/A"))
        tbl.add_row("Immunotherapy Eligible",  str(content.get("eligibility_assessment",{}).get("immunotherapy_eligible","N/A")))
        tbl.add_row("PARP Inhibitor Eligible", str(content.get("eligibility_assessment",{}).get("parp_inhibitor_eligible","N/A")))
        console.print(tbl)

        # Show token usage for this gate
        if msg.token_usage:
            self._show_token_badge(msg.token_usage)

        flags = content.get("flags_for_tumor_board", [])
        if flags:
            console.print(Panel("\n".join(f"⚑ {f}" for f in flags), title="Tumour Board Flags", border_style="yellow"))

        return self._request("ClinicalDataAgent", "Clinical analysis and risk stratification",
                             "Do you confirm the clinical analysis and risk stratification?")

    def gate_treatment_plan(self, msg: AgentMessage, patient_id: str) -> HITLDecision:
        content = msg.content
        seq     = content.get("treatment_sequence", {})

        self._header("GATE 2 — TREATMENT PLAN APPROVAL", "red")
        p1 = seq.get("phase_1_neoadjuvant", {})
        if p1:
            reg  = p1.get("regimen", {})
            tbl  = Table(title="Phase 1: Neoadjuvant Therapy", show_lines=True)
            tbl.add_column("Drug", style="cyan"); tbl.add_column("Dose"); tbl.add_column("Schedule")
            for d in reg.get("drugs", []):
                tbl.add_row(d.get("drug",""), d.get("dose",""), d.get("schedule",""))
            console.print(tbl)
            console.print(f"[bold]Evidence:[/bold] {reg.get('evidence_grade','N/A')} — {reg.get('trial_reference','N/A')}")

        p4 = seq.get("phase_4_adjuvant_systemic", {})
        if p4:
            pcr  = p4.get("if_pcr_achieved", {})
            res  = p4.get("if_residual_disease", {})
            console.print(Panel(
                f"If pCR: {pcr.get('regimen','N/A')} [{pcr.get('evidence_grade','N/A')}]\n"
                f"If residual: {res.get('regimen','N/A')} [{res.get('evidence_grade','N/A')}]",
                title="Phase 4: Adjuvant Systemic", border_style="magenta"))

        flags = content.get("human_review_flags", [])
        if flags:
            console.print(Panel("\n".join(f"⚠  {f}" for f in flags),
                                title="🚨 Items Requiring Attention", border_style="red"))

        console.print(f"[bold]Plan confidence:[/bold] {content.get('plan_confidence_score','N/A')}")

        if msg.token_usage:
            self._show_token_badge(msg.token_usage)

        return self._request("TreatmentPlanningAgent", "Multi-modal treatment plan",
                             "Do you approve this treatment plan?")

    def gate_final_report(self, msg: AgentMessage, patient_id: str) -> HITLDecision:
        content = msg.content
        summary = content.get("reflection_summary", {})

        self._header("GATE 3 — FINAL SIGN-OFF", "green")
        tbl = Table(title="Reflection Quality Summary", show_lines=True)
        tbl.add_column("Metric", style="cyan"); tbl.add_column("Value")
        tbl.add_row("Rounds Completed",     str(summary.get("rounds_completed","N/A")))
        tbl.add_row("Quality Score",        str(summary.get("overall_quality_score","N/A")))
        tbl.add_row("Assessment",           summary.get("quality_assessment","N/A"))
        tbl.add_row("Issues Identified",    str(summary.get("total_issues_identified",0)))
        tbl.add_row("AI Recommendation",    content.get("final_recommendation","N/A"))
        console.print(tbl)

        mandatory = content.get("mandatory_human_review_items", [])
        if mandatory:
            console.print(Panel("\n".join(f"✅ {m}" for m in mandatory),
                                title="Mandatory Actions Before Report Release", border_style="red"))

        if msg.token_usage:
            self._show_token_badge(msg.token_usage)

        return self._request("ReflectionAgent", "Final plan after reflection",
                             "Do you authorise release of the final treatment plan report?")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _show_token_badge(self, usage: Dict[str, Any]) -> None:
        console.print(
            f"[dim]  Tokens this agent: in={usage.get('total_input',0):,} "
            f"out={usage.get('total_output',0):,} | "
            f"cost=${usage.get('total_cost_usd',0):.5f}[/dim]"
        )

    def _request(self, agent: str, item: str, prompt: str) -> HITLDecision:
        if not self.enabled:
            logger.info(f"[HITL] Auto-approving (HITL disabled): {item}")
            dec = HITLDecision(agent=agent, item=item, decision="approved",
                               notes="Auto-approved (HITL disabled)", reviewer="System")
            self._record(dec)
            return dec

        console.print(f"\n[bold yellow]⚕ CLINICIAN REVIEW REQUIRED[/bold yellow]")
        console.print(f"[italic]{prompt}[/italic]\n")
        approved = Confirm.ask("[bold]Approve?[/bold]")
        if approved:
            notes    = Prompt.ask("Notes (optional)", default="")
            reviewer = Prompt.ask("Reviewer ID", default="Attending Oncologist")
            dec = HITLDecision(agent=agent, item=item, decision="approved",
                               notes=notes, reviewer=reviewer)
            console.print("[bold green]APPROVED[/bold green]")
        else:
            notes    = Prompt.ask("[bold red]Rejection reason / modifications required[/bold red]")
            reviewer = Prompt.ask("Reviewer ID", default="Attending Oncologist")
            dec = HITLDecision(agent=agent, item=item, decision="rejected",
                               notes=notes, reviewer=reviewer)
            console.print("[bold red]✗ REJECTED[/bold red]")

        self._record(dec)
        return dec

    def _record(self, decision: HITLDecision) -> None:
        self.decisions.append(decision)
        with open(self._log_path, "w") as f:
            json.dump([d.to_dict() for d in self.decisions], f, indent=2)

    def _header(self, title: str, color: str = "blue") -> None:
        console.print()
        console.print(Panel(f"[bold {color}]{title}[/bold {color}]", border_style=color))

    def get_decisions_summary(self) -> Dict[str, Any]:
        return {
            "total_decisions": len(self.decisions),
            "approved":        sum(1 for d in self.decisions if d.decision == "approved"),
            "rejected":        sum(1 for d in self.decisions if d.decision == "rejected"),
            "decisions":       [d.to_dict() for d in self.decisions],
        }

    def all_approved(self) -> bool:
        return all(d.decision == "approved" for d in self.decisions)
