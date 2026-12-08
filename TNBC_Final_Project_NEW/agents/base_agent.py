"""
TNBC Agentic AI v2 — Base Agent
Abstract base for all 9 specialised agents.
Every LLM call is recorded in the shared TokenTracker.
Model is set to nvidia/nemotron-3-super-120b-a12b:free by default.
"""
from __future__ import annotations

import re
 
import abc
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from loguru import logger
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from utils.core import (
    AgentMessage,
    AgentStatus,
    Citation,
    EvidenceGrade,
    PatientProfile,
    TokenTracker,
    DEFAULT_LLM_MODEL,
    load_config,
)

NEMOTRON_MODEL = DEFAULT_LLM_MODEL


class BaseAgent(abc.ABC):
    """
    Abstract base class for every TNBC agent.

    Key additions in v2:
    - Uses the configured OpenRouter model for every call
    - Records every API call into the shared TokenTracker singleton
    - Prints a live per-agent token summary after each run()
    """

    def __init__(self, name: str, role_description: str):
        self.name             = name
        self.role_description = role_description
        self.config           = load_config()
        self.llm_config       = self.config["llm"]
        self.status: AgentStatus = AgentStatus.IDLE
        self.run_log: List[Dict[str, Any]] = []
        self.citations: List[Citation] = []
        self._model = self.llm_config.get("model", NEMOTRON_MODEL)
        self._base_url = self._normalise_openrouter_base_url(
            self.llm_config.get("base_url", "https://openrouter.ai/api/v1")
        )
        self._api_key_env = self.llm_config.get("api_key_env", "OPENROUTER_API_KEY")
        self._api_key = (
            os.environ.get(self._api_key_env)
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("NEMOTRON_API_KEY")
            or os.environ.get("nemotron_API_KEY")
        )
        self._client = OpenAI(
            base_url=self._base_url,
            api_key=self._api_key or "missing-openrouter-api-key",
            timeout=self.llm_config.get("timeout", 120),
            default_headers={
                "HTTP-Referer": self.llm_config.get("http_referer", "http://localhost"),
                "X-Title": self.config.get("system", {}).get(
                    "name", "TNBC Precision Oncology Agentic AI v2"
                ),
            },
        )
        self._tracker = TokenTracker.get_instance()
        self.agent_id = str(uuid.uuid4())[:8]
        logger.info(f"Agent '{self.name}' initialised [{self.agent_id}] | model={self._model}")

    # ── Abstract interface ────────────────────────────────────────────────────

    @abc.abstractmethod
    def get_system_prompt(self) -> str: ...

    @abc.abstractmethod
    def run(self, patient: PatientProfile, context: Dict[str, Any]) -> AgentMessage: ...

    # ── OpenRouter SDK helpers ────────────────────────────────────────────────

    @staticmethod
    def _normalise_openrouter_base_url(base_url: str) -> str:
        """OpenAI SDK expects the API root, not the /chat/completions endpoint."""
        return base_url.rstrip("/").removesuffix("/chat/completions")

    @staticmethod
    def _sdk_to_dict(obj: Any) -> Dict[str, Any]:
        if obj is None:
            return {}
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        return {}

    @classmethod
    def _value_from_sdk_obj(cls, obj: Any, *names: str, default: Any = None) -> Any:
        as_dict = cls._sdk_to_dict(obj)
        for name in names:
            if isinstance(obj, dict) and name in obj:
                return obj[name]
            value = getattr(obj, name, None)
            if value is not None:
                return value
            if name in as_dict and as_dict[name] is not None:
                return as_dict[name]
        extra = getattr(obj, "model_extra", None) or {}
        for name in names:
            if name in extra and extra[name] is not None:
                return extra[name]
        return default

    def _create_chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: Optional[float],
        use_json_mode: bool,
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens or self.llm_config.get("max_tokens", 16384),
            "temperature": (
                temperature
                if temperature is not None
                else self.llm_config.get("temperature", 0.1)
            ),
            "top_p": self.llm_config.get("top_p", 0.95),
            "messages": messages,
            "extra_body": {"provider": {
                "sort": "throughput",
                "allow_fallbacks": True},
                "models": ["qwen/qwen3.8-27b:free"]
              }
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    # ── LLM call with token recording ─────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(9),
        wait=wait_exponential(multiplier=1, min=2, max=90),
    )
    def _call_llm(
        self,
        user_prompt:   str,
        system_prompt: Optional[str] = None,
        max_tokens:    Optional[int] = None,
        temperature:   Optional[float] = None,
        call_type:     str = "run",
    ) -> str:
        """
        Call OpenRouter via the OpenAI-compatible SDK and record token usage.
        """
        if system_prompt is None:
            system_prompt = self.get_system_prompt()

        if not self._api_key:
            raise RuntimeError(
                f"OpenRouter API key not found. Set {self._api_key_env}=... in .env."
            )

        start = time.perf_counter()
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            completion = None
            last_error: Optional[Exception] = None
            for use_json_mode in (True, False):
                try:
                    candidate = self._create_chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        use_json_mode=use_json_mode,
                    )
                    if getattr(candidate, "choices", None):
                        completion = candidate
                        break

                    payload = self._sdk_to_dict(candidate)
                    last_error = RuntimeError(
                        "OpenRouter response did not include choices. "
                        f"Response payload: {json.dumps(payload, default=str)[:1000]}"
                    )
                except Exception as exc:
                    last_error = exc

                if use_json_mode:
                    logger.debug(
                        f"[{self.name}] JSON response mode failed; retrying without it: {last_error}"
                    )

            if completion is None:
                raise last_error or RuntimeError("OpenRouter returned no completion.")

            elapsed = time.perf_counter() - start
            choices = getattr(completion, "choices", None) or []

            message = choices[0].message
            message_content = getattr(message, "content", "") or ""
            if isinstance(message_content, list):
                content = "\n".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in message_content
                )
            else:
                content = str(message_content)

            usage = getattr(completion, "usage", None)
            input_tokens = self._value_from_sdk_obj(
                usage, "prompt_tokens", "input_tokens", default=0
            ) or 0
            output_tokens = self._value_from_sdk_obj(
                usage, "completion_tokens", "output_tokens", default=0
            ) or 0
            reasoning_tokens = self._value_from_sdk_obj(
                usage, "reasoning_tokens", "reasoningTokens", default=0
            ) or 0

            # ── Record in TokenTracker ──────────────────────────────────────
            self._tracker.record(
                agent_name    = self.name,
                model         = self._model,
                input_tokens  = int(input_tokens),
                output_tokens = int(output_tokens),
                elapsed_sec   = elapsed,
                call_type     = call_type,
                reasoning_tokens = int(reasoning_tokens),
            )

            self._log_run(
                action            = "llm_call",
                call_type         = call_type,
                input_tokens      = int(input_tokens),
                output_tokens     = int(output_tokens),
                reasoning_tokens  = int(reasoning_tokens),
                elapsed_sec       = round(elapsed, 3),
            )
            return content

        except Exception as exc:
            logger.error(f"[{self.name}] LLM call failed: {exc}")
            raise

    # ── JSON parsing ──────────────────────────────────────────────────────────

   
    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        # Strip markdown code fences
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()

        # Extract outermost JSON object
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start != -1 and end > start:
            text = text[start:end]

        # Attempt 1: direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Attempt 2: fix trailing commas (e.g.  ,} or ,] )
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Attempt 3: fix single-quoted strings → double-quoted
        # Replace single quotes used as JSON string delimiters
        sq_fixed = cleaned.replace("'", '"')
        try:
            return json.loads(sq_fixed)
        except json.JSONDecodeError:
            pass

        # Attempt 4: truncated JSON — try closing open braces/brackets
        repaired = cleaned
        open_braces   = repaired.count("{") - repaired.count("}")
        open_brackets = repaired.count("[") - repaired.count("]")
        if open_braces > 0 or open_brackets > 0:
            # Remove any trailing partial key/value (text after last comma or colon)
            repaired = re.sub(r',\s*"[^"]*"\s*:\s*"?[^"}\]]*$', "", repaired)
            repaired = re.sub(r",\s*$", "", repaired)
            repaired += "]" * max(0, open_brackets) + "}" * max(0, open_braces)
            # Re-fix trailing commas after repair
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

        # All attempts failed
        logger.warning(f"[{self.name}] JSON parse failed after all repair attempts; returning raw text")
        return {"raw_response": text[:2000], "parse_error": "All JSON repair attempts failed"}

    # ── Citation builder ──────────────────────────────────────────────────────

    def _build_citation(
        self,
        title:          str,
        authors:        List[str],
        journal:        str,
        year:           int,
        pmid:           Optional[str]  = None,
        doi:            Optional[str]  = None,
        evidence_grade: EvidenceGrade  = EvidenceGrade.GRADE_3,
        trial_name:     Optional[str]  = None,
        n_patients:     Optional[int]  = None,
        key_finding:    str            = "",
    ) -> Citation:
        return Citation(
            pmid=pmid, title=title, authors=authors, journal=journal,
            year=year, doi=doi, evidence_grade=evidence_grade,
            trial_name=trial_name, n_patients=n_patients, key_finding=key_finding,
        )

    # ── Reflection ────────────────────────────────────────────────────────────

    def reflect(
        self,
        initial_output: Dict[str, Any],
        patient:        PatientProfile,
        critique_prompt:str,
    ) -> Dict[str, Any]:
        """Self-critique and improve the initial output (Reflection design pattern)."""
        logger.info(f"[{self.name}] Reflecting on initial output…")

        reflection_system = f"""
You are a critical medical AI reviewer auditing output from {self.name}.
Identify weaknesses, missing evidence, safety concerns, and logical errors
in medical recommendations for TNBC. Be rigorous and constructive.
"""
        critique_user = f"""
Initial agent output to review:
{json.dumps(initial_output, indent=2, default=str)[:3000]}

Patient context:
- Stage: {patient.stage}
- Genomics: {json.dumps(patient.genomics, indent=2)}
- Receptor status: {json.dumps(patient.receptor_status, indent=2)}

Critique dimensions:
{critique_prompt}

Return JSON:
{{
  "critique": {{
    "strengths": ["..."],
    "weaknesses": ["..."],
    "missing_evidence": ["..."],
    "safety_concerns": ["..."],
    "score": 0.0
  }},
  "improved_output": {{ ...revised version... }}
}}
"""
        response = self._call_llm(
            user_prompt   = critique_user,
            system_prompt = reflection_system,
            call_type     = "reflection",
        )
        result = self._parse_json_response(response)
        score  = result.get("critique", {}).get("score", 0.0)
        logger.info(f"[{self.name}] Reflection score: {score:.3f}")

        improved = result.get("improved_output", initial_output)
        improved["_reflection_applied"] = True
        improved["_reflection_score"]   = score
        improved["_critique"]           = result.get("critique", {})
        return improved

    # ── Patient summary helper ────────────────────────────────────────────────

    def _patient_summary_for_prompt(self, patient: PatientProfile) -> str:
        genomic_highlights = [
            f"  {g}: {v}"
            for g, v in patient.genomics.items()
            if g in (
                "BRCA1","BRCA2","TP53","PIK3CA","PTEN","PALB2","ATM",
                "tumor_mutational_burden","TNBC_subtype",
                "homologous_recombination_deficiency",
            )
        ]
        return f"""
PATIENT PROFILE SUMMARY
=======================
ID:         {patient.patient_id}
Age:        {patient.age} | Stage: {patient.stage} | TNM: {patient.tnm}
Receptor:   ER={patient.receptor_status.get('ER','N/A')} | PR={patient.receptor_status.get('PR','N/A')} | HER2={patient.receptor_status.get('HER2','N/A')}
PD-L1 CPS: {patient.receptor_status.get('PD_L1_CPS','N/A')}
Ki-67:      {patient.receptor_status.get('Ki67','N/A')}
Genomics:
{chr(10).join(genomic_highlights)}
Pathology:  TILs={patient.pathology.get('stromal_TILs_percent','N/A')}% | LVI={patient.pathology.get('lymphovascular_invasion','N/A')}
Prior Tx:   {patient.prior_treatments or 'None (treatment-naïve)'}
"""

    # ── Message factory ───────────────────────────────────────────────────────

    def _make_message(
        self,
        content:       Dict[str, Any],
        citations:     Optional[List[Citation]] = None,
        confidence:    float = 0.0,
        requires_human:bool  = False,
    ) -> AgentMessage:
        # Attach a snapshot of this agent's token usage to the message
        agent_calls = [
            c.to_dict() for c in self._tracker.all_calls
            if c.agent_name == self.name
        ]
        token_snapshot = {
            "agent":         self.name,
            "calls":         len(agent_calls),
            "total_input":   sum(c["tokens"]["input"]  for c in agent_calls),
            "total_output":  sum(c["tokens"]["output"] for c in agent_calls),
            "total_tokens":  sum(c["tokens"]["total"]  for c in agent_calls),
            "total_cost_usd":round(sum(c["cost_usd"]["total"] for c in agent_calls), 6),
        }
        return AgentMessage(
            sender               = self.name,
            content              = content,
            citations            = citations or self.citations,
            confidence           = confidence,
            requires_human_review= requires_human,
            token_usage          = token_snapshot,
        )

    # ── Internal log ─────────────────────────────────────────────────────────

    def _log_run(self, action: str, **kwargs) -> None:
        self.run_log.append({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "agent":     self.name,
            "action":    action,
            **kwargs,
        })

    def __repr__(self) -> str:
        return f"<Agent name='{self.name}' status='{self.status.value}' id='{self.agent_id}'>"

