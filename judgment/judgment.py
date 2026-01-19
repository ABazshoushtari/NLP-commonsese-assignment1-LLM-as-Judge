from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# =============================
# Output schema (your criteria)
# =============================
class JudgeResult(BaseModel):
    factual_consistency_1to5: int = Field(description="1=hallucinations/contradictions, 5=fully faithful")
    clarity_1to5: int = Field(description="1=unclear, 5=very clear")
    keypoints_coverage_1to5: int = Field(description="1=misses most key points, 5=covers main key points")
    overall_1to10: int = Field(description="Overall 1-10 consistent with above")
    hallucination_flags: List[str] = Field(default_factory=list)
    missing_key_points: List[str] = Field(default_factory=list)
    explanation: str = Field(description="3-6 sentences, concrete justification")


SYSTEM_INSTRUCTIONS = """You are an expert evaluator of summaries.

Evaluate the candidate summary ONLY using the source document.

Criteria:
- factual_consistency: penalize unsupported claims or contradictions
- clarity: readability and organization
- keypoints_coverage: captures the main points in the source

Important:
- Do NOT reward/penalize formatting alone (e.g., bullet points) unless it changes clarity.
Return ONLY valid JSON matching the provided schema.
"""

USER_TEMPLATE = """SOURCE DOCUMENT:
---
{doc}
---

CANDIDATE SUMMARY:
---
{summary}
---

Return the evaluation as JSON.
"""


def build_prompt(doc: str, summary: str) -> str:
    return USER_TEMPLATE.format(doc=(doc or "").strip(), summary=(summary or "").strip())


def extract_json(text: str) -> str:
    """Remove fences; extract first {...} block if extra text exists."""
    text = (text or "").strip()
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return m.group(0) if m else text


# =============================
# Judge class (config-driven)
# =============================
class Judge:
    """
    Config example:
      {"provider":"gemini", "name":"GeminiFlash", "model":"gemini-2.5-flash", "temperature":0.0, "max_output_tokens":512}
      {"provider":"openai", "name":"GPT4oMini",  "model":"gpt-4o-mini",      "temperature":0.0, "max_output_tokens":512}
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.provider: str = cfg["provider"]
        self.name: str = cfg["name"]
        self.model: str = cfg["model"]
        self.temperature: float = float(cfg.get("temperature", 0.0))
        self.max_output_tokens: int = int(cfg.get("max_output_tokens", 512))

        self._call_llm: Callable[[str], str] = self._build_call_fn()

    def _build_call_fn(self) -> Callable[[str], str]:
        if self.provider == "gemini":
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key) if api_key else genai.Client()

            def _call(prompt: str) -> str:
                resp = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "system_instruction": SYSTEM_INSTRUCTIONS,
                        "temperature": self.temperature,
                        "max_output_tokens": self.max_output_tokens,
                        "response_mime_type": "application/json",
                        "response_json_schema": JudgeResult.model_json_schema(),
                    },
                )
                return resp.text or ""

            return _call

        if self.provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

            def _call(prompt: str) -> str:
                messages = [
                    {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                    {"role": "user", "content": prompt},
                ]
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_output_tokens,
                )
                return resp.choices[0].message.content or ""

            return _call

        raise ValueError(f"Unknown provider: {self.provider}")

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type(Exception),
    )
    def judge(self, doc: str, summary: str) -> JudgeResult:
        prompt = build_prompt(doc, summary)
        raw = self._call_llm(prompt)
        js = extract_json(raw)

        try:
            return JudgeResult.model_validate_json(js)
        except Exception:
            return JudgeResult(**json.loads(js))
