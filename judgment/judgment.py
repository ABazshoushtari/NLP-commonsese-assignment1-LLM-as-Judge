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
    factual_consistency_1to5: int = Field(ge=1, le=5, description="1=hallucinations/contradictions, 5=fully faithful")
    clarity_1to5: int = Field(ge=1, le=5, description="1=unclear, 5=very clear")
    keypoints_coverage_1to5: int = Field(ge=1, le=5, description="1=misses most key points, 5=covers main key points")
    overall_1to5: int = Field(ge=1, le=5, description="Overall 1-5, approximately average of above subscores")
    hallucination_flags: List[str] = Field(default_factory=list)
    missing_key_points: List[str] = Field(default_factory=list)
    explanation: str = Field(description="3-6 sentences, concrete justification")


SYSTEM_INSTRUCTIONS = """You are an expert evaluator of summaries. Be CRITICAL and DISCRIMINATING in your evaluation.

Evaluate the candidate summary ONLY using the source document. Be balanced, fair and a little strict about the criteria scoring in your evaluation. Don't be too lenient or too strict.

Criteria (use these EXACT field names):
- factual_consistency_1to5: 1=major hallucinations, 2=some errors, 3=mostly accurate, 4=very accurate, 5=perfect (integer 1-5)
- clarity_1to5: 1=confusing, 2=unclear, 3=acceptable, 4=clear, 5=exceptionally clear (integer 1-5)
- keypoints_coverage_1to5: Does the summary include WHO, WHAT, WHERE, WHEN, WHY? key points should be the main points of the document and not the minor details
    1=misses most facts, 2=misses several critical facts, 3=captures main facts, 
    4=comprehensive coverage, 5=complete with all relevant details (integer 1-5)
- overall_1to5: overall quality score, approximately the AVERAGE of the three subscores above, rounded to nearest integer (integer 1-5)
  Example: if subscores are 3,4,3 → average=3.3 → overall=3
  Example: if subscores are 4,4,5 → average=4.3 → overall=4
- hallucination_flags: list of ANY unsupported claims (empty list [] if none)
- missing_key_points: list of ANY omitted important information (empty list [] if none)
- explanation: 3-6 sentences with concrete justification, mention SPECIFIC issues

Important:
- BE CRITICAL - not all summaries deserve perfect scores
- Look for SPECIFIC flaws in factual accuracy, completeness, or clarity
- A score of 3/5 is ACCEPTABLE, not bad - this should be the most common score
- Do NOT reward/penalize formatting alone (e.g., bullet points) unless it changes clarity
- Use the EXACT field names shown above
- Return ONLY valid JSON matching the provided schema
"""

USER_TEMPLATE = """SOURCE DOCUMENT:
---
{doc}
---

CANDIDATE SUMMARY:
---
{summary}
---

Evaluate the summary and return ONLY a JSON object (no other text) with these fields:
factual_consistency_1to5 (integer 1-5)
clarity_1to5 (integer 1-5)
keypoints_coverage_1to5 (integer 1-5)
overall_1to5 (integer 1-5, approximately average of above subscores)
hallucination_flags (list of strings, empty array if none)
missing_key_points (list of strings, empty array if none)
explanation (string, 3-6 sentences with specific justification)
"""


def build_prompt(doc: str, summary: str) -> str:
    return USER_TEMPLATE.format(doc=(doc or "").strip(), summary=(summary or "").strip())


def extract_json(text: str) -> str:
    """Remove fences; extract first {...} block if extra text exists."""
    text = (text or "").strip()
    
    # Remove markdown code fences
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```\s*", "", text).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    
    # Remove leading/trailing quotes that shouldn't be there
    # (Handles case where LLM wraps entire response in quotes)
    if text.startswith('"') and '{' in text:
        # Find the actual JSON start
        json_start = text.find('{')
        if json_start > 0:
            text = text[json_start:]
    elif text.startswith("'") and '{' in text:
        json_start = text.find('{')
        if json_start > 0:
            text = text[json_start:]
    
    # Try to extract JSON object
    m = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, flags=re.DOTALL)
    if m:
        extracted = m.group(0)
        # Unescape any escaped quotes within the JSON
        extracted = extracted.replace('\\"', '"')
        return extracted
    
    # If no curly braces found, return the text as-is
    return text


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
        self.max_output_tokens: int = int(cfg.get("max_output_tokens", 768))

        self._call_llm: Callable[[str], str] = self._build_call_fn()

    def _build_call_fn(self) -> Callable[[str], str]:
        if self.provider == "gemini":
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key) if api_key else genai.Client()

            def _call(prompt: str) -> str:
                # Use higher token limit for Gemini to avoid truncation
                # 4096 needed for complex cases with long missing_key_points lists
                max_tokens = max(self.max_output_tokens, 4096)
                
                resp = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "system_instruction": SYSTEM_INSTRUCTIONS,
                        "temperature": self.temperature,
                        "max_output_tokens": max_tokens,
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
                    response_format={"type": "json_object"}
                )
                return resp.choices[0].message.content or ""

            return _call

        if self.provider == "openrouter":
            from openai import OpenAI
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY")
            )

            def _call(prompt: str) -> str:
                # Gemma 3 models don't support separate system role
                # Combine system + user into single user message (like in the notebook)
                if 'gemma-3' in self.model.lower():
                    combined_prompt = f"{SYSTEM_INSTRUCTIONS}\n\n{prompt}"
                    messages = [
                        {"role": "user", "content": combined_prompt}
                    ]
                else:
                    # Other models support system instructions
                    messages = [
                        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": prompt},
                    ]
                
                try:
                    resp = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_output_tokens,
                        response_format={"type": "json_object"}
                    )
                except Exception:
                    # Some OpenRouter models don't support response_format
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
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type(Exception),
    )
    def judge(self, doc: str, summary: str) -> JudgeResult:
        prompt = build_prompt(doc, summary)
        raw = self._call_llm(prompt)
        js = extract_json(raw)

        # Try multiple parsing strategies
        try:
            # Strategy 1: Direct Pydantic validation
            return JudgeResult.model_validate_json(js)
        except Exception as e1:
            try:
                # Strategy 2: Parse JSON and map old field names
                data = json.loads(js)
                
                # Map old field names to new ones if needed
                field_mapping = {
                    'factual_consistency': 'factual_consistency_1to5',
                    'clarity': 'clarity_1to5',
                    'keypoints_coverage': 'keypoints_coverage_1to5',
                    'overall': 'overall_1to5',
                    'overall_score': 'overall_1to5',
                    'overall_1to10': 'overall_1to5',  # Map old 1-10 scale to new 1-5 scale
                }
                
                mapped_data = {}
                for old_key, new_key in field_mapping.items():
                    if old_key in data and new_key not in data:
                        mapped_data[new_key] = data[old_key]
                
                # Merge mapped fields with original data
                data.update(mapped_data)
                
                # Ensure required fields have defaults if missing
                data.setdefault('hallucination_flags', [])
                data.setdefault('missing_key_points', [])
                data.setdefault('explanation', 'No explanation provided')
                
                return JudgeResult(**data)
            except Exception as e2:
                # Strategy 3: Clean and retry
                try:
                    # Remove any leading/trailing whitespace and quotes
                    cleaned = js.strip().strip('"').strip("'")
                    data = json.loads(cleaned)
                    
                    # Apply field mapping
                    for old_key, new_key in field_mapping.items():
                        if old_key in data and new_key not in data:
                            data[new_key] = data[old_key]
                    
                    data.setdefault('hallucination_flags', [])
                    data.setdefault('missing_key_points', [])
                    data.setdefault('explanation', 'No explanation provided')
                    
                    return JudgeResult(**data)
                except Exception as e3:
                    # All strategies failed, provide detailed error
                    error_msg = (
                        f"Failed to parse LLM response after 3 attempts.\n"
                        f"Error 1 (Pydantic): {str(e1)[:100]}\n"
                        f"Error 2 (JSON+mapping): {str(e2)[:100]}\n"
                        f"Error 3 (Cleaned): {str(e3)[:100]}\n"
                        f"Raw response (first 200 chars): {raw[:200]}\n"
                        f"Extracted JSON (first 200 chars): {js[:200]}"
                    )
                    raise Exception(error_msg)
