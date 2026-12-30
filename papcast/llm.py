"""Optional LLM-assisted forecasting — Open division only.

The Reproducible division forbids hosted model APIs.  The default pipeline
never imports or calls anything here; these helpers exist for the Open
division where any model/API is allowed.  They build a strict-JSON prompt
from a question and a PAP excerpt and parse the answer into a
:class:`~papcast.schema.Forecast`.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Optional

from .schema import Forecast, Question

PROMPT_TEMPLATE = """You are an expert social-science methodologist forecasting the result of a pre-registered randomized controlled trial (RCT) before its result is public.

Your task: give a calibrated probability distribution for the estimate the trial's paper will report, in the question's unit.

Question:
{question}

Unit: {unit}
Outcome: {outcome}
Treatment contrast: {treatment_contrast}
Population: {population}
Follow-up: {follow_up}
Estimand: {estimand}

Pre-analysis plan excerpt (may be truncated):
{pap_excerpt}

Think about: (1) the sign and plausible magnitude of the effect in this unit; (2) how uncertain the design leaves the result (sample size, attrition, measurement, compliance, subgroup split); (3) typical effect sizes for this outcome domain and treatment type; (4) publication/reporting likelihood.

Return ONLY a JSON object with exactly these keys:
{{"median": <number in the question's unit>, "sd": <positive number in the question's unit>, "direction": "positive"|"negative"|"null", "p_report": <0-1>, "reason": "<one short sentence>"}}
"""


def build_prompt(question: Question, pap_excerpt: str = "", max_chars: int = 6000) -> str:
    excerpt = (pap_excerpt or "")[:max_chars]
    return PROMPT_TEMPLATE.format(
        question=question.question or "",
        unit=question.unit or "",
        outcome=question.outcome or "",
        treatment_contrast=question.treatment_contrast or "",
        population=question.population or "",
        follow_up=question.follow_up or "",
        estimand=question.estimand or "",
        pap_excerpt=excerpt or "(not provided)",
    )


def parse_llm_forecast(text: str) -> Dict[str, Any]:
    """Extract the first JSON object from a model response."""
    if not text:
        raise ValueError("empty response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    depth = 0
    end = -1
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        raise ValueError("unbalanced JSON object")
    obj = json.loads(cleaned[start : end + 1])
    if "median" not in obj or "sd" not in obj:
        raise ValueError("JSON must contain 'median' and 'sd'")
    try:
        median = float(obj["median"])
        sd = float(obj["sd"])
    except (TypeError, ValueError) as exc:
        raise ValueError("median and sd must be numeric") from exc
    if not math.isfinite(median) or not math.isfinite(sd) or sd <= 0:
        raise ValueError("median must be finite and sd must be positive")
    direction = str(obj.get("direction", "null")).lower()
    if direction not in ("positive", "negative", "null"):
        direction = "null"
    p_report = obj.get("p_report")
    try:
        p_report = float(p_report) if p_report is not None else None
        if p_report is not None and not (0.0 <= p_report <= 1.0):
            p_report = None
    except (TypeError, ValueError):
        p_report = None
    return {
        "median": median,
        "sd": sd,
        "direction": direction,
        "p_report": p_report,
        "reason": str(obj.get("reason", ""))[:500],
    }


def forecast_from_response(text: str, df: float = 5.0) -> Forecast:
    parsed = parse_llm_forecast(text)
    return Forecast(
        mu=parsed["median"],
        sigma=parsed["sd"],
        family="t",
        df=df,
        rationale={"model": "llm", "parsed": parsed},
    )


def combine_with_prior(llm_median: float, llm_sd: float, prior_mu: float, prior_sigma: float,
                       weight_llm: float = 0.6) -> tuple:
    """Precision-weighted blend of an LLM forecast and the deterministic prior."""
    w = min(max(float(weight_llm), 0.0), 1.0)
    v_llm = max(llm_sd * llm_sd, 1e-12)
    v_prior = max(prior_sigma * prior_sigma, 1e-12)
    prec = w / v_llm + (1.0 - w) / v_prior
    mu = (w * llm_median / v_llm + (1.0 - w) * prior_mu / v_prior) / prec
    sigma = math.sqrt(1.0 / prec)
    return mu, max(sigma, 1e-6)
