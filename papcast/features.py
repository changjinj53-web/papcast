"""Deterministic, auditable feature extraction from question fields and PAPs.

Every feature here is a transparent keyword or regex rule so that the
Reproducible-division pipeline runs offline with no learned components.
The optional LLM feature extractor in ``llm.py`` is for the Open division
only and is never called by the default pipeline.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .schema import OUTCOME_DOMAINS, SCALES, TREATMENT_DOMAINS, Question

# ---------------------------------------------------------------------------
# Keyword lexicons
# ---------------------------------------------------------------------------

_OUTCOME_KEYWORDS: Dict[str, List[str]] = {
    "mental_health": [
        "mental health",
        "depression",
        "depressive",
        "anxiety",
        "stress",
        "well-being",
        "wellbeing",
        "psychological distress",
        "self-esteem",
        "happiness",
        "life satisfaction",
        "loneliness",
    ],
    "health": [
        "health",
        "mortality",
        "morbidity",
        "vaccin",
        "immuniz",
        "disease",
        "hospital",
        "clinic",
        "diarrh",
        "malaria",
        "hiv",
        "nutrition",
        "stunting",
        "anemi",
        "anaemi",
        "bmi",
        "blood pressure",
        "infection",
        "screening",
        "medical",
        "medicine",
        "sanitation",
        "water quality",
        "handwashing",
        "antenatal",
        "skilled birth",
        "breastfeeding",
    ],
    "education": [
        "education",
        "school",
        "learning",
        "test score",
        "exam",
        "enroll",
        "enrol",
        "attendance",
        "literacy",
        "numeracy",
        "math",
        "reading",
        "dropout",
        "tutoring",
        "teacher",
        "classroom",
        "homework",
        "grade",
        "cognitive",
        "achievement",
    ],
    "consumption": [
        "consumption",
        "expenditure",
        "spending",
        "food security",
        "diet",
        "calorie",
        "assets",
        "wealth",
        "poverty",
        "standard of living",
        "housing",
        "electricity",
        "durable",
        "food consumption",
    ],
    "income": [
        "income",
        "earnings",
        "wage",
        "salary",
        "profit",
        "revenue",
        "sales",
        "remittance",
        "business income",
        "output value",
        "turnover",
    ],
    "labor": [
        "employ",
        "labour",
        "labor",
        "job",
        "work hours",
        "occupation",
        "unemploy",
        "self-employment",
        "child labor",
        "child labour",
        "working hours",
        "job search",
        "migration for work",
    ],
    "agriculture": [
        "agricultur",
        "farm",
        "crop",
        "yield",
        "fertilizer",
        "fertiliser",
        "irrigation",
        "livestock",
        "seed",
        "harvest",
        "land",
        "fisher",
        "pastoral",
        "planting",
    ],
    "empowerment": [
        "empower",
        "gender",
        "women",
        "women's",
        "decision-making",
        "domestic violence",
        "intimate partner",
        "intra-household",
        "bargaining",
        "girl",
        "female",
        "gender-based",
    ],
    "finance": [
        "saving",
        "savings",
        "credit",
        "loan",
        "insurance",
        "bank",
        "debt",
        "microfinance",
        "financial inclusion",
        "mobile money",
        "account",
        "borrow",
        "borrowing",
        "interest rate",
    ],
    "political": [
        "political",
        "vote",
        "voting",
        "election",
        "civic",
        "participation",
        "trust",
        "social capital",
        "collective action",
        "protest",
        "petition",
        "accountability",
        "governance",
        "corruption",
        "tax compliance",
    ],
    "crime": [
        "crime",
        "violence",
        "safety",
        "police",
        "theft",
        "harassment",
        "assault",
        "victim",
        "delinquen",
        "intimate partner violence",
        "crime reporting",
    ],
    "technology": [
        "technology",
        "mobile",
        "internet",
        "digital",
        "phone",
        "sms",
        "broadband",
        "computer",
        "device",
        "social media",
        "ict",
        "app adoption",
        "smartphone",
    ],
    "migration": [
        "migration",
        "migrate",
        "mobility",
        "relocation",
        "refugee",
        "displacement",
        "remittance receipt",
    ],
    "fertility": [
        "fertility",
        "birth",
        "contracept",
        "family planning",
        "pregnan",
        "childbearing",
        "fertility intention",
    ],
}

_TREATMENT_KEYWORDS: Dict[str, List[str]] = {
    "cash": [
        "cash transfer",
        "cash grant",
        "unconditional cash",
        "conditional cash",
        "cash",
        "voucher",
        "subsidy",
        "transfer payment",
        "money transfer",
        "grant",
        "stipend",
        "social assistance",
    ],
    "in_kind": [
        "in-kind",
        "in kind",
        "food distribution",
        "food aid",
        "seed",
        "fertilizer",
        "fertiliser",
        "asset transfer",
        "livestock",
        "commodity",
        "goods",
        "kit",
        "school supplies",
        "bednet",
        "bed net",
        "product",
    ],
    "credit_savings": [
        "microfinance",
        "credit",
        "loan",
        "savings",
        "saving account",
        "borrowing",
        "insurance",
        "mobile money",
        "bank account",
        "financial product",
    ],
    "training_education": [
        "training",
        "workshop",
        "education program",
        "educational program",
        "lesson",
        "coaching",
        "mentor",
        "school-based",
        "curriculum",
        "pedagog",
        "teaching",
        "tutoring",
        "orientation",
        "vocational",
        "skills",
        "parenting program",
        "schooling",
    ],
    "health": [
        "vaccin",
        "immuniz",
        "health worker",
        "health facility",
        "health insurance",
        "health intervention",
        "health program",
        "clinic",
        "deworming",
        "supplement",
        "medical",
        "therapy",
        "counseling",
        "counselling",
        "testing",
        "hiv",
        "malaria",
        "condom",
    ],
    "psych_social": [
        "psycholog",
        "mindset",
        "growth mindset",
        "self-affirmation",
        "goal setting",
        "goal-setting",
        "social norm",
        "encourag",
        "motivat",
        "aspiration",
        "stress management",
        "psychotherapy",
        "nudge",
        "reminder",
        "behavioral",
        "behavioural",
    ],
    "information": [
        "information",
        "awareness",
        "campaign",
        "messag",
        "text message",
        "sms",
        "feedback",
        "label",
        "scorecard",
        "advertis",
        "brochure",
        "leaflet",
        "report card",
    ],
    "policy": [
        "policy",
        "law",
        "regulation",
        "ban",
        "tax",
        "tariff",
        "reform",
        "mandate",
        "quota",
        "legislation",
        "enforcement",
        "license",
        "licence",
        "fee",
        "price",
        "subsidy reform",
    ],
    "community": [
        "community",
        "collective",
        "community participation",
        "community-driven",
        "local committee",
        "accountability",
        "monitoring",
        "audit",
        "citizen",
        "assembly",
        "group meeting",
        "village",
    ],
    "technology": [
        "mobile app",
        "digital",
        "internet",
        "device",
        "technology",
        "platform",
        "online",
        "software",
        "ai ",
        "automation",
        "telehealth",
        "e-learning",
        "computer",
    ],
}

_ESTIMAND_RULES: List[Tuple[str, List[str]]] = [
    ("interaction", ["interaction", "difference between", "difference in", "differential effect", "moderated"]),
    ("subgroup", ["subgroup", "heterogeneous", "heterogeneity", "within subgroup", "by subgroup"]),
    ("late", ["local average treatment effect", "lare", "late ", "complier", "instrumental variable", "iv "]),
    ("att", ["treatment on the treated", "on the treated", "att", "effect of treatment on"]),
    ("itt", ["intent-to-treat", "intention-to-treat", "intent to treat", "intention to treat", "itt"]),
]

_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "eighteen": 18,
    "twenty-four": 24,
    "twenty four": 24,
    "thirty-six": 36,
    "thirty six": 36,
    "forty-eight": 48,
    "forty eight": 48,
}

_UNIT_MONTHS = {
    "year": 12.0,
    "years": 12.0,
    "yr": 12.0,
    "month": 1.0,
    "months": 1.0,
    "mo": 1.0,
    "week": 1.0 / 4.345,
    "weeks": 1.0 / 4.345,
    "day": 1.0 / 30.44,
    "days": 1.0 / 30.44,
    "hour": 0.0,
    "hours": 0.0,
    "minute": 0.0,
    "minutes": 0.0,
}

_GROUP_KEYWORDS = [
    "women",
    "men",
    "girls",
    "boys",
    "children",
    "youth",
    "adolescents",
    "students",
    "households",
    "farmers",
    "workers",
    "parents",
    "mothers",
    "fathers",
    "teachers",
    "citizens",
    "voters",
    "migrants",
    "entrepreneurs",
    "smallholders",
    "subgroup",
    "low-income",
    "rural",
    "urban",
]


@dataclass
class QuestionFeatures:
    """Deterministic features of one forecasting question."""

    scale: str = "other"
    scale_ragged: str = ""  # raw unit string, kept for audit
    outcome_domain: str = "other"
    treatment_domain: str = "other"
    estimand_type: str = "other"
    follow_up_months: Optional[float] = None
    unspecified: int = 0
    has_definitions: bool = False
    subgroup_population: bool = False
    n_words: int = 0
    magnitude_hint: Optional[float] = None
    span_hint: Optional[float] = None
    sample_size: Optional[int] = None
    pap_chars: int = 0
    direction_hint: Optional[str] = None
    matched_terms: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scale": self.scale,
            "outcome_domain": self.outcome_domain,
            "treatment_domain": self.treatment_domain,
            "estimand_type": self.estimand_type,
            "follow_up_months": self.follow_up_months,
            "unspecified": self.unspecified,
            "has_definitions": self.has_definitions,
            "subgroup_population": self.subgroup_population,
            "n_words": self.n_words,
            "magnitude_hint": self.magnitude_hint,
            "span_hint": self.span_hint,
            "sample_size": self.sample_size,
            "pap_chars": self.pap_chars,
            "direction_hint": self.direction_hint,
        }


# ---------------------------------------------------------------------------
# Scale classification
# ---------------------------------------------------------------------------

_CURRENCY_SYMBOLS = (
    "$",
    "usd",
    "us$",
    "dollar",
    "eur",
    "€",
    "gbp",
    "£",
    "won",
    "₩",
    "krw",
    "inr",
    "₹",
    "kes",
    "ugx",
    "ghs",
    "ngn",
    "zar",
    "php",
    "idr",
    "vnd",
    "currency",
    "rial",
    "peso",
    "rand",
    "cedi",
    "birr",
    "shilling",
    "naira",
    "taka",
    "rupiah",
    "rupee",
    "reais",
    "real",
    "sol",
    "soles",
)


def classify_scale(unit: str) -> str:
    """Map a free-text ``unit`` column to one of :data:`schema.SCALES`."""
    u = (unit or "").lower().strip()
    if not u:
        return "other"
    if any(
        k in u
        for k in (
            "standard deviation",
            "standardized",
            "standardised",
            "z-score",
            "z score",
            "cohen",
            "effect size",
            "sd unit",
            " sd",
        )
    ):
        return "standardized"
    if any(
        k in u
        for k in (
            "percentage point",
            "percentage-point",
            "percent point",
            "per cent point",
            " pp",
            "pp ",
            "(pp)",
            "p.p.",
            "pct point",
            "perc. point",
        )
    ):
        return "pp"
    if any(
        k in u
        for k in (
            "odds ratio",
            "risk ratio",
            "relative risk",
            "hazard ratio",
            "rate ratio",
            "incidence rate ratio",
            "ratio",
            "times more",
            "multiple of",
        )
    ):
        return "ratio"
    if any(sym in u for sym in _CURRENCY_SYMBOLS):
        return "currency"
    if any(
        k in u
        for k in (
            "log point",
            "log-point",
            "log points",
            "percent change",
            "% change",
            "percentage change",
            "elasticity",
            "growth rate",
        )
    ):
        return "logpoints"
    if any(
        k in u
        for k in (
            "proportion",
            "probability",
            "share",
            "fraction",
            "prevalence",
            "rate (0",
            "rate, 0",
        )
    ) or re.search(r"\b0\s*[-–]\s*1\b", u) or "0 to 1" in u:
        return "proportion"
    if "%" in u or "percent" in u or "per cent" in u:
        # A unit written simply as "%" or "percent of ..." is a percentage
        # of a baseline; a treatment effect on it is in percentage points.
        return "pp"
    if any(
        k in u
        for k in (
            "likert",
            "index",
            "score",
            "points",
            "point",
            "scale",
            "iq",
            "rank",
            "grade level",
            "knowledge",
            "attitude",
        )
    ):
        return "index"
    if re.search(r"per\s+(hour|minute|second)\b|km/h|kmh", u):
        return "other"
    if any(
        k in u
        for k in (
            "days",
            "day",
            "weeks",
            "week",
            "months",
            "month",
            "hours",
            "hour",
            "minutes",
            "times",
            "visits",
            "visit",
            "count",
            "number of",
            "years",
            "year",
            "trips",
            "meals",
            "sessions",
            "children",
            "births",
            "years of schooling",
            "kg",
            "kilogram",
            "tonnes",
            "tons",
            "hectare",
            "ha",
            "litres",
            "liters",
        )
    ):
        return "count"
    return "other"


# ---------------------------------------------------------------------------
# Domain classification
# ---------------------------------------------------------------------------


def _match_domain(text: str, lexicon: Dict[str, List[str]]) -> Tuple[str, List[str]]:
    """Return the domain with the most keyword hits (ties: lexicon order)."""
    t = f" {text.lower()} "
    best_domain = "other"
    best_hits: List[str] = []
    for domain, keywords in lexicon.items():
        hits = [kw for kw in keywords if kw in t]
        if len(hits) > len(best_hits):
            best_domain, best_hits = domain, hits
    return best_domain, best_hits


def classify_outcome_domain(outcome: str, question: str = "") -> Tuple[str, List[str]]:
    """Outcome domain: prefer the ``outcome`` column, fall back to the question."""
    text = outcome or ""
    if len(text.strip()) >= 3:
        domain, hits = _match_domain(text, _OUTCOME_KEYWORDS)
        if domain != "other":
            return domain, hits
    return _match_domain(f"{outcome} {question}", _OUTCOME_KEYWORDS)


def classify_treatment_domain(contrast: str, question: str = "") -> Tuple[str, List[str]]:
    text = contrast or ""
    if len(text.strip()) >= 3:
        domain, hits = _match_domain(text, _TREATMENT_KEYWORDS)
        if domain != "other":
            return domain, hits
    return _match_domain(f"{contrast} {question}", _TREATMENT_KEYWORDS)


def classify_estimand(estimand: str, question: str = "") -> str:
    # Normalise hyphens so "treatment-on-the-treated" matches its spaced phrase.
    e = " " + (estimand or "").lower().replace("-", " ") + " "
    for name, needles in _ESTIMAND_RULES:
        if any(n in e for n in needles):
            return name
    q = " " + (question or "").lower().replace("-", " ") + " "
    for name, needles in _ESTIMAND_RULES:
        if any(n in q for n in needles):
            return name
    return "other"


# ---------------------------------------------------------------------------
# Follow-up parsing
# ---------------------------------------------------------------------------

_NUM_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|\+)?\s*(year|years|yr|month|months|mo|week|weeks|day|days|hour|hours|minute|minutes)\b",
    re.IGNORECASE,
)
_WORD_UNIT_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|eighteen|twenty[- ]four|thirty[- ]six|forty[- ]eight)[- ]?(year|years|month|months|week|weeks|day|days)\b",
    re.IGNORECASE,
)
_ENDOGLIN_RE = re.compile(r"endline|follow[- ]?up|after\s+(\d+(?:\.\d+)?)\s*(month|year|week)", re.I)


def parse_follow_up(months_text: str, question: str = "") -> Optional[float]:
    """Best-effort conversion of a follow-up phrase to months.

    The ``follow_up`` column is tried first; the question text is only used
    when the column is empty or has no duration.
    """
    for source in (months_text or "", question or ""):
        s = source.lower()
        if not s:
            continue
        m = _NUM_UNIT_RE.search(s)
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit in _UNIT_MONTHS:
                return round(val * _UNIT_MONTHS[unit], 4)
        m = _WORD_UNIT_RE.search(s)
        if m:
            word = re.sub(r"\s+", "-", m.group(1).lower())
            word = word.replace("-", " ") if word not in _WORD_NUMBERS else word
            val = _WORD_NUMBERS.get(word) or _WORD_NUMBERS.get(word.replace(" ", "-"))
            unit = m.group(2).lower()
            if val is not None and unit in _UNIT_MONTHS:
                return round(float(val) * _UNIT_MONTHS[unit], 4)
    return None


def count_unspecified(*texts: str) -> int:
    joined = " ".join(t for t in texts if t).lower()
    return joined.count("not specified") + joined.count("unspecified")


# ---------------------------------------------------------------------------
# Numeric hints
# ---------------------------------------------------------------------------

_MONEY_RES = [
    re.compile(
        r"(?:usd|us\$|\$|eur|€|gbp|£|inr|₹|kes|ugx|ghs|ngn|zar|php|idr|vnd|₩|krw)\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:usd|dollars?|euros?|rupees?|shillings?|kwacha|cedis|birr|rand|pesos?|naira|taka)",
        re.IGNORECASE,
    ),
]
_RANGE_RE = re.compile(
    r"(?:from|between|range[sd]?\s*(?:of|from)?|scale\s*(?:of|from)?)\s*(-?\d+(?:\.\d+)?)\s*(?:to|-|–|—)\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_magnitude_hint(scale: str, unit: str, question: str) -> Optional[float]:
    """Largest currency amount mentioned in the question, if any.

    Used only to set the width of the currency prior (a question that
    mentions "USD 1.50 per day" is on a different scale from one that
    mentions "USD 2,000").  Returns ``None`` when no plausible amount is
    found.
    """
    if scale != "currency":
        return None
    best: Optional[float] = None
    text = f"{unit} {question}"
    for rx in _MONEY_RES:
        for m in rx.finditer(text):
            try:
                val = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            if 0.01 <= val <= 1e8:
                best = val if best is None else max(best, val)
    return best


def parse_span_hint(scale: str, unit: str, question: str) -> Optional[float]:
    """Width of a bounded index/scale ("from 0 to 100", "1–5"), if stated."""
    if scale not in ("index", "count", "other"):
        return None
    m = _RANGE_RE.search(f"{unit} {question}")
    if not m:
        return None
    lo, hi = float(m.group(1)), float(m.group(2))
    span = abs(hi - lo)
    if 0.5 <= span <= 1000:
        return span
    return None


def parse_direction_hint(question: str) -> Optional[str]:
    """Detect an explicit polarity sentence such as "higher values indicate ..."."""
    q = question.lower()
    key = "higher values indicat"
    idx = q.find(key)
    if idx < 0:
        idx = q.find("higher values mean")
        if idx < 0:
            return None
    snippet = question[idx : idx + 80].strip()
    return snippet or None


# ---------------------------------------------------------------------------
# Sample size
# ---------------------------------------------------------------------------

_SAMPLE_KEYS = (
    "sample_size",
    "sample size",
    "total_sample",
    "n_total",
    "number_of_participants",
    "number of participants",
    "n",
)


def registry_sample_size(registry: Optional[Dict[str, Any]]) -> Optional[int]:
    if not registry:
        return None
    lowered = {str(k).lower().replace(" ", "_"): v for k, v in registry.items()}
    for key in ("sample_size", "sample_size_total", "total_sample_size", "n_total"):
        if key in lowered:
            val = lowered[key]
            if val is None:
                continue
            nums = re.findall(r"\d[\d,]*", str(val))
            if nums:
                try:
                    n = int(nums[0].replace(",", ""))
                    if 0 < n < 10**8:
                        return n
                except ValueError:
                    pass
    for key, val in lowered.items():
        if "sample" in key and val:
            nums = re.findall(r"\d[\d,]*", str(val))
            if nums:
                try:
                    n = int(nums[0].replace(",", ""))
                    if 0 < n < 10**8:
                        return n
                except ValueError:
                    pass
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _is_subgroup_population(population: str) -> bool:
    p = (population or "").strip().lower()
    if not p:
        return False
    generic = {
        "all",
        "all participants",
        "all sampled households",
        "full sample",
        "all subjects",
        "all respondents",
        "general population",
        "study participants",
        "all sampled individuals",
    }
    if p in generic:
        return False
    if any(k in p for k in _GROUP_KEYWORDS) or len(p.split()) <= 6:
        # A short, non-generic population phrase is treated as a subgroup
        # only if it names a group; short phrases with "all" are not.
        if p.startswith("all ") or "full sample" in p or "whole sample" in p:
            return False
        return any(k in p for k in _GROUP_KEYWORDS)
    return True


def extract_features(
    question: Question,
    registry: Optional[Dict[str, Any]] = None,
    pap_text: Optional[str] = None,
) -> QuestionFeatures:
    """Compute all deterministic features for one question."""
    unit = question.unit or ""
    scale = classify_scale(unit)
    out_domain, out_hits = classify_outcome_domain(question.outcome, question.question)
    trt_domain, trt_hits = classify_treatment_domain(
        question.treatment_contrast, question.question
    )
    estimand = classify_estimand(question.estimand, question.question)
    months = parse_follow_up(question.follow_up, question.question)
    n_unspec = count_unspecified(
        question.question, question.supporting_definitions, question.unit, question.population
    )
    return QuestionFeatures(
        scale=scale,
        scale_ragged=unit,
        outcome_domain=out_domain,
        treatment_domain=trt_domain,
        estimand_type=estimand,
        follow_up_months=months,
        unspecified=n_unspec,
        has_definitions=bool((question.supporting_definitions or "").strip()),
        subgroup_population=_is_subgroup_population(question.population),
        n_words=len((question.question or "").split()),
        magnitude_hint=parse_magnitude_hint(scale, unit, question.question),
        span_hint=parse_span_hint(scale, unit, question.question),
        sample_size=registry_sample_size(registry),
        pap_chars=len(pap_text or ""),
        direction_hint=parse_direction_hint(question.question),
        matched_terms={
            "outcome": out_hits[:5],
            "treatment": trt_hits[:5],
        },
    )


assert set(_OUTCOME_KEYWORDS) | {"other"} == set(OUTCOME_DOMAINS)
assert set(_TREATMENT_KEYWORDS) | {"other"} == set(TREATMENT_DOMAINS)
assert all(classify_scale(u) in SCALES for u in ("", "USD", "percentage points", "SD"))
