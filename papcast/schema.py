"""Shared data structures and competition constants.

The column names mirror the DrivenData page "Problem description"
(competition 317, AI & Social Science Prediction League, accessed 2026-12-30).
They are marked provisional by the organisers and may be finalised when
submissions open in late January 2027.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# --- submission columns -----------------------------------------------------

QUANTILE_COLS: List[str] = ["q025", "q10", "q25", "q50", "q75", "q90", "q975"]
QUANTILE_LEVELS: List[float] = [0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975]
OPTIONAL_SUBMISSION_COLS: List[str] = ["p_abstract", "p_paper"]
SUBMISSION_COLS: List[str] = ["question_id"] + QUANTILE_COLS + OPTIONAL_SUBMISSION_COLS

# --- question columns -------------------------------------------------------

REQUIRED_QUESTION_COLS: List[str] = [
    "question_id",
    "study_id",
    "question",
    "unit",
    "outcome",
    "treatment_contrast",
    "population",
    "follow_up",
    "estimand",
]
OPTIONAL_QUESTION_COLS: List[str] = ["supporting_definitions"]

# --- vocabularies -----------------------------------------------------------

SCALES: tuple = (
    "standardized",
    "pp",
    "proportion",
    "currency",
    "logpoints",
    "ratio",
    "count",
    "index",
    "other",
)

OUTCOME_DOMAINS: tuple = (
    "consumption",
    "income",
    "education",
    "health",
    "mental_health",
    "labor",
    "agriculture",
    "empowerment",
    "finance",
    "political",
    "crime",
    "technology",
    "migration",
    "fertility",
    "other",
)

TREATMENT_DOMAINS: tuple = (
    "cash",
    "credit_savings",
    "in_kind",
    "information",
    "training_education",
    "health",
    "psych_social",
    "policy",
    "community",
    "technology",
    "other",
)

ESTIMAND_TYPES: tuple = ("itt", "att", "late", "subgroup", "interaction", "other")

FAMILIES: tuple = ("t", "normal", "lognormal")


@dataclass
class Question:
    """One forecasting question from ``forecaster_questions.csv``."""

    question_id: str
    study_id: str
    question: str
    unit: str = ""
    outcome: str = ""
    treatment_contrast: str = ""
    population: str = ""
    follow_up: str = ""
    estimand: str = ""
    supporting_definitions: str = ""

    def text(self) -> str:
        return " ".join(
            [
                self.outcome or "",
                self.question or "",
                self.treatment_contrast or "",
                self.population or "",
                self.estimand or "",
                self.supporting_definitions or "",
            ]
        )


@dataclass
class Forecast:
    """A probabilistic forecast ready to be written as seven quantiles.

    ``mu`` and ``sigma`` have the meaning of the chosen family:

    * ``normal`` / ``t`` — location and *standard deviation* in the question unit;
    * ``lognormal`` — log-scale location and log-scale standard deviation
      (the quantiles are ``exp(mu + sigma * z)``).
    """

    mu: float
    sigma: float
    family: str = "t"
    df: float = 5.0
    rationale: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mu = float(self.mu)
        self.sigma = float(self.sigma)
        self.family = str(self.family)
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if not (self.sigma > 0.0):
            raise ValueError(f"sigma must be positive, got {self.sigma!r}")


def pct_interval(level: float) -> tuple:
    """Return the symmetric central quantile pair for a coverage level."""
    tail = (1.0 - level) / 2.0
    return (round(tail, 4), round(1.0 - tail, 4))


Optional  # re-exported for type checkers
