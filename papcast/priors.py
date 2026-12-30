"""Prior library: scale- and domain-aware starting distributions.

The numbers are literature-informed starting points (the typical social
science experiment reports a small positive effect, roughly 0.05–0.12 SD,
with substantial between-study heterogeneity of about 0.15–0.22 SD; e.g.
DellaVigna & Pope 2018; Vivalt 2020; Ashokkumar et al. 2026).  They are
**priors meant to be re-estimated from the 3ie training corpus and the
leaderboard** — not final estimates.  Every multiplier is explicit so the
forecast can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from .features import QuestionFeatures

# (mean, between-question SD) in standard-deviation units
DOMAIN_STANDARDIZED: Dict[str, Tuple[float, float]] = {
    "consumption": (0.12, 0.20),
    "income": (0.10, 0.22),
    "education": (0.12, 0.20),
    "health": (0.08, 0.16),
    "mental_health": (0.10, 0.18),
    "labor": (0.08, 0.18),
    "agriculture": (0.12, 0.22),
    "empowerment": (0.08, 0.16),
    "finance": (0.08, 0.18),
    "political": (0.05, 0.14),
    "crime": (0.05, 0.12),
    "technology": (0.07, 0.16),
    "migration": (0.05, 0.15),
    "fertility": (0.06, 0.15),
    "other": (0.06, 0.18),
}

# Base (mean, SD) per non-standardized scale.
SCALE_BASE: Dict[str, Tuple[float, float]] = {
    "standardized": (0.06, 0.18),  # overwritten by domain prior for this scale
    "pp": (1.2, 3.0),
    "proportion": (0.02, 0.05),
    "currency": (0.0, 10.0),
    "logpoints": (0.02, 0.10),
    "ratio": (0.03, 0.15),  # log scale (median ratio exp(mu))
    "count": (0.0, 1.0),
    "index": (0.0, 1.0),
    "other": (0.0, 1.0),
}

# (mean factor, sigma factor)
TREATMENT_MULT: Dict[str, Tuple[float, float]] = {
    "cash": (1.15, 1.00),
    "credit_savings": (1.00, 1.05),
    "in_kind": (1.05, 1.00),
    "information": (0.80, 0.80),
    "training_education": (1.10, 1.00),
    "health": (1.00, 0.95),
    "psych_social": (0.80, 0.85),
    "policy": (1.00, 1.10),
    "community": (0.90, 0.95),
    "technology": (0.90, 0.90),
    "other": (1.00, 1.00),
}

ESTIMAND_MULT: Dict[str, Tuple[float, float]] = {
    "itt": (1.00, 1.00),
    "att": (1.10, 1.05),
    "late": (1.25, 1.20),
    "subgroup": (0.85, 1.20),
    "interaction": (0.00, 1.40),
    "other": (1.00, 1.15),
}

# Floor on sigma per scale so a forecast never collapses to a point mass.
MIN_SIGMA: Dict[str, float] = {
    "standardized": 0.02,
    "pp": 0.25,
    "proportion": 0.005,
    "currency": 0.5,
    "logpoints": 0.01,
    "ratio": 0.02,
    "count": 0.1,
    "index": 0.1,
    "other": 0.1,
}

_BASE_DOMAIN_MU, _BASE_DOMAIN_SD = DOMAIN_STANDARDIZED["other"]


@dataclass
class Prior:
    """A prior distribution in the question's unit."""

    mu: float
    sigma: float
    family: str = "t"
    df: float = 5.0
    scale: str = "other"
    domain: str = "other"
    factors: Dict[str, float] = field(default_factory=dict)


def domain_factor(outcome_domain: str) -> Tuple[float, float]:
    """Relative (mean, sigma) factor of an outcome domain vs. the 'other' prior."""
    mu, sd = DOMAIN_STANDARDIZED.get(outcome_domain, DOMAIN_STANDARDIZED["other"])
    return mu / _BASE_DOMAIN_MU, sd / _BASE_DOMAIN_SD


def prior_for(f: QuestionFeatures) -> Prior:
    """Build a prior for one question from its deterministic features."""
    factors: Dict[str, float] = {}
    domain = f.outcome_domain if f.outcome_domain in DOMAIN_STANDARDIZED else "other"
    d_mu, d_sd = DOMAIN_STANDARDIZED[domain]

    if f.scale == "standardized":
        mu, sigma = d_mu, d_sd
        factors["domain_mu"] = 1.0
        factors["domain_sigma"] = 1.0
        family, df = "t", 5.0
    elif f.scale == "ratio":
        # Lognormal: mu and sigma are on the log scale.
        base_mu, base_sd = SCALE_BASE["ratio"]
        fm, fs = domain_factor(domain)
        mu = base_mu * fm
        sigma = base_sd * fs
        factors["domain_mu"] = fm
        factors["domain_sigma"] = fs
        family, df = "lognormal", 0.0
    elif f.scale == "currency":
        base_mu, base_sd = SCALE_BASE["currency"]
        fm, fs = domain_factor(domain)
        hint = f.magnitude_hint
        base_mu = 0.0  # sign in currency units depends on the baseline level
        sigma = max(base_sd, 0.4 * hint) if hint else base_sd
        mu = 0.0
        factors["domain_mu"] = 0.0
        factors["domain_sigma"] = fs
        family, df = "t", 5.0
    elif f.scale in ("index", "other"):
        fm, fs = domain_factor(domain)
        if f.span_hint:
            sigma = f.span_hint / 8.0
            mu = 0.04 * f.span_hint * fm
        else:
            sigma = SCALE_BASE[f.scale][1] * fs
            mu = SCALE_BASE[f.scale][0]
        factors["domain_mu"] = fm
        factors["domain_sigma"] = fs
        family, df = "t", 5.0
    elif f.scale == "count":
        fm, fs = domain_factor(domain)
        sigma = SCALE_BASE["count"][1] * fs
        if f.span_hint:
            sigma = max(sigma, f.span_hint / 10.0)
        mu = 0.0
        factors["domain_mu"] = 0.0
        factors["domain_sigma"] = fs
        family, df = "t", 5.0
    else:  # pp, proportion, logpoints, other
        base_mu, base_sd = SCALE_BASE[f.scale]
        fm, fs = domain_factor(domain)
        mu = base_mu * fm
        sigma = base_sd * fs
        factors["domain_mu"] = fm
        factors["domain_sigma"] = fs
        family, df = "t", 5.0

    # --- treatment contrast ------------------------------------------------
    t_mu, t_sd = TREATMENT_MULT.get(f.treatment_domain, TREATMENT_MULT["other"])
    mu *= t_mu
    sigma *= t_sd
    factors["treatment_mu"] = t_mu
    factors["treatment_sigma"] = t_sd

    # --- estimand ----------------------------------------------------------
    e_mu, e_sd = ESTIMAND_MULT.get(f.estimand_type, ESTIMAND_MULT["other"])
    if f.estimand_type == "interaction":
        mu = 0.0
    else:
        mu *= e_mu
    sigma *= e_sd
    factors["estimand_mu"] = e_mu
    factors["estimand_sigma"] = e_sd

    # --- subgroup population ------------------------------------------------
    if f.subgroup_population and f.estimand_type not in ("interaction",):
        mu *= 0.85
        sigma *= 1.15
        factors["subgroup_population"] = 1.15

    # --- follow-up horizon --------------------------------------------------
    months = f.follow_up_months
    if months is not None:
        if months > 48:
            mu *= 0.85
            sigma *= 1.25
            factors["follow_up_sigma"] = 1.25
        elif months > 24:
            mu *= 0.90
            sigma *= 1.15
            factors["follow_up_sigma"] = 1.15
        elif 0.0 < months < 3:
            mu *= 1.05
            sigma *= 0.95
            factors["follow_up_sigma"] = 0.95

    # --- question completeness ----------------------------------------------
    if f.unspecified > 0:
        k = min(f.unspecified, 3)
        sigma *= 1.0 + 0.08 * k
        factors["unspecified_sigma"] = 1.0 + 0.08 * k
    if not f.has_definitions and f.n_words > 0:
        sigma *= 1.03
        factors["no_definitions_sigma"] = 1.03

    # --- sample size ---------------------------------------------------------
    n = f.sample_size
    if n is not None:
        if n < 30:
            sigma *= 1.30
            factors["sample_sigma"] = 1.30
        elif n < 60:
            sigma *= 1.15
            factors["sample_sigma"] = 1.15
        elif n < 150:
            sigma *= 1.05
            factors["sample_sigma"] = 1.05

    sigma = max(sigma, MIN_SIGMA.get(f.scale, 0.1))
    return Prior(
        mu=float(mu),
        sigma=float(sigma),
        family=family,
        df=df,
        scale=f.scale,
        domain=domain,
        factors=factors,
    )
