"""Forecasters: two simple baselines, the prior model, and an empirical-Bayes blend."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

from .features import QuestionFeatures, extract_features
from .priors import MIN_SIGMA, prior_for
from .schema import Question, Forecast


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

_BASELINE_ZERO_SIGMA: Dict[str, float] = {
    "standardized": 0.50,
    "pp": 10.00,
    "proportion": 0.20,
    "currency": 100.00,
    "logpoints": 0.30,
    "ratio": 0.50,
    "count": 5.00,
    "index": 5.00,
    "other": 5.00,
}


class BaselineZeroForecaster:
    """Deliberately wide zero-centred forecast: knows only the scale."""

    name = "baseline-zero"

    def forecast(
        self,
        question: Question,
        feats: Optional[QuestionFeatures] = None,
        pap_text: Optional[str] = None,
        registry: Optional[Dict[str, Any]] = None,
    ) -> Forecast:
        f = feats or extract_features(question, registry=registry, pap_text=pap_text)
        sigma = _BASELINE_ZERO_SIGMA.get(f.scale, 5.0)
        if f.scale == "ratio":
            return Forecast(
                mu=0.0,
                sigma=sigma,
                family="lognormal",
                df=0.0,
                rationale={"model": self.name, "scale": f.scale},
            )
        return Forecast(
            mu=0.0,
            sigma=sigma,
            family="normal",
            df=0.0,
            rationale={"model": self.name, "scale": f.scale},
        )


class BaselineGlobalPriorForecaster:
    """One generic prior for every question (no domain/treatment features)."""

    name = "baseline-global"

    def forecast(
        self,
        question: Question,
        feats: Optional[QuestionFeatures] = None,
        pap_text: Optional[str] = None,
        registry: Optional[Dict[str, Any]] = None,
    ) -> Forecast:
        f = feats or extract_features(question, registry=registry, pap_text=pap_text)
        neutral = QuestionFeatures(scale=f.scale, outcome_domain="other")
        pr = prior_for(neutral)
        return Forecast(
            mu=pr.mu,
            sigma=pr.sigma,
            family=pr.family,
            df=pr.df,
            rationale={
                "model": self.name,
                "scale": f.scale,
                "prior": {"mu": pr.mu, "sigma": pr.sigma},
            },
        )


# ---------------------------------------------------------------------------
# Empirical Bayes model over a resolved-effect corpus
# ---------------------------------------------------------------------------


@dataclass
class _Stat:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def var(self) -> float:
        if self.n < 2:
            return float("nan")
        return self.m2 / (self.n - 1)


class EmpiricalBayesModel:
    """Shrinkage of domain/scale statistics toward the prior.

    ``fit`` takes rows with at least ``scale``, ``outcome_domain`` and
    ``effect`` (the effect in that scale's natural unit; ratio effects are
    supplied on the log scale).  ``k`` is the prior pseudo-count: with
    ``n`` observations the corpus weight is ``n / (n + k)``.
    """

    def __init__(self, k: float = 20.0) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = float(k)
        self.by_cell: Dict[tuple, _Stat] = {}
        self.by_scale: Dict[str, _Stat] = {}

    def fit(self, rows: Iterable[Dict[str, Any]]) -> "EmpiricalBayesModel":
        for row in rows:
            scale = str(row.get("scale", "other"))
            domain = str(row.get("outcome_domain", "other"))
            try:
                effect = float(row["effect"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(effect):
                continue
            self.by_cell.setdefault((scale, domain), _Stat()).add(effect)
            self.by_scale.setdefault(scale, _Stat()).add(effect)
        return self

    def stats_for(self, scale: str, domain: str) -> Optional[_Stat]:
        cell = self.by_cell.get((scale, domain))
        if cell is not None and cell.n >= 2:
            return cell
        return None

    def blend(
        self, feats: QuestionFeatures, prior_mu: float, prior_sigma: float
    ) -> tuple:
        """Return (mu, sigma) after shrinking empirical stats toward the prior."""
        prior_var = prior_sigma * prior_sigma
        stat = self.stats_for(feats.scale, feats.outcome_domain)
        if stat is None:
            return prior_mu, prior_sigma
        w = stat.n / (stat.n + self.k)
        emp_var = stat.var if math.isfinite(stat.var) else prior_var
        mu = w * stat.mean + (1.0 - w) * prior_mu
        var = (
            w * emp_var
            + (1.0 - w) * prior_var
            + w * (1.0 - w) * (stat.mean - prior_mu) ** 2
        )
        if not (var > 0.0) or not math.isfinite(var):
            return mu, prior_sigma
        return float(mu), float(math.sqrt(var))

    @classmethod
    def from_csv(cls, path: str, k: float = 20.0) -> "EmpiricalBayesModel":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            return cls(k=k).fit(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Prior forecaster (main model)
# ---------------------------------------------------------------------------


class PriorForecaster:
    """Deterministic feature-driven forecaster, optionally blended with EB stats."""

    name = "papcast-prior"

    def __init__(
        self,
        eb_model: Optional[EmpiricalBayesModel] = None,
        name: Optional[str] = None,
    ) -> None:
        self.eb_model = eb_model
        if name is not None:
            self.name = name

    def forecast(
        self,
        question: Question,
        feats: Optional[QuestionFeatures] = None,
        pap_text: Optional[str] = None,
        registry: Optional[Dict[str, Any]] = None,
    ) -> Forecast:
        f = feats or extract_features(question, registry=registry, pap_text=pap_text)
        pr = prior_for(f)
        mu, sigma = pr.mu, pr.sigma
        eb_used = False
        if self.eb_model is not None:
            new_mu, new_sigma = self.eb_model.blend(f, pr.mu, pr.sigma)
            if (new_mu, new_sigma) != (pr.mu, pr.sigma):
                eb_used = True
            mu, sigma = new_mu, new_sigma
        sigma = max(sigma, MIN_SIGMA.get(f.scale, 0.1))
        rationale = {
            "model": self.name,
            "scale": f.scale,
            "outcome_domain": f.outcome_domain,
            "treatment_domain": f.treatment_domain,
            "estimand_type": f.estimand_type,
            "prior": {"mu": pr.mu, "sigma": pr.sigma, "family": pr.family},
            "factors": pr.factors,
            "eb_used": eb_used,
            "final": {"mu": mu, "sigma": sigma},
            "features": f.to_dict(),
        }
        return Forecast(
            mu=mu, sigma=sigma, family=pr.family, df=pr.df, rationale=rationale
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def forecast_questions(
    questions: Iterable[Question],
    forecaster: Any,
    registry: Optional[Dict[str, Dict[str, Any]]] = None,
    pap_texts: Optional[Dict[str, str]] = None,
) -> Iterator[tuple]:
    """Yield ``(question, features, forecast)`` for every question."""
    for q in questions:
        reg = registry.get(q.study_id) if registry else None
        pap = pap_texts.get(q.study_id) if pap_texts else None
        feats = extract_features(q, registry=reg, pap_text=pap)
        fc = forecaster.forecast(q, feats=feats, pap_text=pap, registry=reg)
        yield q, feats, fc


def get_forecaster(model_name: str, eb_model: Optional[EmpiricalBayesModel] = None):
    if model_name == "zero":
        return BaselineZeroForecaster()
    if model_name == "global":
        return BaselineGlobalPriorForecaster()
    if model_name == "prior":
        return PriorForecaster()
    if model_name == "eb":
        if eb_model is None:
            raise ValueError("model 'eb' requires an empirical Bayes corpus")
        return PriorForecaster(eb_model=eb_model, name="papcast-eb")
    raise ValueError(f"unknown model {model_name!r}")
