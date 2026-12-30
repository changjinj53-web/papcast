"""Quantiles, distribution fitting, and the convolved log score.

The competition asks for seven quantiles per question (2.5, 10, 25, 50, 75,
90, 97.5 %) in the question's own unit.  Forecasts are scored with the
*convolved log score* (lower is better).  For a reported estimate
``theta_hat`` with standard error ``SE`` and a Gaussian forecast with mean
``mu`` and standard deviation ``sigma``::

    S_q = 0.5 * log(2*pi*(sigma^2 + SE^2)) + (theta_hat - mu)^2 / (2*(sigma^2 + SE^2))

For a concrete point estimate the organisers convert the seven submitted
quantiles into a full distribution before applying the formula; the exact
conversion is provisional.  ``fit_quantiles`` approximates that step by
least-squares fitting of a normal, Student-t (grid over df) or log-normal
to the seven quantiles and returning the fitted mean and standard deviation.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import stats

from .schema import QUANTILE_COLS, QUANTILE_LEVELS, Forecast

T_DEFAULT_DF = 5.0
_T_GRID = (30.0, 15.0, 8.0, 5.0, 4.0, 3.5)


def z_value(p: float) -> float:
    return float(stats.norm.ppf(p))


def t_scale_from_sd(sigma: float, df: float) -> float:
    """Scale parameter of a Student-t whose standard deviation equals ``sigma``."""
    if df <= 2.0:
        return float(sigma)
    return float(sigma) * math.sqrt((df - 2.0) / df)


def enforce_monotone(values: Sequence[float], eps: float = 1e-9) -> List[float]:
    """Return finite, strictly increasing quantiles.

    Tiny gaps that arise from rounding are opened up to ``eps`` times the
    local magnitude so that an uploaded CSV is never rejected for
    ``q_i >= q_{i+1}``.
    """
    out: List[float] = []
    for raw in values:
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError(f"non-finite quantile {raw!r}")
        if out and v <= out[-1]:
            step = eps * max(1.0, abs(out[-1]))
            v = out[-1] + step
        out.append(v)
    return out


def quantiles_from_forecast(
    fc: Forecast, levels: Sequence[float] = QUANTILE_LEVELS
) -> List[float]:
    """Evaluate the seven (or given) quantiles of a :class:`Forecast`."""
    if fc.family == "normal":
        q = [fc.mu + fc.sigma * float(stats.norm.ppf(p)) for p in levels]
    elif fc.family == "lognormal":
        q = [math.exp(fc.mu + fc.sigma * float(stats.norm.ppf(p))) for p in levels]
    else:  # Student-t
        df = fc.df if fc.df > 2.0 else T_DEFAULT_DF
        scale = t_scale_from_sd(fc.sigma, df)
        q = [fc.mu + scale * float(stats.t.ppf(p, df)) for p in levels]
    return enforce_monotone(q)


def forecast_to_row(fc: Forecast, n_digits: int = 8) -> List[str]:
    """Quantiles as formatted strings (rounding keeps strict monotonicity
    because :func:`enforce_monotone` already opened gaps)."""
    q = quantiles_from_forecast(fc)
    q = enforce_monotone(q)
    return [f"{v:.{n_digits}g}" for v in q]


def _ls_fit(q: np.ndarray, shape: np.ndarray) -> tuple:
    """Least-squares fit of q ~ a + b*shape; returns (a, b, sse)."""
    a_mat = np.column_stack([np.ones_like(shape), shape])
    coef, *_ = np.linalg.lstsq(a_mat, q, rcond=None)
    pred = a_mat @ coef
    sse = float(np.sum((q - pred) ** 2))
    return float(coef[0]), float(coef[1]), sse


def fit_quantiles(quantiles: Sequence[float]) -> Dict[str, Optional[float]]:
    """Approximate the distribution implied by seven quantiles.

    Returns a dict with ``family``, ``mu`` (mean/location), ``sigma``
    (standard deviation in original units), ``df``, ``sse`` and for
    log-normal fits the log-scale parameters.  The candidate with the
    smallest residual sum of squares in original units wins; ties go to
    the simpler normal fit.
    """
    q = np.asarray(list(quantiles), dtype=float)
    if q.shape != (len(QUANTILE_LEVELS),) or not np.all(np.isfinite(q)):
        raise ValueError("expected seven finite quantiles")
    if np.any(np.diff(q) <= 0):
        raise ValueError("quantiles must be strictly increasing")

    p = np.asarray(QUANTILE_LEVELS, dtype=float)
    z = stats.norm.ppf(p)
    candidates: List[Dict[str, Optional[float]]] = []

    mu, sd, sse = _ls_fit(q, z)
    if sd > 0:
        candidates.append(
            {"family": "normal", "mu": mu, "sigma": sd, "df": None, "sse": sse}
        )

    for df in _T_GRID:
        shape = stats.t.ppf(p, df)
        loc, scale, sse_t = _ls_fit(q, shape)
        if scale > 0:
            sd_t = scale * math.sqrt(df / (df - 2.0))
            candidates.append(
                {"family": "t", "mu": loc, "sigma": sd_t, "df": df, "sse": sse_t}
            )

    if np.all(q > 0):
        lq = np.log(q)
        mul, sigl, _ = _ls_fit(lq, z)
        if sigl > 0:
            pred = np.exp(mul + sigl * z)
            sse_l = float(np.sum((q - pred) ** 2))
            mean_l = math.exp(mul + 0.5 * sigl * sigl) if sigl < 20 else float("inf")
            var_l = (math.exp(sigl * sigl) - 1.0) * math.exp(2 * mul + sigl * sigl)
            sd_l = math.sqrt(var_l) if var_l > 0 else float("nan")
            if math.isfinite(mean_l) and math.isfinite(sd_l) and sd_l > 0:
                candidates.append(
                    {
                        "family": "lognormal",
                        "mu": mean_l,
                        "sigma": sd_l,
                        "df": None,
                        "sse": sse_l,
                        "mu_log": mul,
                        "sigma_log": sigl,
                    }
                )

    if not candidates:
        raise ValueError("could not fit a distribution to these quantiles")
    best = min(candidates, key=lambda c: c["sse"])
    return best


def convolved_log_score(theta_hat: float, se: float, mu: float, sigma: float) -> float:
    """Negative log density of theta_hat ~ N(mu, sigma^2 + SE^2). Lower is better."""
    se = float(se)
    sigma = float(sigma)
    if not (se >= 0.0) or not math.isfinite(se):
        raise ValueError(f"invalid standard error {se!r}")
    if not (sigma > 0.0) or not math.isfinite(sigma):
        raise ValueError(f"invalid forecast sigma {sigma!r}")
    var = sigma * sigma + se * se
    if var <= 0.0:
        raise ValueError("sigma^2 + SE^2 must be positive")
    return 0.5 * math.log(2.0 * math.pi * var) + (float(theta_hat) - float(mu)) ** 2 / (
        2.0 * var
    )


def score_quantiles(
    theta_hat: float, se: float, quantiles: Sequence[float]
) -> Dict[str, float]:
    """Score seven quantiles against one resolved estimate."""
    fit = fit_quantiles(quantiles)
    score = convolved_log_score(theta_hat, se, fit["mu"], fit["sigma"])
    return {
        "score": score,
        "mu": float(fit["mu"]),
        "sigma": float(fit["sigma"]),
        "family": fit["family"],  # type: ignore[dict-item]
    }


def coverage_flags(quantiles: Sequence[float], truth: float) -> Dict[str, bool]:
    """Whether ``truth`` lies inside the central 50 %, 80 % and 95 % intervals."""
    q = list(quantiles)
    return {
        "cov50": bool(q[2] <= truth <= q[4]),
        "cov80": bool(q[1] <= truth <= q[5]),
        "cov95": bool(q[0] <= truth <= q[6]),
    }


def quantiles_frame(
    quantiles: Iterable[Sequence[float]], n_digits: int = 8
) -> List[List[str]]:
    rows = []
    for q in quantiles:
        qq = enforce_monotone(q)
        rows.append([f"{v:.{n_digits}g}" for v in qq])
    return rows


assert len(QUANTILE_COLS) == len(QUANTILE_LEVELS) == 7
