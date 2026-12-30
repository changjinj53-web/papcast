"""Trial-weighted evaluation: convolved log score, coverage, bootstrap CIs."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data import read_questions, read_resolved, load_registry_fields
from .features import QuestionFeatures, extract_features
from .quantiles import coverage_flags, score_quantiles
from .submission import read_submission


def _trial_weighted(pairs: Sequence[Tuple[str, float]]) -> Tuple[float, Dict[str, float]]:
    """Average within trial, then across trials (the official weighting)."""
    by_trial: Dict[str, List[float]] = defaultdict(list)
    for study, score in pairs:
        by_trial[study].append(score)
    per_trial = {k: float(np.mean(v)) for k, v in by_trial.items()}
    if not per_trial:
        return float("nan"), {}
    return float(np.mean(list(per_trial.values()))), per_trial


def evaluate_forecasts(
    forecasts: Dict[str, Sequence[float]],
    resolved: List[Dict[str, Any]],
    features_by_qid: Optional[Dict[str, QuestionFeatures]] = None,
) -> Dict[str, Any]:
    """Score a mapping ``question_id -> 7 quantiles`` against resolved estimates."""
    pairs: List[Tuple[str, float]] = []
    scale_pairs: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    domain_pairs: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    cov = {"cov50": [], "cov80": [], "cov95": []}
    abs_err: List[float] = []
    missing = 0
    families: Dict[str, int] = defaultdict(int)

    for r in resolved:
        qid = r["question_id"]
        if qid not in forecasts:
            missing += 1
            continue
        q = list(forecasts[qid])
        out = score_quantiles(r["theta_hat"], r["se"], q)
        study = r["study_id"]
        pairs.append((study, out["score"]))
        families[str(out["family"])] += 1
        truth_for_coverage = (
            float(r["true_effect"])
            if r.get("true_effect") not in (None, "")
            else float(r["theta_hat"])
        )
        for key, flag in coverage_flags(q, truth_for_coverage).items():
            cov[key].append(bool(flag))
        abs_err.append(abs(q[3] - truth_for_coverage))
        if features_by_qid and qid in features_by_qid:
            f = features_by_qid[qid]
            scale_pairs[f.scale].append((study, out["score"]))
            domain_pairs[f.outcome_domain].append((study, out["score"]))

    overall, per_trial = _trial_weighted(pairs)

    def _group_report(groups: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Any]:
        rep: Dict[str, Any] = {}
        for key, items in sorted(groups.items()):
            s, _ = _trial_weighted(items)
            rep[key] = {"score": s, "n_questions": len(items)}
        return rep

    def _rate(flags: List[bool]) -> Optional[float]:
        return float(np.mean(flags)) if flags else None

    report: Dict[str, Any] = {
        "n_resolved_questions": len(pairs),
        "n_trials": len(per_trial),
        "n_missing_forecasts": missing,
        "score": overall,
        "coverage": {
            "cov50": _rate(cov["cov50"]),
            "cov80": _rate(cov["cov80"]),
            "cov95": _rate(cov["cov95"]),
        },
        "median_abs_error_q50": float(np.median(abs_err)) if abs_err else None,
        "mean_abs_error_q50": float(np.mean(abs_err)) if abs_err else None,
        "fitted_families": dict(families),
        "by_scale": _group_report(scale_pairs),
        "by_domain": _group_report(domain_pairs),
        "trial_scores": per_trial,
    }
    return report


def evaluate_submission_file(
    submission_path: str,
    resolved_path: str,
    questions_path: Optional[str] = None,
    registry_path: Optional[str] = None,
) -> Dict[str, Any]:
    forecasts = read_submission(submission_path)
    resolved = read_resolved(resolved_path)
    features_by_qid: Optional[Dict[str, QuestionFeatures]] = None
    if questions_path:
        registry = load_registry_fields(registry_path) if registry_path else {}
        features_by_qid = {}
        wanted = {r["question_id"] for r in resolved}
        for q in read_questions(questions_path):
            if q.question_id in wanted:
                features_by_qid[q.question_id] = extract_features(
                    q, registry=registry.get(q.study_id)
                )
    return evaluate_forecasts(forecasts, resolved, features_by_qid)


def bootstrap_diff(
    trial_scores_a: Dict[str, float],
    trial_scores_b: Dict[str, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired trial-level bootstrap of ``mean(a - b)`` (negative = A better)."""
    shared = sorted(set(trial_scores_a) & set(trial_scores_b))
    if not shared:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_b_better": float("nan")}
    a = np.array([trial_scores_a[k] for k in shared], dtype=float)
    b = np.array([trial_scores_b[k] for k in shared], dtype=float)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared), size=(n_boot, len(shared)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_b_better": float(np.mean(boot_means >= 0.0)),
        "n_trials": len(shared),
    }


def compare_forecasts(
    forecasts_by_model: Dict[str, Dict[str, Sequence[float]]],
    resolved: List[Dict[str, Any]],
    features_by_qid: Optional[Dict[str, QuestionFeatures]] = None,
    baseline: Optional[str] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate several models on the same resolved set and compare to a baseline."""
    reports: Dict[str, Any] = {}
    for name, forecasts in forecasts_by_model.items():
        reports[name] = evaluate_forecasts(forecasts, resolved, features_by_qid)

    names = list(forecasts_by_model)
    if baseline is None and names:
        baseline = names[0]

    table: Dict[str, Any] = {}
    base_trials = reports[baseline]["trial_scores"] if baseline in reports else {}
    for name in names:
        r = reports[name]
        entry = {
            "score": r["score"],
            "n_trials": r["n_trials"],
            "coverage95": r["coverage"]["cov95"],
            "coverage50": r["coverage"]["cov50"],
            "median_abs_error_q50": r["median_abs_error_q50"],
        }
        if baseline is not None and name != baseline and base_trials:
            diff = bootstrap_diff(r["trial_scores"], base_trials, n_boot=n_boot, seed=seed)
            entry["vs_baseline"] = {
                "baseline": baseline,
                "mean_diff": diff["mean_diff"],
                "ci_lo": diff["ci_lo"],
                "ci_hi": diff["ci_hi"],
                "p_baseline_better": diff["p_b_better"],
            }
        table[name] = entry
    return {"baseline": baseline, "table": table, "reports": reports}


def report_to_json(report: Dict[str, Any], path: str) -> None:
    serialisable = json.loads(json.dumps(report, default=_json_default))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, ensure_ascii=False, indent=2)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"not JSON serialisable: {type(obj)}")
