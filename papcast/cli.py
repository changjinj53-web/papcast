"""Command-line interface for PAPCast."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from . import __version__
from .data import (
    load_pap_texts,
    load_registry_fields,
    read_questions_list,
    read_resolved,
)
from .evaluate import compare_forecasts, evaluate_submission_file, report_to_json
from .features import extract_features
from .model import (
    BaselineGlobalPriorForecaster,
    BaselineZeroForecaster,
    EmpiricalBayesModel,
    PriorForecaster,
    forecast_questions,
    get_forecaster,
)
from .quantiles import quantiles_from_forecast
from .schema import QUANTILE_COLS
from .submission import (
    submission_row,
    validate_submission,
    write_submission,
)
from .synth import generate_synthetic


def _cmd_synth(args: argparse.Namespace) -> int:
    paths = generate_synthetic(
        args.out, seed=args.seed, n_trials=args.trials, corpus_rows=args.corpus
    )
    print(json.dumps(paths, indent=2))
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    eb_model = None
    if args.model == "eb":
        if not args.eb_corpus:
            print("error: --model eb requires --eb-corpus", file=sys.stderr)
            return 2
        eb_model = EmpiricalBayesModel.from_csv(args.eb_corpus, k=args.eb_k)
    forecaster = get_forecaster(args.model, eb_model=eb_model)
    questions = read_questions_list(args.questions, limit=args.limit)
    registry = load_registry_fields(args.registry)
    pap_texts = load_pap_texts(args.paps)

    audit_rows: List[Dict[str, str]] = []
    rows = []
    for q, feats, fc in forecast_questions(questions, forecaster, registry, pap_texts):
        rows.append(submission_row(q.question_id, fc))
        if args.audit_out:
            rat = fc.rationale
            audit_rows.append(
                {
                    "question_id": q.question_id,
                    "study_id": q.study_id,
                    "scale": feats.scale,
                    "outcome_domain": feats.outcome_domain,
                    "treatment_domain": feats.treatment_domain,
                    "estimand_type": feats.estimand_type,
                    "follow_up_months": "" if feats.follow_up_months is None else str(feats.follow_up_months),
                    "mu": f"{fc.mu:.8g}",
                    "sigma": f"{fc.sigma:.8g}",
                    "family": fc.family,
                    "df": f"{fc.df}",
                    "prior_mu": str(rat.get("prior", {}).get("mu", "")),
                    "prior_sigma": str(rat.get("prior", {}).get("sigma", "")),
                    "eb_used": str(rat.get("eb_used", "")),
                }
            )
    n = write_submission(rows, args.out)
    print(f"wrote {n} forecasts to {args.out}")
    if args.audit_out and audit_rows:
        os.makedirs(os.path.dirname(args.audit_out) or ".", exist_ok=True)
        with open(args.audit_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)
        print(f"wrote audit table to {args.audit_out}")
    report = validate_submission(args.out, args.questions)
    print(f"validation: ok={report.ok} rows={report.n_rows} errors={len(report.errors)}")
    if not report.ok:
        for err in report.errors[:10]:
            print("  -", err)
        return 1
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_submission(args.submission, args.questions)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    report = evaluate_submission_file(
        args.submission, args.resolved, args.questions, args.registry
    )
    for key in ("trial_scores",):
        report.pop(key, None)
    if args.out:
        report_to_json(report, args.out)
        print(f"wrote report to {args.out}")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    synth_dir = os.path.join(out_dir, "synth")
    paths = generate_synthetic(
        synth_dir, seed=args.seed, n_trials=args.trials, corpus_rows=args.corpus
    )

    questions = read_questions_list(paths["questions"])
    registry = load_registry_fields(paths["registry"])
    pap_texts = load_pap_texts(paths["paps_dir"])
    resolved = read_resolved(paths["resolved"])
    # For the synthetic demo we know the noiseless true effect, so coverage is
    # measured against it rather than against the noisy reported estimate.
    resolved_eval: List[Dict[str, Any]] = []
    with open(paths["truth_meta"], newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("resolved") == "1":
                resolved_eval.append(
                    {
                        "question_id": row["question_id"],
                        "study_id": row["study_id"],
                        "theta_hat": float(row["theta_hat"]),
                        "se": float(row["se"]),
                        "true_effect": float(row["true_effect"]),
                    }
                )

    features_by_qid = {}
    for q in questions:
        features_by_qid[q.question_id] = extract_features(
            q, registry=registry.get(q.study_id), pap_text=pap_texts.get(q.study_id)
        )

    eb_model = EmpiricalBayesModel.from_csv(paths["training_corpus"], k=20.0)
    forecaster_list = [
        ("baseline-zero", BaselineZeroForecaster()),
        ("baseline-global", BaselineGlobalPriorForecaster()),
        ("papcast-prior", PriorForecaster()),
        ("papcast-eb", PriorForecaster(eb_model=eb_model, name="papcast-eb")),
    ]

    forecasts_by_model: Dict[str, Dict[str, List[float]]] = {}
    validations: Dict[str, Any] = {}
    sample_rows: List[Dict[str, Any]] = []

    for name, forecaster in forecaster_list:
        rows = []
        forecasts: Dict[str, List[float]] = {}
        for q, feats, fc in forecast_questions(questions, forecaster, registry, pap_texts):
            rows.append(submission_row(q.question_id, fc))
            forecasts[q.question_id] = quantiles_from_forecast(fc)
            if name == "papcast-prior" and len(sample_rows) < 8:
                sample_rows.append(
                    {
                        "question_id": q.question_id,
                        "unit": q.unit,
                        "outcome": q.outcome,
                        "treatment_contrast": q.treatment_contrast,
                        "scale": feats.scale,
                        "outcome_domain": feats.outcome_domain,
                        "interval_95_low": forecasts[q.question_id][0],
                        "median": forecasts[q.question_id][3],
                        "interval_95_high": forecasts[q.question_id][6],
                        "prior_mu": fc.rationale.get("prior", {}).get("mu"),
                        "prior_sigma": fc.rationale.get("prior", {}).get("sigma"),
                        "eb_used": fc.rationale.get("eb_used"),
                    }
                )
        sub_path = os.path.join(out_dir, f"submission_{name}.csv")
        write_submission(rows, sub_path)
        vr = validate_submission(sub_path, paths["questions"])
        validations[name] = vr.to_dict()
        forecasts_by_model[name] = forecasts

    comparison = compare_forecasts(
        forecasts_by_model,
        resolved_eval,
        features_by_qid,
        baseline="baseline-zero",
        n_boot=args.n_boot,
    )

    # Strip per-trial dicts from the stored report to keep it readable, but
    # keep the summary tables in full.
    table = comparison["table"]
    compact_reports = {}
    for name, rep in comparison["reports"].items():
        compact_reports[name] = {
            k: v for k, v in rep.items() if k != "trial_scores"
        }
    report = {
        "generated_at_kst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "seed": args.seed,
        "n_trials": args.trials,
        "n_questions": len(questions),
        "n_resolved_questions": len(resolved),
        "note": (
            "Synthetic mechanics check: the synthetic ground truth is drawn around "
            "PAPCast's own prior library and is NOT evidence of real-world skill."
        ),
        "baseline": comparison["baseline"],
        "table": table,
        "reports": compact_reports,
        "validations": validations,
        "sample_forecasts": sample_rows,
        "eb_cells": len(eb_model.by_cell),
    }
    report_path = os.path.join(out_dir, "synthetic_demo_report.json")
    report_to_json(report, report_path)

    # Console summary
    print(f"PAPCast synthetic demo — {len(questions)} questions / {len(resolved)} resolved")
    print(f"{'model':<18}{'score':>10}{'cov95':>8}{'cov50':>8}{'vs zero (95% CI)':>28}")
    for name, entry in table.items():
        ci = ""
        if "vs_baseline" in entry:
            d = entry["vs_baseline"]
            ci = f"{d['mean_diff']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]"
        print(
            f"{name:<18}{entry['score']:>10.4f}{entry['coverage95']:>8.3f}"
            f"{entry['coverage50']:>8.3f}{ci:>28}"
        )
    print(f"report: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="papcast",
        description="Probabilistic forecasts for social-science RCTs (AI & Social Science Prediction League).",
    )
    parser.add_argument("--version", action="version", version=f"papcast {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="write a synthetic competition bundle")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--trials", type=int, default=120)
    p.add_argument("--corpus", type=int, default=1500)
    p.set_defaults(func=_cmd_synth)

    p = sub.add_parser("forecast", help="forecast every question in a questions CSV")
    p.add_argument("--questions", required=True)
    p.add_argument("--registry", default=None)
    p.add_argument("--paps", default=None)
    p.add_argument("--eb-corpus", default=None)
    p.add_argument("--eb-k", type=float, default=20.0)
    p.add_argument("--model", choices=["zero", "global", "prior", "eb"], default="prior")
    p.add_argument("--out", required=True)
    p.add_argument("--audit-out", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=_cmd_forecast)

    p = sub.add_parser("validate", help="validate a submission CSV against the upload rules")
    p.add_argument("--submission", required=True)
    p.add_argument("--questions", default=None)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("evaluate", help="score a submission CSV against resolved estimates")
    p.add_argument("--submission", required=True)
    p.add_argument("--resolved", required=True)
    p.add_argument("--questions", default=None)
    p.add_argument("--registry", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("demo", help="end-to-end synthetic demo: synth → forecast → evaluate")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--trials", type=int, default=120)
    p.add_argument("--corpus", type=int, default=1500)
    p.add_argument("--n-boot", type=int, default=2000)
    p.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
