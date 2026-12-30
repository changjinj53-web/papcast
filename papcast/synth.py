"""Synthetic demo data generator.

The synthetic world mirrors PAPCast's own prior library (with small
perturbations) so the end-to-end pipeline can be exercised without the
gated competition data.  It is a **mechanics check, not evidence**: a good
score here says the plumbing works, not that the priors are right.
"""

from __future__ import annotations

import csv
import math
import os
import random
from typing import Dict, List, Optional, Tuple

from .features import QuestionFeatures, extract_features
from .priors import prior_for
from .schema import QUANTILE_COLS

DOMAIN_TEMPLATES: Dict[str, Dict[str, str]] = {
    "consumption": {
        "outcome": "household consumption per capita",
        "treatment": "cash transfer",
    },
    "income": {
        "outcome": "monthly earnings",
        "treatment": "business training",
    },
    "education": {
        "outcome": "end-of-year math test score",
        "treatment": "teacher coaching program",
    },
    "health": {
        "outcome": "child health knowledge and preventive care",
        "treatment": "community health worker visits",
    },
    "mental_health": {
        "outcome": "depression symptoms",
        "treatment": "psychotherapy program",
    },
    "labor": {
        "outcome": "employment status",
        "treatment": "job search assistance",
    },
    "agriculture": {
        "outcome": "crop yield per hectare",
        "treatment": "fertilizer subsidy",
    },
    "empowerment": {
        "outcome": "women's decision-making power",
        "treatment": "women's empowerment workshop",
    },
    "finance": {
        "outcome": "savings balance",
        "treatment": "mobile savings account",
    },
    "political": {
        "outcome": "voter turnout",
        "treatment": "get-out-the-vote information campaign",
    },
    "crime": {
        "outcome": "reported crime victimization",
        "treatment": "community policing program",
    },
    "technology": {
        "outcome": "mobile internet adoption",
        "treatment": "digital literacy training",
    },
    "migration": {
        "outcome": "internal migration",
        "treatment": "migration information campaign",
    },
    "fertility": {
        "outcome": "contraceptive use",
        "treatment": "family planning counseling",
    },
    "other": {
        "outcome": "summary index of the study outcomes",
        "treatment": "program participation",
    },
}

# scale -> (unit text, phrase appended to the question)
SCALE_UNITS: Dict[str, Tuple[str, str]] = {
    "standardized": ("standard deviation (SD) of the outcome", "in standard deviation units of the outcome"),
    "pp": ("percentage points", "in percentage points"),
    "proportion": ("proportion (0-1)", "as a proportion between 0 and 1"),
    "currency": ("USD per month", "in USD per month"),
    "logpoints": ("log points", "in log points"),
    "ratio": ("odds ratio", "as an odds ratio"),
    "count": ("days", "in days"),
    "index": ("index points (0-100)", "on a scale from 0 to 100"),
}

SCALE_WEIGHTS: Dict[str, float] = {
    "standardized": 0.34,
    "pp": 0.22,
    "currency": 0.16,
    "proportion": 0.08,
    "ratio": 0.06,
    "logpoints": 0.05,
    "count": 0.05,
    "index": 0.04,
}

ESTIMAND_CHOICES: List[Tuple[str, float, str]] = [
    ("Intent-to-treat effect", 0.55, "intent-to-treat effect"),
    ("Treatment-on-the-treated effect", 0.10, "treatment-on-the-treated effect"),
    ("Local average treatment effect", 0.05, "local average treatment effect"),
    ("Heterogeneous treatment effect for a subgroup", 0.18, "subgroup treatment effect"),
    ("Difference in treatment effects between groups", 0.07, "difference in treatment effects"),
    ("Regression coefficient", 0.05, "regression coefficient"),
]

FOLLOW_UPS: List[str] = [
    "6 months",
    "12 months after the first transfer",
    "24 months",
    "3 months",
    "48 months",
    "18 months",
    "not specified",
]

POPULATIONS: List[str] = [
    "All sampled households",
    "All participants",
    "Women aged 18-49 in sampled households",
    "Rural smallholder farmers",
    "Students in treated schools",
    "Low-income urban households",
    "All respondents",
]

TREATMENT_OVERRIDES: Dict[str, str] = {
    "cash": "cash transfer",
    "credit_savings": "microfinance loan",
    "in_kind": "in-kind transfer of agricultural inputs",
    "information": "information campaign with text message reminders",
    "training_education": "skills training workshop",
    "health": "community health intervention",
    "psych_social": "psychosocial mindset intervention",
    "policy": "policy regulation change",
    "community": "community monitoring program",
    "technology": "mobile app intervention",
    "other": "program participation",
}


def _weighted_choice(rng: random.Random, weights: Dict[str, float]) -> str:
    keys = list(weights)
    total = sum(weights[k] for k in keys)
    r = rng.random() * total
    acc = 0.0
    for k in keys:
        acc += weights[k]
        if r <= acc:
            return k
    return keys[-1]


def _pick_estimand(rng: random.Random) -> Tuple[str, str]:
    r = rng.random()
    acc = 0.0
    for label, w, phrase in ESTIMAND_CHOICES:
        acc += w
        if r <= acc:
            return label, phrase
    return ESTIMAND_CHOICES[0][0], ESTIMAND_CHOICES[0][2]


def _make_question_text(
    rng: random.Random,
    outcome: str,
    treatment: str,
    estimand_phrase: str,
    unit_phrase: str,
    follow_up: str,
    population: str,
) -> str:
    fu = follow_up if follow_up != "not specified" else "at the endline (follow-up not specified)"
    q = (
        f"What will the paper report as the {estimand_phrase} of the {treatment} on "
        f"{outcome} for {population.lower()}, {unit_phrase}, {fu}?"
    )
    if rng.random() < 0.4:
        q += " The effect is estimated relative to the control group, controlling for baseline covariates and cluster fixed effects."
    return q


def _standard_error(sigma: float, rng: random.Random) -> float:
    return max(sigma * rng.uniform(0.25, 0.60), 1e-6)


def generate_synthetic(
    out_dir: str,
    seed: int = 20261230,
    n_trials: int = 120,
    corpus_rows: int = 1500,
    resolve_rate: float = 0.75,
) -> Dict[str, str]:
    """Write a complete synthetic competition bundle into ``out_dir``."""
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    paps_dir = os.path.join(out_dir, "supplied_sources", "paps")
    os.makedirs(paps_dir, exist_ok=True)

    domain_names = list(DOMAIN_TEMPLATES)
    treatment_names = list(TREATMENT_OVERRIDES)

    questions: List[Dict[str, str]] = []
    registry_rows: List[Dict[str, str]] = []
    truth_rows: List[Dict[str, str]] = []
    resolved_rows: List[Dict[str, str]] = []

    q_counter = 0
    for t in range(n_trials):
        study_id = f"SYNTH-RCT-{t + 1:04d}"
        domain = rng.choice(domain_names)
        scale = _weighted_choice(rng, SCALE_WEIGHTS)
        treatment_domain = rng.choice(treatment_names)
        template = DOMAIN_TEMPLATES[domain]
        treatment = TREATMENT_OVERRIDES[treatment_domain]
        if domain == "cash" or treatment_domain == "cash":
            treatment = "cash transfer"
        unit_text, unit_phrase = SCALE_UNITS[scale]
        n_q = rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 8, 10])
        sample_n = rng.choice([48, 96, 120, 240, 420, 800, 1500, 3000, 6000])
        country = rng.choice(["Kenya", "India", "Brazil", "Philippines", "Ghana", "Mexico", "Indonesia", "Peru"])
        title = f"{treatment.capitalize()} and {template['outcome']} in {country}"

        registry_rows.append(
            {
                "study_id": study_id,
                "title": title,
                "country": country,
                "intervention": treatment,
                "outcomes": template["outcome"],
                "experimental_design": "Randomized controlled trial",
                "sample_size": str(sample_n),
            }
        )

        # A shared trial-level shift makes questions within a trial correlated.
        trial_shift_frac = rng.gauss(0.0, 0.50)

        qids_for_pap: List[str] = []
        for _ in range(n_q):
            q_counter += 1
            qid = f"{study_id}::Q-{q_counter:05d}"
            estimand_label, estimand_phrase = _pick_estimand(rng)
            follow_up = rng.choice(FOLLOW_UPS)
            population = rng.choice(POPULATIONS)
            question_text = _make_question_text(
                rng, template["outcome"], treatment, estimand_phrase, unit_phrase, follow_up, population
            )
            definitions = (
                "Higher values indicate a more favourable outcome."
                if rng.random() < 0.25
                else ""
            )
            questions.append(
                {
                    "question_id": qid,
                    "study_id": study_id,
                    "question": question_text,
                    "unit": unit_text,
                    "outcome": template["outcome"],
                    "treatment_contrast": f"{treatment} vs. control",
                    "population": population,
                    "follow_up": follow_up,
                    "estimand": estimand_label,
                    "supporting_definitions": definitions,
                }
            )
            qids_for_pap.append(qid)

            q_obj = _question_from_row(questions[-1])
            reg = {"study_id": study_id, "sample_size": str(sample_n)}
            feats = extract_features(q_obj, registry=reg)
            pr = prior_for(feats)
            sigma = pr.sigma
            # The synthetic truth is drawn around the same prior with a
            # trial-level and a question-level component whose variances
            # add up to sigma^2.
            native_effect = pr.mu + trial_shift_frac * sigma + rng.gauss(0.0, 0.866 * sigma)
            native_se = _standard_error(sigma, rng)
            if feats.scale == "ratio":
                # The prior lives on the log scale; the question unit is the ratio.
                true_effect = math.exp(native_effect)
                se = true_effect * native_se
            else:
                true_effect = native_effect
                se = native_se
            theta_hat = true_effect + rng.gauss(0.0, se)
            resolved = rng.random() < resolve_rate
            truth_rows.append(
                {
                    "question_id": qid,
                    "study_id": study_id,
                    "scale": feats.scale,
                    "outcome_domain": feats.outcome_domain,
                    "true_effect": f"{true_effect:.8g}",
                    "se": f"{se:.8g}",
                    "theta_hat": f"{theta_hat:.8g}",
                    "resolved": "1" if resolved else "0",
                }
            )
            if resolved:
                resolved_rows.append(
                    {
                        "question_id": qid,
                        "study_id": study_id,
                        "theta_hat": f"{theta_hat:.8g}",
                        "se": f"{se:.8g}",
                    }
                )

        # Write a short synthetic pre-analysis plan.
        pap_folder = os.path.join(paps_dir, study_id)
        os.makedirs(pap_folder, exist_ok=True)
        pap_text = "\n".join(
            [
                "PRE-ANALYSIS PLAN",
                f"Study: {title}",
                f"Registry ID: {study_id}",
                f"Country: {country}",
                f"Sample size: {sample_n} participants",
                f"Intervention: {treatment}",
                f"Primary outcome: {template['outcome']}",
                "Design: individually randomized controlled trial with a pure control arm.",
                f"Number of pre-specified estimating questions: {len(qids_for_pap)}",
                "Primary specification: OLS with baseline controls and cluster-robust standard errors.",
                "Subgroup analyses will be reported for gender and baseline wealth tercile.",
                "The analysis will report intent-to-treat and treatment-on-the-treated effects.",
            ]
        )
        with open(os.path.join(pap_folder, "pap.txt"), "w", encoding="utf-8") as fh:
            fh.write(pap_text + "\n")

    # Training corpus (stand-in for the 3ie impact evaluations)
    corpus: List[Dict[str, str]] = []
    for i in range(corpus_rows):
        domain = rng.choice(domain_names)
        scale = _weighted_choice(rng, SCALE_WEIGHTS)
        trt = rng.choice(treatment_names)
        feats = QuestionFeatures(
            scale=scale,
            outcome_domain=domain,
            treatment_domain=trt,
            estimand_type="itt",
        )
        pr = prior_for(feats)
        effect = pr.mu + rng.gauss(0.0, pr.sigma)
        se = _standard_error(pr.sigma, rng)
        corpus.append(
            {
                "paper_id": f"SYNTH-PAPER-{i + 1:05d}",
                "outcome_domain": domain,
                "scale": scale,
                "treatment_domain": trt,
                "effect": f"{effect:.8g}",
                "se": f"{se:.8g}",
                "n": str(rng.choice([80, 150, 300, 600, 1200, 2500])),
            }
        )

    paths = {
        "questions": os.path.join(out_dir, "forecaster_questions.csv"),
        "registry": os.path.join(out_dir, "supplied_sources", "registry_fields.csv"),
        "resolved": os.path.join(out_dir, "resolved.csv"),
        "truth_meta": os.path.join(out_dir, "truth_meta.csv"),
        "training_corpus": os.path.join(out_dir, "training_corpus.csv"),
        "paps_dir": paps_dir,
    }

    _write_csv(paths["questions"], list(questions[0].keys()), questions)
    _write_csv(paths["registry"], list(registry_rows[0].keys()), registry_rows)
    _write_csv(paths["resolved"], ["question_id", "study_id", "theta_hat", "se"], resolved_rows)
    _write_csv(paths["truth_meta"], list(truth_rows[0].keys()), truth_rows)
    _write_csv(paths["training_corpus"], list(corpus[0].keys()), corpus)

    summary = {
        "n_trials": n_trials,
        "n_questions": len(questions),
        "n_resolved_questions": len(resolved_rows),
        "n_corpus_rows": corpus_rows,
    }
    import json

    with open(os.path.join(out_dir, "synth_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return paths


def _question_from_row(row: Dict[str, str]):
    from .schema import Question

    return Question(
        question_id=row["question_id"],
        study_id=row["study_id"],
        question=row["question"],
        unit=row["unit"],
        outcome=row["outcome"],
        treatment_contrast=row["treatment_contrast"],
        population=row["population"],
        follow_up=row["follow_up"],
        estimand=row["estimand"],
        supporting_definitions=row.get("supporting_definitions", ""),
    )


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
