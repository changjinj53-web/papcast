"""Tests for PAPCast (no network, no competition data required)."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import zipfile

import numpy as np
import pytest

from papcast import __version__
from papcast.cli import main as cli_main
from papcast.data import (
    load_pap_texts,
    load_registry_fields,
    read_docx_text,
    read_questions,
    read_questions_list,
    read_resolved,
)
from papcast.evaluate import (
    bootstrap_diff,
    compare_forecasts,
    evaluate_forecasts,
)
from papcast.features import (
    QuestionFeatures,
    classify_estimand,
    classify_outcome_domain,
    classify_scale,
    classify_treatment_domain,
    count_unspecified,
    extract_features,
    parse_follow_up,
    parse_magnitude_hint,
    parse_span_hint,
    registry_sample_size,
)
from papcast.llm import (
    build_prompt,
    combine_with_prior,
    forecast_from_response,
    parse_llm_forecast,
)
from papcast.model import (
    BaselineGlobalPriorForecaster,
    BaselineZeroForecaster,
    EmpiricalBayesModel,
    PriorForecaster,
    get_forecaster,
)
from papcast.priors import MIN_SIGMA, prior_for
from papcast.quantiles import (
    convolved_log_score,
    coverage_flags,
    enforce_monotone,
    fit_quantiles,
    forecast_to_row,
    quantiles_from_forecast,
    score_quantiles,
)
from papcast.schema import (
    QUANTILE_COLS,
    QUANTILE_LEVELS,
    Forecast,
    Question,
)
from papcast.submission import (
    read_submission,
    submission_row,
    validate_submission,
    write_submission,
)
from papcast.synth import generate_synthetic


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _q(**kw) -> Question:
    base = dict(
        question_id="S1::Q1",
        study_id="S1",
        question="What will the paper report as the intent-to-treat effect of the cash transfer on household consumption per capita, in USD per month, 12 months after the first transfer?",
        unit="USD per month",
        outcome="household consumption per capita",
        treatment_contrast="cash transfer vs. control",
        population="All sampled households",
        follow_up="12 months after the first transfer",
        estimand="Intent-to-treat effect",
        supporting_definitions="",
    )
    base.update(kw)
    return Question(**base)


def _write_questions_csv(path, rows, columns=None):
    columns = columns or [
        "question_id",
        "study_id",
        "question",
        "unit",
        "outcome",
        "treatment_contrast",
        "population",
        "follow_up",
        "estimand",
        "supporting_definitions",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})


# ---------------------------------------------------------------------------
# schema & quantiles
# ---------------------------------------------------------------------------


def test_version_string():
    assert re.match(r"^\d+\.\d+\.\d+$", __version__)


def test_quantile_constants():
    assert len(QUANTILE_COLS) == len(QUANTILE_LEVELS) == 7
    assert QUANTILE_COLS[0] == "q025" and QUANTILE_COLS[-1] == "q975"


@pytest.mark.parametrize("family", ["normal", "t", "lognormal"])
def test_quantiles_are_strictly_increasing(family):
    df = 5.0 if family == "t" else 0.0
    fc = Forecast(mu=0.1 if family != "lognormal" else 0.03, sigma=0.15, family=family, df=df)
    q = quantiles_from_forecast(fc)
    assert len(q) == 7
    assert all(q[i] < q[i + 1] for i in range(6))
    if family == "lognormal":
        assert q[0] > 0


def test_forecast_requires_positive_sigma():
    with pytest.raises(ValueError):
        Forecast(mu=0.0, sigma=0.0)
    with pytest.raises(ValueError):
        Forecast(mu=0.0, sigma=-1.0)
    with pytest.raises(ValueError):
        Forecast(mu=0.0, sigma=1.0, family="cauchy")


def test_enforce_monotone_fixes_ties():
    q = [0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0]
    out = enforce_monotone(q)
    assert all(out[i] < out[i + 1] for i in range(6))


def test_enforce_monotone_rejects_nan():
    with pytest.raises(ValueError):
        enforce_monotone([0, 1, 2, float("nan"), 4, 5, 6])


def test_fit_quantiles_recovers_normal():
    fc = Forecast(mu=-1.5, sigma=2.0, family="normal")
    fit = fit_quantiles(quantiles_from_forecast(fc))
    assert fit["family"] == "normal"
    assert fit["mu"] == pytest.approx(-1.5, abs=1e-9)
    assert fit["sigma"] == pytest.approx(2.0, rel=1e-6)


def test_fit_quantiles_recovers_t_sd():
    fc = Forecast(mu=0.1, sigma=0.18, family="t", df=5.0)
    fit = fit_quantiles(quantiles_from_forecast(fc))
    assert fit["family"] == "t"
    assert fit["mu"] == pytest.approx(0.1, abs=1e-9)
    assert fit["sigma"] == pytest.approx(0.18, rel=1e-6)


def test_fit_quantiles_recovers_lognormal_moments():
    fc = Forecast(mu=0.03, sigma=0.15, family="lognormal")
    fit = fit_quantiles(quantiles_from_forecast(fc))
    assert fit["family"] == "lognormal"
    expected_mean = math.exp(0.03 + 0.5 * 0.15**2)
    expected_sd = math.sqrt((math.exp(0.15**2) - 1) * math.exp(2 * 0.03 + 0.15**2))
    assert fit["mu"] == pytest.approx(expected_mean, rel=1e-9)
    assert fit["sigma"] == pytest.approx(expected_sd, rel=1e-9)


def test_fit_quantiles_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_quantiles([1, 2, 3])
    with pytest.raises(ValueError):
        fit_quantiles([1, 2, 3, 3, 5, 6, 7])


def test_convolved_log_score_worked_example():
    # S = 0.5*ln(2π(σ²+SE²)) + (θ̂-μ)²/(2(σ²+SE²))
    # σ=1, SE=1, θ̂=3, μ=0  → 0.5*ln(4π) + 9/4
    expected = 0.5 * math.log(4.0 * math.pi) + 9.0 / 4.0
    assert convolved_log_score(3.0, 1.0, 0.0, 1.0) == pytest.approx(expected)


def test_convolved_log_score_se_only_raises_floor():
    # With θ̂ = μ, a larger SE only raises the log term (half of log variance).
    s_small = convolved_log_score(0.0, 0.1, 0.0, 0.2)
    s_large = convolved_log_score(0.0, 1.0, 0.0, 0.2)
    assert s_large > s_small


def test_convolved_log_score_penalizes_misses():
    hit = convolved_log_score(0.2, 0.1, 0.2, 0.2)
    miss = convolved_log_score(2.0, 0.1, 0.2, 0.2)
    assert miss > hit


def test_convolved_log_score_validates_inputs():
    with pytest.raises(ValueError):
        convolved_log_score(0.0, 0.1, 0.0, 0.0)
    with pytest.raises(ValueError):
        convolved_log_score(0.0, -0.1, 0.0, 0.2)
    with pytest.raises(ValueError):
        convolved_log_score(0.0, 0.1, 0.0, float("nan"))


def test_score_quantiles_matches_parametric():
    fc = Forecast(mu=0.2, sigma=0.15, family="normal")
    q = quantiles_from_forecast(fc)
    out = score_quantiles(0.3, 0.1, q)
    assert out["score"] == pytest.approx(convolved_log_score(0.3, 0.1, 0.2, 0.15), rel=1e-6)
    assert out["family"] == "normal"


def test_coverage_flags():
    q = quantiles_from_forecast(Forecast(mu=0.0, sigma=1.0, family="normal"))
    flags = coverage_flags(q, 0.0)
    assert flags == {"cov50": True, "cov80": True, "cov95": True}
    far = coverage_flags(q, 10.0)
    assert far == {"cov50": False, "cov80": False, "cov95": False}


def test_forecast_to_row_is_parseable_and_increasing():
    fc = Forecast(mu=0.0, sigma=1.0, family="t", df=5.0)
    row = forecast_to_row(fc)
    vals = [float(x) for x in row]
    assert all(vals[i] < vals[i + 1] for i in range(6))


# ---------------------------------------------------------------------------
# feature extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("standard deviation (SD) of the outcome", "standardized"),
        ("standardized effect size", "standardized"),
        ("percentage points", "pp"),
        ("percent", "pp"),
        ("proportion (0-1)", "proportion"),
        ("USD per month", "currency"),
        ("share of households", "proportion"),
        ("odds ratio", "ratio"),
        ("relative risk", "ratio"),
        ("log points", "logpoints"),
        ("percent change", "logpoints"),
        ("days", "count"),
        ("index points (0-100)", "index"),
        ("Likert scale 1-5", "index"),
        ("kilometers per hour", "other"),
        ("", "other"),
    ],
)
def test_classify_scale(unit, expected):
    assert classify_scale(unit) == expected


@pytest.mark.parametrize(
    "outcome,expected",
    [
        ("household consumption per capita", "consumption"),
        ("end-of-year math test score", "education"),
        ("depression symptoms", "mental_health"),
        ("child mortality", "health"),
        ("women's decision-making power", "empowerment"),
        ("crop yield per hectare", "agriculture"),
        ("voter turnout", "political"),
        ("reported crime victimization", "crime"),
        ("mobile internet adoption", "technology"),
        ("savings balance", "finance"),
        ("employment status", "labor"),
        ("monthly earnings", "income"),
        ("contraceptive use", "fertility"),
        ("internal migration", "migration"),
        ("summary index of the study outcomes", "other"),
    ],
)
def test_outcome_domains(outcome, expected):
    assert classify_outcome_domain(outcome)[0] == expected


@pytest.mark.parametrize(
    "contrast,expected",
    [
        ("cash transfer vs. control", "cash"),
        ("microfinance loan vs. control", "credit_savings"),
        ("in-kind transfer of agricultural inputs vs. control", "in_kind"),
        ("information campaign with text message reminders vs. control", "information"),
        ("skills training workshop vs. control", "training_education"),
        ("community health intervention vs. control", "health"),
        ("psychosocial mindset intervention vs. control", "psych_social"),
        ("policy regulation change vs. control", "policy"),
        ("community monitoring program vs. control", "community"),
        ("mobile app intervention vs. control", "technology"),
        ("program participation vs. control", "other"),
    ],
)
def test_treatment_domains(contrast, expected):
    assert classify_treatment_domain(contrast)[0] == expected


@pytest.mark.parametrize(
    "estimand,expected",
    [
        ("Intent-to-treat effect", "itt"),
        ("Treatment-on-the-treated effect", "att"),
        ("Local average treatment effect", "late"),
        ("Heterogeneous treatment effect for a subgroup", "subgroup"),
        ("Difference in treatment effects between groups", "interaction"),
        ("Regression coefficient", "other"),
    ],
)
def test_estimand_types(estimand, expected):
    assert classify_estimand(estimand, "") == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("12 months after the first transfer", 12.0),
        ("2 years", 24.0),
        ("6 weeks", pytest.approx(6 / 4.345, abs=1e-3)),
        ("18-month follow-up", 18.0),
        ("30 days", pytest.approx(30 / 30.44, abs=1e-3)),
        ("one year after baseline", 12.0),
        ("twenty-four months", 24.0),
        ("not specified", None),
        ("endline", None),
    ],
)
def test_parse_follow_up(text, expected):
    got = parse_follow_up(text)
    if expected is None:
        assert got is None
    else:
        assert got == expected


def test_parse_follow_up_falls_back_to_question():
    assert parse_follow_up("not specified", "measured 24 months later") == 24.0


def test_count_unspecified():
    assert count_unspecified("The follow-up is not specified.", "") == 1
    assert count_unspecified("Group is unspecified; timing not specified", "") == 2
    assert count_unspecified("All specified", "nothing here") == 0


def test_magnitude_hint_currency():
    assert parse_magnitude_hint("currency", "USD per month", "spending of USD 1.50 per day") == pytest.approx(1.5)
    assert parse_magnitude_hint("currency", "USD", "a grant of 2,000 dollars") == pytest.approx(2000.0)
    assert parse_magnitude_hint("standardized", "", "USD 500") is None
    assert parse_magnitude_hint("currency", "USD", "no amount here") is None


def test_span_hint_index():
    assert parse_span_hint("index", "index points", "measured on a scale from 0 to 100") == pytest.approx(100.0)
    assert parse_span_hint("index", "Likert scale 1–5", "how do you feel") == pytest.approx(4.0)
    assert parse_span_hint("standardized", "", "from 0 to 100") is None


def test_registry_sample_size():
    assert registry_sample_size({"study_id": "S1", "sample_size": "1,200 households"}) == 1200
    assert registry_sample_size({"sample size": 420}) == 420
    assert registry_sample_size({"other": "x"}) is None
    assert registry_sample_size(None) is None


def test_extract_features_default_question():
    f = extract_features(_q())
    assert f.scale == "currency"
    assert f.outcome_domain == "consumption"
    assert f.treatment_domain == "cash"
    assert f.estimand_type == "itt"
    assert f.follow_up_months == 12.0
    assert f.subgroup_population is False
    assert f.has_definitions is False


def test_extract_features_marks_subgroup_and_definitions():
    q = _q(population="Women aged 18-49", supporting_definitions="Higher values are better.")
    f = extract_features(q, registry={"sample_size": "40"})
    assert f.subgroup_population is True
    assert f.has_definitions is True
    assert f.sample_size == 40


# ---------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------


def test_standardized_prior_uses_domain_values():
    f = QuestionFeatures(scale="standardized", outcome_domain="education", treatment_domain="other", estimand_type="itt")
    pr = prior_for(f)
    assert pr.mu == pytest.approx(0.12)
    assert pr.sigma == pytest.approx(0.20)
    assert pr.family == "t"


def test_interaction_prior_has_zero_mean_and_wider_sigma():
    base = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt")
    inter = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="interaction")
    p_base, p_inter = prior_for(base), prior_for(inter)
    assert p_inter.mu == 0.0
    assert p_inter.sigma == pytest.approx(p_base.sigma * 1.4)


def test_unspecified_widens_sigma():
    base = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt")
    uns = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt", unspecified=2)
    assert prior_for(uns).sigma > prior_for(base).sigma
    assert prior_for(uns).sigma == pytest.approx(prior_for(base).sigma * 1.16)


def test_small_sample_widens_sigma():
    base = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt", sample_size=500)
    small = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt", sample_size=25)
    assert prior_for(small).sigma == pytest.approx(prior_for(base).sigma * 1.30)


def test_long_follow_up_shrinks_mean_and_widens_sigma():
    base = QuestionFeatures(scale="standardized", outcome_domain="education", treatment_domain="training_education", estimand_type="itt", follow_up_months=12.0)
    long = QuestionFeatures(scale="standardized", outcome_domain="education", treatment_domain="training_education", estimand_type="itt", follow_up_months=60.0)
    p_base, p_long = prior_for(base), prior_for(long)
    assert p_long.mu < p_base.mu
    assert p_long.sigma > p_base.sigma


def test_ratio_prior_is_lognormal_and_positive_quantiles():
    f = QuestionFeatures(scale="ratio", outcome_domain="health", treatment_domain="health", estimand_type="itt")
    pr = prior_for(f)
    assert pr.family == "lognormal"
    q = quantiles_from_forecast(Forecast(mu=pr.mu, sigma=pr.sigma, family=pr.family, df=pr.df))
    assert all(x > 0 for x in q)


def test_currency_prior_uses_magnitude_hint():
    small = QuestionFeatures(scale="currency", outcome_domain="other", treatment_domain="cash", estimand_type="itt", magnitude_hint=1.5)
    large = QuestionFeatures(scale="currency", outcome_domain="other", treatment_domain="cash", estimand_type="itt", magnitude_hint=2000.0)
    assert prior_for(small).sigma < prior_for(large).sigma
    assert prior_for(large).sigma == pytest.approx(0.4 * 2000.0)


def test_index_prior_uses_span_hint():
    f = QuestionFeatures(scale="index", outcome_domain="other", treatment_domain="other", estimand_type="itt", span_hint=100.0)
    pr = prior_for(f)
    assert pr.sigma == pytest.approx(12.5)
    assert pr.mu == pytest.approx(4.0)


def test_prior_sigma_never_below_floor():
    f = QuestionFeatures(scale="standardized", outcome_domain="crime", treatment_domain="information", estimand_type="interaction")
    pr = prior_for(f)
    assert pr.sigma >= MIN_SIGMA["standardized"]


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_zero_baseline_is_wide_and_zero_centred():
    fc = BaselineZeroForecaster().forecast(_q())
    assert fc.mu == 0.0
    assert fc.sigma == 100.0
    assert fc.family == "normal"


def test_zero_baseline_ratio_lognormal():
    fc = BaselineZeroForecaster().forecast(
        _q(unit="odds ratio", question="...", follow_up="", estimand="Treatment-on-the-treated effect")
    )
    assert fc.family == "lognormal"
    assert fc.mu == 0.0


def test_global_baseline_ignores_treatment_domain():
    f1 = extract_features(_q(treatment_contrast="information campaign vs. control"))
    f2 = extract_features(_q(treatment_contrast="cash transfer vs. control"))
    m = BaselineGlobalPriorForecaster()
    assert m.forecast(_q(), feats=f1).mu == m.forecast(_q(), feats=f2).mu


def test_prior_forecaster_rationale_and_differences():
    cash = PriorForecaster().forecast(_q(unit="standard deviation (SD) of the outcome"))
    info = PriorForecaster().forecast(
        _q(
            unit="standard deviation (SD) of the outcome",
            treatment_contrast="information campaign vs. control",
            question="What will the paper report as the intent-to-treat effect of the information campaign on household consumption per capita, in standard deviations, 12 months after?",
        )
    )
    assert "features" in cash.rationale and "prior" in cash.rationale
    assert cash.mu > info.mu
    # A currency prior has an unknown sign (mu = 0) but the information
    # contrast is still narrower.
    cash_c = PriorForecaster().forecast(_q())
    info_c = PriorForecaster().forecast(_q(treatment_contrast="information campaign vs. control"))
    assert info_c.sigma < cash_c.sigma


def test_prior_forecaster_standardized_uses_domain():
    fc = PriorForecaster().forecast(
        _q(unit="standard deviation (SD) of the outcome", outcome="end-of-year math test score", treatment_contrast="skills training workshop vs. control", estimand="Intent-to-treat effect", follow_up="12 months")
    )
    assert 0.0 < fc.mu < 0.5
    assert fc.family == "t"


def test_empirical_bayes_shrinks_toward_prior():
    rows = [
        {"scale": "standardized", "outcome_domain": "education", "effect": "0.3"},
        {"scale": "standardized", "outcome_domain": "education", "effect": "0.3"},
        {"scale": "standardized", "outcome_domain": "education", "effect": "0.3"},
    ]
    model = EmpiricalBayesModel(k=20.0).fit(rows)
    f = QuestionFeatures(scale="standardized", outcome_domain="education", treatment_domain="other", estimand_type="itt")
    mu, sigma = model.blend(f, prior_mu=0.0, prior_sigma=0.2)
    assert 0.0 < mu < 0.3  # between prior and data
    w = 3.0 / 23.0
    assert mu == pytest.approx(w * 0.3)
    assert sigma > 0


def test_empirical_bayes_weight_grows_with_n():
    f = QuestionFeatures(scale="standardized", outcome_domain="health", treatment_domain="other", estimand_type="itt")
    m_small = EmpiricalBayesModel(k=20.0).fit(
        [{"scale": "standardized", "outcome_domain": "health", "effect": "0.4"}] * 5
    )
    m_large = EmpiricalBayesModel(k=20.0).fit(
        [{"scale": "standardized", "outcome_domain": "health", "effect": "0.4"}] * 50
    )
    mu_small, _ = m_small.blend(f, 0.0, 0.2)
    mu_large, _ = m_large.blend(f, 0.0, 0.2)
    assert mu_large > mu_small


def test_empirical_bayes_falls_back_when_cell_missing():
    model = EmpiricalBayesModel().fit(
        [{"scale": "standardized", "outcome_domain": "health", "effect": "0.2"}] * 4
    )
    f = QuestionFeatures(scale="pp", outcome_domain="education", treatment_domain="other", estimand_type="itt")
    assert model.blend(f, 0.5, 1.0) == (0.5, 1.0)


def test_empirical_bayes_from_csv(tmp_path):
    p = tmp_path / "corpus.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scale", "outcome_domain", "effect"])
        w.writeheader()
        for e in ("0.1", "0.2", "0.3"):
            w.writerow({"scale": "standardized", "outcome_domain": "education", "effect": e})
    model = EmpiricalBayesModel.from_csv(str(p))
    assert model.by_cell[("standardized", "education")].n == 3


def test_get_forecaster_names():
    assert isinstance(get_forecaster("zero"), BaselineZeroForecaster)
    assert isinstance(get_forecaster("global"), BaselineGlobalPriorForecaster)
    assert isinstance(get_forecaster("prior"), PriorForecaster)
    with pytest.raises(ValueError):
        get_forecaster("eb")
    with pytest.raises(ValueError):
        get_forecaster("nope")


# ---------------------------------------------------------------------------
# data reading / submission validation
# ---------------------------------------------------------------------------


def test_read_questions_handles_multiline_and_bom(tmp_path):
    p = tmp_path / "q.csv"
    text = (
        "\ufeffquestion_id,study_id,question,unit,outcome,treatment_contrast,population,follow_up,estimand,supporting_definitions\n"
        'S1::Q1,S1,"Line one\nLine two, with comma",USD per month,consumption,cash vs control,All,12 months,Intent-to-treat effect,\n'
    )
    p.write_text(text, encoding="utf-8")
    qs = read_questions_list(str(p))
    assert len(qs) == 1
    assert "Line two" in qs[0].question


def test_read_questions_missing_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("question_id,study_id\nS1::Q1,S1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_questions(str(p)))


def test_read_resolved_skips_bad_rows(tmp_path):
    p = tmp_path / "res.csv"
    p.write_text("question_id,study_id,theta_hat,se\nQ1,S1,0.5,0.1\nQ2,S1,oops,0.1\n", encoding="utf-8")
    rows = read_resolved(str(p))
    assert len(rows) == 1 and rows[0]["question_id"] == "Q1"


def test_read_docx_text(tmp_path):
    p = tmp_path / "pap.docx"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Sample size: 400</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Primary outcome: math score</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("word/document.xml", xml)
    text = read_docx_text(str(p))
    assert "Sample size: 400" in text and "math score" in text


def test_load_pap_texts(tmp_path):
    d = tmp_path / "paps" / "S1"
    d.mkdir(parents=True)
    (d / "pap.txt").write_text("Plan A", encoding="utf-8")
    (d / "pap2.md").write_text("Plan B", encoding="utf-8")
    out = load_pap_texts(str(tmp_path / "paps"))
    assert "Plan A" in out["S1"] and "Plan B" in out["S1"]


def test_load_registry_fields(tmp_path):
    p = tmp_path / "reg.csv"
    p.write_text("study_id,sample_size,title\nS1,500,Study One\nS2,120,Study Two\n", encoding="utf-8")
    reg = load_registry_fields(str(p))
    assert set(reg) == {"S1", "S2"}
    assert reg["S1"]["sample_size"] == "500"
    assert load_registry_fields(None) == {}


def test_submission_roundtrip_and_validation(tmp_path):
    qpath = tmp_path / "q.csv"
    _write_questions_csv(qpath, [{"question_id": "Q1", "study_id": "S1", "question": "What?"}, {"question_id": "Q2", "study_id": "S1", "question": "What?"}])
    rows = [submission_row(qid, Forecast(mu=0.1, sigma=0.2)) for qid in ("Q1", "Q2")]
    spath = tmp_path / "sub.csv"
    assert write_submission(rows, str(spath)) == 2
    rep = validate_submission(str(spath), str(qpath))
    assert rep.ok and rep.n_rows == 2 and rep.n_questions == 2
    assert len(read_submission(str(spath))["Q1"]) == 7


def test_validation_detects_missing_question(tmp_path):
    qpath = tmp_path / "q.csv"
    _write_questions_csv(qpath, [{"question_id": "Q1"}, {"question_id": "Q2"}])
    spath = tmp_path / "sub.csv"
    write_submission([submission_row("Q1", Forecast(mu=0.0, sigma=1.0))], str(spath))
    rep = validate_submission(str(spath), str(qpath))
    assert not rep.ok and any("missing" in e for e in rep.errors)


def test_validation_detects_duplicate_and_nonmonotone(tmp_path):
    spath = tmp_path / "sub.csv"
    with open(spath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id"] + QUANTILE_COLS)
        w.writerow(["Q1", "0", "1", "2", "3", "2.5", "5", "6"])  # q75 < q50
        w.writerow(["Q1", "0", "1", "2", "3", "4", "5", "6"])  # duplicate
    rep = validate_submission(str(spath))
    assert not rep.ok
    assert any("strictly increasing" in e for e in rep.errors)
    assert any("duplicate" in e for e in rep.errors)


def test_validation_detects_nan_and_bad_probability(tmp_path):
    spath = tmp_path / "sub.csv"
    with open(spath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id"] + QUANTILE_COLS + ["p_abstract"])
        w.writerow(["Q1", "0", "1", "2", "3", "4", "5", "nan", ""])
        w.writerow(["Q2", "0", "1", "2", "3", "4", "5", "6", "1.5"])
    rep = validate_submission(str(spath))
    assert not rep.ok
    assert any("not finite" in e for e in rep.errors)
    assert any("outside [0,1]" in e for e in rep.errors)


def test_validation_missing_quantile_column(tmp_path):
    spath = tmp_path / "sub.csv"
    spath.write_text("question_id,q50\nQ1,0.5\n", encoding="utf-8")
    rep = validate_submission(str(spath))
    assert not rep.ok and any("missing columns" in e for e in rep.errors)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def test_evaluate_trial_equal_weighting():
    # Trial A: one question score computed from forecast; trick: compare two
    # identical questions in A and B but B has an extra resolved question.
    fc = Forecast(mu=0.0, sigma=1.0, family="normal")
    q = quantiles_from_forecast(fc)
    resolved = [
        {"question_id": "A1", "study_id": "A", "theta_hat": 0.0, "se": 0.1},
        {"question_id": "B1", "study_id": "B", "theta_hat": 0.0, "se": 0.1},
        {"question_id": "B2", "study_id": "B", "theta_hat": 2.0, "se": 0.1},
    ]
    forecasts = {"A1": q, "B1": q, "B2": q}
    rep = evaluate_forecasts(forecasts, resolved)
    s_hit = convolved_log_score(0.0, 0.1, 0.0, 1.0)
    s_miss = convolved_log_score(2.0, 0.1, 0.0, 1.0)
    expected = (s_hit + (s_hit + s_miss) / 2.0) / 2.0
    assert rep["score"] == pytest.approx(expected)
    assert rep["n_trials"] == 2
    assert rep["n_resolved_questions"] == 3


def test_evaluate_reports_missing_and_breakdowns():
    fc = Forecast(mu=0.1, sigma=0.2, family="normal")
    q = quantiles_from_forecast(fc)
    resolved = [
        {"question_id": "Q1", "study_id": "S1", "theta_hat": 0.1, "se": 0.05},
        {"question_id": "Q2", "study_id": "S1", "theta_hat": 0.1, "se": 0.05},
    ]
    feats = {
        "Q1": QuestionFeatures(scale="standardized", outcome_domain="education"),
    }
    rep = evaluate_forecasts({"Q1": q}, resolved, feats)
    assert rep["n_missing_forecasts"] == 1
    assert rep["by_scale"]["standardized"]["n_questions"] == 1
    assert rep["by_domain"]["education"]["score"] == pytest.approx(rep["score"])
    assert rep["coverage"]["cov95"] in (0.0, 1.0)


def test_bootstrap_diff_identical_is_zero():
    a = {f"T{i}": float(i) for i in range(20)}
    out = bootstrap_diff(a, a, n_boot=200)
    assert out["mean_diff"] == 0.0
    assert out["ci_lo"] == 0.0 and out["ci_hi"] == 0.0
    assert out["p_b_better"] == 1.0


def test_bootstrap_diff_detects_improvement():
    a = {f"T{i}": 0.0 for i in range(30)}
    b = {f"T{i}": 1.0 for i in range(30)}
    out = bootstrap_diff(a, b, n_boot=300, seed=1)
    assert out["mean_diff"] == pytest.approx(-1.0)
    assert out["ci_hi"] < 0.0
    assert out["p_b_better"] == 0.0


def test_compare_forecasts_table():
    fc = Forecast(mu=0.0, sigma=0.3, family="normal")
    q = quantiles_from_forecast(fc)
    resolved = [
        {"question_id": f"Q{i}", "study_id": f"S{i}", "theta_hat": 0.1 * (i % 3), "se": 0.1}
        for i in range(12)
    ]
    forecasts = {"wide": {r["question_id"]: q for r in resolved}, "tight": {r["question_id"]: q for r in resolved}}
    out = compare_forecasts(forecasts, resolved, baseline="wide", n_boot=200)
    assert set(out["table"]) == {"wide", "tight"}
    assert "vs_baseline" not in out["table"]["wide"]
    assert out["table"]["tight"]["vs_baseline"]["baseline"] == "wide"


# ---------------------------------------------------------------------------
# synthetic demo & CLI
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synth_bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    paths = generate_synthetic(str(out), seed=7, n_trials=25, corpus_rows=200)
    return paths


def test_synthetic_bundle_files_and_schema(synth_bundle):
    for key in ("questions", "registry", "resolved", "truth_meta", "training_corpus"):
        assert os.path.exists(synth_bundle[key]), key
    qs = read_questions_list(synth_bundle["questions"])
    assert len(qs) > 25
    assert all(q.question_id and q.study_id for q in qs)
    res = read_resolved(synth_bundle["resolved"])
    assert all(r["se"] > 0 for r in res)
    with open(synth_bundle["questions"], newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for col in ("question_id", "study_id", "question", "unit", "outcome", "treatment_contrast", "population", "follow_up", "estimand"):
            assert col in reader.fieldnames
    assert os.path.isdir(synth_bundle["paps_dir"])
    studies = os.listdir(synth_bundle["paps_dir"])
    assert len(studies) == 25
    assert os.path.exists(os.path.join(synth_bundle["paps_dir"], studies[0], "pap.txt"))


def test_synthetic_prior_beats_zero_baseline(synth_bundle):
    from papcast.data import read_resolved as rr
    from papcast.model import forecast_questions

    qs = read_questions_list(synth_bundle["questions"])
    registry = load_registry_fields(synth_bundle["registry"])
    resolved = rr(synth_bundle["resolved"])
    results = {}
    for name, forecaster in (
        ("zero", BaselineZeroForecaster()),
        ("prior", PriorForecaster()),
    ):
        forecasts = {}
        for q, feats, fc in forecast_questions(qs, forecaster, registry):
            forecasts[q.question_id] = quantiles_from_forecast(fc)
        results[name] = evaluate_forecasts(forecasts, resolved)
    assert results["prior"]["score"] < results["zero"]["score"]
    assert results["zero"]["coverage"]["cov95"] > 0.9  # deliberately wide


def test_package_never_imports_pandas():
    # The pipeline uses the standard library csv module only.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg = os.path.join(root, "papcast")
    for name in os.listdir(pkg):
        if name.endswith(".py"):
            src = open(os.path.join(pkg, name), encoding="utf-8").read()
            assert "import pandas" not in src and "from pandas" not in src, name


# ---------------------------------------------------------------------------
# LLM helpers (Open division only; no network)
# ---------------------------------------------------------------------------


def test_build_prompt_contains_question_fields():
    p = build_prompt(_q(), "Sample size: 500\nPrimary outcome: consumption")
    assert "USD per month" in p
    assert "Sample size: 500" in p
    assert "Return ONLY a JSON object" in p


def test_parse_llm_forecast_fenced_json():
    text = '```json\n{"median": 0.12, "sd": 0.2, "direction": "positive", "p_report": 0.6, "reason": "literature"}\n```'
    out = parse_llm_forecast(text)
    assert out["median"] == 0.12 and out["sd"] == 0.2 and out["direction"] == "positive"
    assert out["p_report"] == 0.6


def test_parse_llm_forecast_handles_extra_text_and_invalid_direction():
    text = 'Here is my forecast: {"median": 1.0, "sd": 0.5, "direction": "maybe", "p_report": 3}'
    out = parse_llm_forecast(text)
    assert out["direction"] == "null" and out["p_report"] is None


def test_parse_llm_forecast_rejects_bad():
    with pytest.raises(ValueError):
        parse_llm_forecast("no json here")
    with pytest.raises(ValueError):
        parse_llm_forecast('{"median": 1.0}')
    with pytest.raises(ValueError):
        parse_llm_forecast('{"median": 1.0, "sd": 0}')
    with pytest.raises(ValueError):
        parse_llm_forecast('{"median": 1.0, "sd": 0.2')


def test_forecast_from_response_and_combine():
    fc = forecast_from_response('{"median": 0.2, "sd": 0.15, "direction": "positive"}')
    assert fc.family == "t" and fc.mu == 0.2 and fc.sigma == 0.15
    mu, sigma = combine_with_prior(0.2, 0.15, 0.1, 0.18, weight_llm=0.5)
    assert 0.1 < mu < 0.2
    assert 0.15 < sigma < 0.18


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_synth_forecast_validate_evaluate(tmp_path, capsys):
    out = tmp_path / "demo"
    assert cli_main(["demo", "--out", str(out), "--trials", "20", "--corpus", "150", "--n-boot", "100"]) == 0
    report = json.loads((out / "synthetic_demo_report.json").read_text(encoding="utf-8"))
    assert report["n_questions"] > 20
    assert set(report["validations"]) == {"baseline-zero", "baseline-global", "papcast-prior", "papcast-eb"}
    assert all(v["ok"] for v in report["validations"].values())
    assert report["table"]["papcast-prior"]["score"] < report["table"]["baseline-zero"]["score"]
    assert len(report["sample_forecasts"]) <= 8

    # forecast CLI on the generated questions with the EB model
    sub = tmp_path / "sub.csv"
    audit = tmp_path / "audit.csv"
    rc = cli_main(
        [
            "forecast",
            "--questions",
            str(out / "synth" / "forecaster_questions.csv"),
            "--registry",
            str(out / "synth" / "supplied_sources" / "registry_fields.csv"),
            "--paps",
            str(out / "synth" / "supplied_sources" / "paps"),
            "--eb-corpus",
            str(out / "synth" / "training_corpus.csv"),
            "--model",
            "eb",
            "--out",
            str(sub),
            "--audit-out",
            str(audit),
        ]
    )
    assert rc == 0 and sub.exists() and audit.exists()
    assert cli_main(["validate", "--submission", str(sub), "--questions", str(out / "synth" / "forecaster_questions.csv")]) == 0
    ev = tmp_path / "eval.json"
    assert cli_main(["evaluate", "--submission", str(sub), "--resolved", str(out / "synth" / "resolved.csv"), "--questions", str(out / "synth" / "forecaster_questions.csv"), "--out", str(ev)]) == 0
    data = json.loads(ev.read_text(encoding="utf-8"))
    assert data["n_resolved_questions"] > 0 and math.isfinite(data["score"])


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0


# ---------------------------------------------------------------------------
# public docs hygiene (no personal contact details in tracked docs)
# ---------------------------------------------------------------------------


def test_public_docs_have_no_personal_contact_details():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("README.md", "SUBMISSION.md"):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8").read()
        assert not re.search(r"010[- ]?\d{4}[- ]?\d{4}", text), name
        assert "@gmail.com" not in text, name
        assert "@naver.com" not in text, name
