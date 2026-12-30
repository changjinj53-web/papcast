# PAPCast — architecture

## 1. Data model

Three inputs map to one output.

```
forecaster_questions.csv   (question_id, study_id, question, unit, outcome,
                             treatment_contrast, population, follow_up, estimand,
                             supporting_definitions)
supplied_sources/registry_fields.csv   (study_id → any registry columns; sample_size read)
supplied_sources/paps/<study_id>/*     (PDF / DOCX / TXT pre-analysis plans)
        │
        ▼
QuestionFeatures  ──►  Prior  ──►  Forecast(mu, sigma, family, df, rationale)
        │
        ▼
submission.csv  (question_id, q025, q10, q25, q50, q75, q90, q975, p_abstract, p_paper)
```

`Question` and `Forecast` live in `papcast/schema.py`. `Forecast.sigma` is always the **standard deviation in the question's unit** (for log-normal forecasts it is the log-scale SD and `mu` the log-mean; see the docstring).

## 2. Module map

| module | responsibility | key entry points |
| --- | --- | --- |
| `schema.py` | constants and dataclasses | `Question`, `Forecast`, `QUANTILE_COLS`, `QUANTILE_LEVELS` |
| `quantiles.py` | seven quantiles from a family; distribution fitting from quantiles; convolved log score; coverage flags | `quantiles_from_forecast`, `fit_quantiles`, `convolved_log_score`, `score_quantiles` |
| `features.py` | deterministic text/regex features | `extract_features`, `classify_scale`, `classify_outcome_domain`, `classify_treatment_domain`, `classify_estimand`, `parse_follow_up` |
| `priors.py` | prior library and multiplicative adjustments | `prior_for`, `DOMAIN_STANDARDIZED`, `SCALE_BASE`, `TREATMENT_MULT`, `ESTIMAND_MULT` |
| `model.py` | baselines, main forecaster, empirical Bayes | `BaselineZeroForecaster`, `BaselineGlobalPriorForecaster`, `PriorForecaster`, `EmpiricalBayesModel`, `forecast_questions` |
| `data.py` | CSV streaming (stdlib `csv`), registry, PAP text | `read_questions`, `read_resolved`, `load_registry_fields`, `load_pap_texts` |
| `submission.py` | write and validate the upload CSV | `submission_row`, `write_submission`, `validate_submission`, `read_submission` |
| `evaluate.py` | trial-weighted scoring, breakdowns, bootstrap | `evaluate_forecasts`, `compare_forecasts`, `bootstrap_diff` |
| `llm.py` | Open-division-only prompt builder and strict-JSON parser | `build_prompt`, `parse_llm_forecast`, `forecast_from_response`, `combine_with_prior` |
| `synth.py` | synthetic bundle (questions, registry, PAPs, resolved, corpus) | `generate_synthetic` |
| `cli.py` | `synth / forecast / validate / evaluate / demo` | `main` |

## 3. Forecast flow (one question)

1. `extract_features(q, registry, pap_text)` →
   - `scale` ∈ {standardized, pp, proportion, currency, logpoints, ratio, count, index, other}
   - `outcome_domain`, `treatment_domain`, `estimand_type`
   - `follow_up_months` (float or None), `unspecified` (count), `has_definitions`, `subgroup_population`
   - `sample_size` (from registry), `magnitude_hint` (currency amounts in the question), `span_hint` (stated scale range), `direction_hint`, `pap_chars`
2. `prior_for(features)` →
   - `standardized`: `(mu, sigma)` = `DOMAIN_STANDARDIZED[domain]`
   - other scales: `(base_mu, base_sd)` × `domain_factor(domain)`; currency and count use `magnitude_hint` / `span_hint`; index/other use `span_hint`
   - ratio: `family = "lognormal"`, `(mu, sigma)` on the log scale
   - multiply by treatment, estimand, subgroup, follow-up, unspecified, definition and sample-size factors; floor sigma by `MIN_SIGMA`
3. Optional `EmpiricalBayesModel.blend(features, mu, sigma)`:
   - cell `(scale, outcome_domain)` needs n ≥ 2; weight `w = n/(n + k)` (k = 20); variance includes the between component
4. `Forecast(mu, sigma, family, df, rationale)` → `quantiles_from_forecast` → `forecast_to_row` (8 significant digits, strictly increasing).

Invariants enforced in code: sigma > 0; quantiles finite and strictly increasing (ties are opened by `enforce_monotone`); ratio forecasts use log-normal quantiles (positive).

## 4. Scoring

For a resolved question `(θ̂, SE)` and a forecast with fitted mean μ̃ and SD σ̃:

```
S_q = 0.5 · ln(2π(σ̃² + SE²)) + (θ̂ − μ̃)² / (2(σ̃² + SE²))
```

`fit_quantiles` converts the seven submitted quantiles into `(μ̃, σ̃)` by least squares:
- normal: `q = μ + σ·z_p`
- Student-t over df ∈ {30, 15, 8, 5, 4, 3.5}: `q = loc + scale·t_p(df)`, `σ = scale·sqrt(df/(df−2))`
- log-normal (when all q > 0): `ln q = μ_log + σ_log·z_p`; report the log-normal mean and SD
- choose the candidate with the smallest SSE on the original scale (ties go to the simpler normal).

Aggregation reproduces the organisers' rule: question scores → mean within trial → mean across trials. Every trial counts equally regardless of how many questions it has.

Coverage is measured against `true_effect` when that column exists (synthetic data), otherwise against `θ̂`; the forecast targets the true effect, so nominal coverage is expected to be slightly conservative relative to the convolved score.

Bootstrap: paired resample of shared trials (default 2,000 draws, seed 42); the reported difference is `mean(score_model − score_baseline)`, so **negative is better**.

## 5. Scaling to ~53,000 questions

- Input is streamed with `csv.DictReader`; `read_questions_list` is only used by the CLI for convenience (~53k small dataclasses fit in memory).
- Forecasting is `O(total text length)` with compiled regexes; no cross-question dependencies.
- `fit_quantiles` is called only during evaluation (resolved questions), not during forecasting.
- The submission CSV is written with `csv.DictWriter` and can be validated in a second streaming pass; the validator reports at most 200 errors and 50 warnings.

## 6. Extension points

- **LLM features (Open division):** `llm.build_prompt` + `parse_llm_forecast` + `combine_with_prior`; never imported by the default pipeline.
- **Curated 3ie effects:** a CSV with `scale, outcome_domain, effect` (and anything else you want to keep) feeds `EmpiricalBayesModel.from_csv`. Add `se`/`n` columns for weighting if wanted.
- **Official scoring code:** replace `fit_quantiles` in `evaluate.py` with the released conversion when submissions open.
- **Prior recalibration:** edit `DOMAIN_STANDARDIZED`, `SCALE_BASE`, `TREATMENT_MULT`, `ESTIMAND_MULT` in `priors.py`; all changes are covered by tests.

## 7. Testing

`tests/test_papcast.py` (129 tests, ~1 s) covers scale/domain/treatment/estimand rules, follow-up parsing, magnitude/span hints, prior adjustments, all three quantile families and their round-trip fits, the convolved log score worked example, empirical-Bayes shrinkage, CSV edge cases (BOM, multiline fields, missing columns), DOCX text extraction, submission validation failures, trial-equal weighting, bootstrap CIs, the synthetic pipeline (beats the zero baseline) and every CLI subcommand. One test checks that public docs carry no phone number or personal mail address.
