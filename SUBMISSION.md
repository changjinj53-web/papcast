# PAPCast — AI & Social Science Prediction League (submission draft)

> Competition: **AI & Social Science Prediction League** — https://www.drivendata.org/competitions/317/ai-social-science-prediction-league/
> Host: DrivenData × Agency Fund / SSRC / 3ie · Prize pool: **$500,000** ($80,000 / $50,000 / $40,000 / $30,000 / $20,000 per division + six $10,000 round prizes)
> Registration open now (Dec 2026) · submissions open **late January 2027** · Round 1 lock **2027-03-01 23:59 UTC** (2027-03-02 08:59 KST) · rounds Mar–May, Jun–Aug, Sep–Nov 2027 · final stretch Dec 2027–Feb 2028 · winners early 2028.
> Status: **DRAFT — not enrolled, not submitted.** Items marked `[TO FILL]` need the real-data run (see the checklist at the end).

---

## 1. Submission metadata

- **Project name:** PAPCast
- **Code:** https://github.com/changjinj53-web/papcast `[TO FILL if the repository URL changes]` (MIT licence)
- **Team:** solo — Changjin Jung `[TO FILL: add teammates if any]`
- **Divisions entered:** Reproducible (primary) and Open (optional) `[TO FILL: choose before 2027-03-01]`
- **One-line summary:** Deterministic, auditable priors over a question's unit, outcome domain, treatment contrast and estimand turn each pre-analysis-plan question into seven calibrated quantiles, with a local convolved-log-score backtest behind every change.

---

## 2. Method summary (Open division — public methods summary)

### 2.1 Task and metric

Each of ~53,000 forecasting questions asks for one estimate an ongoing social-science RCT plans to report, in the trial's own unit. For resolved questions the organisers score the seven submitted quantiles (`q025` … `q975`) after converting them to a distribution, using the convolved log score

```
S_q = 0.5 · log(2π(σ̃² + SE²)) + (θ̂ − θ̃)² / (2(σ̃² + SE²))
```

where θ̂ is the estimate the paper reports and SE its standard error. Question scores are averaged within each trial and then across trials; every scored trial counts equally.

### 2.2 Forecasting pipeline

1. **Parse the question.** Classify the unit into one of nine scale types (standardized SD units, percentage points, proportion, currency, log points, ratio, count, index, other) and the outcome, treatment contrast and estimand into 15 / 11 / 6 keyword domains. Parse the follow-up horizon to months, count unspecified fields, and read sample size from `registry_fields.csv` when present.
2. **Start from a domain prior.** Standardized questions start from an outcome-domain mean and between-question SD (0.05–0.12 SD mean; 0.12–0.22 SD spread). Other scales start from a scale-specific base (e.g. percentage points 1.2 ± 3.0; proportion 0.02 ± 0.05; USD 0 ± max(10, 0.4 × amount mentioned)) scaled by the same domain factor. Ratio questions use a log-normal (log-mean 0.03, log-SD 0.15).
3. **Adjust with question features.** Multiply the mean and width by explicit, logged factors: treatment contrast (e.g. information ×0.80 width; cash ×1.15 mean), estimand (interaction → mean 0, width ×1.4; subgroup mean ×0.85, width ×1.20), named-subgroup population (×1.15 width), follow-up > 24 / > 48 months (wider, slightly attenuated), unspecified fields (×1.08 each), missing definitions (×1.03), small sample (< 30 / 60 / 150 → ×1.30 / 1.15 / 1.05).
4. **Optionally blend a corpus estimate.** An empirical-Bayes layer records `(scale, outcome_domain)` counts, means and variances from resolved effects and blends them with the prior at weight `w = n / (n + 20)`; variance adds the within-cell, prior and between-component terms. It is used only if a backtest shows it helps.
5. **Emit seven quantiles.** Student-t (df = 5) quantiles for magnitude forecasts — slightly heavier tails than the normal, as a miss-hedge — and log-normal quantiles for ratio units so no quantile is negative.
6. **Validate before upload.** A local validator enforces every upload rule (row for every question, seven finite strictly increasing quantiles, optional probabilities in [0, 1]). `[TO FILL: validate the real 53k-row submission.]`

### 2.3 What is used from the data

- `forecaster_questions.csv`: question, unit, outcome, treatment contrast, population, follow-up, estimand, supporting definitions.
- `supplied_sources/registry_fields.csv`: sample size only (for the small-sample width adjustment).
- `supplied_sources/paps/`: the PAP text is read only for an audit column (`pap_chars`); the deterministic model does not depend on it. `[TO FILL: state whether Open-division LLM features from the PAPs are used.]`
- `training_corpus`: the 3ie papers are not used by `papcast-prior`. `[TO FILL: describe the curated effect table and its licence if `papcast-eb` is used.]`

### 2.4 Validation

Every change is checked on resolved questions with (a) the trial-weighted convolved log score, (b) paired trial-level bootstrap 95 % CIs against the baselines (`baseline-zero` = scale-only wide prior; `baseline-global` = domain-blind prior), and (c) central-interval coverage at 50 / 80 / 95 %. Real-data backtest numbers: `[TO FILL]`.

---

## 3. Reproducible-division notes

- **Deterministic and offline.** The prior pipeline is `numpy` + `scipy` + standard library only; it makes no network calls, uses no hosted APIs and no pretrained weights.
- **Compute.** Forecasting ~53,000 questions is a single streaming pass with regex and arithmetic; `[TO FILL: measured runtime/memory on the real prediction set]`.
- **Licence.** MIT (see `LICENSE`). All code, documentation and any weights (none) are released under MIT.
- **Data.** Only the competition-provided files are used; no external data. `[TO FILL if the 3ie corpus effect table is added: it is open-access CC BY / public domain per paper and will be shared.]`

---

## 4. Results and round log (fill as the competition runs)

### Round 0 — registration (December 2026)

- [ ] Account created (18+), one account only.
- [ ] **Compete!** pressed on the DrivenData page (free, no card).
- [ ] `forecaster_questions.csv`, `supplied_sources.zip` downloaded; SHA-256 and date recorded.

### Round 1 — lock 2027-03-01 23:59 UTC

- [ ] Second batch of trials (mid-January 2027) added; `forecast` re-run; row count matches the final prediction set.
- [ ] `validate` returns ok on the final file.
- [ ] Submission uploaded with ≥ 24 h margin; screenshot/confirmation saved.
- Leaderboard: `[TO FILL — score, rank, number of teams]`
- Backtest on closed trials: `[TO FILL — table: model, score, Δ vs baseline (95 % CI), coverage 50/80/95]`

### Round 2 — lock ~late May 2027

- Changes: `[TO FILL]` · Leaderboard: `[TO FILL]`

### Round 3 — lock ~late August 2027

- Changes: `[TO FILL]` · Leaderboard: `[TO FILL]`

### Final stretch — Dec 2027–Feb 2028

- Final submission: `[TO FILL]` · Final ranking and prize: `[TO FILL]`

### Overall prizes (per division)

| Place | Open | Reproducible |
| --- | ---: | ---: |
| 1st | $80,000 | $80,000 |
| 2nd | $50,000 | $50,000 |
| 3rd | $40,000 | $40,000 |
| 4th | $30,000 | $30,000 |
| 5th | $20,000 | $20,000 |
| Round 1–3 winner | $10,000 each | $10,000 each |

Special recognition awards (no cash): Best student entry, Best prediction of experimental effects, Best prediction of heterogeneous treatment effects, Most efficient Reproducible entry, Best prediction of reported results.

---

## 5. Pre-submission checklist

- [ ] Confirm eligibility: 18+, legal resident of a non-sanctioned country (Korea eligible; Russia excluded), natural person, no legal entity.
- [ ] Read the finalised rules and the scoring code (due when submissions open) and update `quantiles.fit_quantiles` if the quantile-to-distribution conversion differs.
- [ ] Verify units on a random sample of 200 questions with the `--audit-out` table; spot-check 20 currency questions by hand.
- [ ] Run `python -m papcast forecast --questions data/forecaster_questions.csv --registry data/supplied_sources/registry_fields.csv --paps data/supplied_sources/paps --model prior --out build/submission.csv --audit-out build/audit.csv`.
- [ ] Run `python -m papcast validate --submission build/submission.csv --questions data/forecaster_questions.csv` and keep the JSON report.
- [ ] Optional: build a resolved backtest set from the worked example + any closed trials, evaluate each change with paired bootstrap CIs, and only then enable `--model eb`.
- [ ] Open division only: try an LLM feature extractor on PAP + question using `papcast.llm.build_prompt`; keep the deterministic prior as a precision-weighted anchor (`combine_with_prior`). Reproducible division must not call it.
- [ ] Upload the submission and record the exact file hash, time and leaderboard score.
