# PAPCast — probabilistic forecasts for social-science RCTs, before the results are public

**AI & Social Science Prediction League** (DrivenData × Agency Fund / SSRC / 3ie)
<https://www.drivendata.org/competitions/317/ai-social-science-prediction-league/>

> PAPCast turns a trial's pre-analysis plan (PAP) and its forecasting questions into **seven calibrated quantiles** in the question's own unit. Every number has a paper trail: a scale classifier, an outcome domain, a treatment contrast, a transparent prior, explicit width multipliers, and a local convolved-log-score backtest for every claim.

Architecture and module map: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · Pre-registered plan: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · English submission draft: [`SUBMISSION.md`](SUBMISSION.md) · Design review: [`docs/MUSE_REVIEW.md`](docs/MUSE_REVIEW.md) · Synthetic demo report: [`docs/synthetic_demo_report.json`](docs/synthetic_demo_report.json).

Status: **DRAFT — built 2026-12-30. Not enrolled, no competition data downloaded, nothing submitted.** The competition data is behind a free DrivenData account (see *Run on the real data*).

---

## The competition at a glance

| | |
| --- | --- |
| Host | DrivenData, with the **Agency Fund**, the **Social Science Research Council (SSRC)** and **3ie** (International Initiative for Impact Evaluation) |
| Page | https://www.drivendata.org/competitions/317/ai-social-science-prediction-league/ |
| Prize pool | **$500,000** total |
| Overall prizes (each of 2 divisions) | 1st **$80,000** · 2nd $50,000 · 3rd $40,000 · 4th $30,000 · 5th $20,000 (× 2 divisions = $440,000) |
| Round prizes | Round 1–3 winners: **$10,000 per round per division** (6 × $10,000 = $60,000) |
| Special recognition (no cash) | Best student entry · Best prediction of experimental effects · Best prediction of heterogeneous treatment effects · Most efficient Reproducible entry · Best prediction of reported results |
| Divisions | **Open** — any models/APIs, any external data with rights, unlimited compute; winners publish a methods summary. **Reproducible** — offline, open-licensed pretrained weights, open external data only, ≤ 8 GPUs for 24 h; winners release code, docs and weights under MIT or Apache 2.0 |
| Registration | **Open now** (December 2026) — click **Compete!** on the competition page; registration closes 2027-03-01 23:59 UTC |
| Submissions open | **Late January 2027** (a second batch of trials is added mid-January 2027) |
| First lock date | **2027-03-01 23:59 UTC = 2027-03-02 08:59 KST** (Round 1) |
| Rounds | Round 1 Mar–May 2027 · Round 2 Jun–Aug 2027 · Round 3 Sep–Nov 2027 · Final stretch Dec 2027–Feb 2028 (ends between 2028-01-01 and 2028-03-01; listed final submission 2028-01-01 23:59 UTC) · **winners early 2028** |
| Eligibility | Natural persons **18+** (and age of majority) resident in a "Territory" country — Korea eligible; **OFAC-sanctioned areas and Russia excluded**; legal entities not eligible; **no purchase necessary, no card**; one account per participant; teams allowed |
| Task | Forecast the effects of **300+ forthcoming social-science RCTs** drawn from the AEA RCT Registry: **~53,000 questions** (most are treatment effects, including subgroups, differences of effects and interaction terms), each in the PAP's unit |
| Score | **Convolved log score** (lower is better): 0.5·ln(2π(σ̃²+SE²)) + (θ̂−θ̃)²/(2(σ̃²+SE²)); averaged within trial, then across trials (every scored trial counts equally) |
| Submission | CSV: `question_id, q025, q10, q25, q50, q75, q90, q975` (+ optional `p_abstract`, `p_paper`); every question has a row; seven quantiles **strictly increasing**; each new submission replaces all earlier forecasts |
| Data | `forecaster_questions.csv` (~130 MB) + `supplied_sources.zip` (~170 MB: `registry_fields.csv`, `paps/` PDFs/DOCX/TXT) · optional training corpus: 1,600+ open-access 3ie impact evaluations (Markdown via the 3ie API, `training_corpus_manifest.csv`) |

**Why this one was picked (2026-12-30 10:00 KST scan).** No new eligible high-prize hackathon appeared on the usual sources:

- **Devpost** online+open sorted by prize (34 contests): the top prizes are already in the contest tracker (Open Agentic Web $10,000 — video explanation required, excluded earlier; Twilio $30,000; Cloud9 × JetBrains $25,000; Nebius $50,000) or ineligible (PICO $66,000 — Korea excluded; Zyrelyx $15,000 — students; HackTheFashion $5,000 — students; AWS $40,000 — invite only). The remaining open contests pay ≤ $2,500. **Devpost upcoming** (37): MACHINE AGE $10,000, FrostByte $98,382, HackTitan $10,000 and Neighborhood Hacks: Accessibility Challenge $67,391 are **students only** (the last two checked today); checkpoint 1, Build Beyond and AI for Human Impact were reviewed on 12-28; the rest pay ≤ $4,600 or are student events.
- **DoraHacks** active: Stellar Full Orbit $10,000 (already submitted, ended), VisionPsy $2,750, Bytex $1,500, Solieum $300, plus in-person/regional ones (LNMHacks 9.0 Jaipur, GNSS 4 Africa, AlgoBharat) — nothing new above the bar.
- **Lablab.ai** now redirects to Starfield Labs: the only live event is *Ultimate AI Game Hackathon* (PS5 Pro + GTA VI, non-cash); the rest have ended.
- **ai-pipeline-hub**: HTTP 500. **Korean platforms**: today's 09:00 scan found three new small contests, none a global high-prize hackathon.
- **Kaggle** (via AI Bounty Radar, which audits rules daily): the open high-prize contests are already registered (PetFinder $50,000 → PawPledge) or crowded (Novartis 4,769 teams · Generalist Gaming Agent 3,932 · Name That LLM 12,065 · Santa 2026 8,061 · Squares in Squares 3,759 · Google Quantum AI 5,996 teams, $25/team). NFL Big Data Bowl 2027 ($100,000) closes 2027-01-06 (D-7) with 1,653 teams.
- **Newly surfaced via AI Bounty Radar → DrivenData**: this $500,000 league. Eligible (18+ individuals globally, Korea included, free), online, no video/pitch/interview, registration open now, first lock 2027-03-01, final early 2028. Runner-up candidates considered: Mozilla *Speaking Fast and Slow* ($10,000, 2027-01-19), MYOCARDIA (€25,000, 2027-03-31), Algonauts 2027 (€15,000, 2027-06-20), AI Agents for RAN (€20,000, 2027-02-05), DavosAI Global AI Innovation Challenge ($30,000, 2027-01-10), VIDRAFT Backpropagation-Free ($65,000 across 127 prizes, top $1,000), plus film/game/creative contests and US-only agency challenges. The league dominates on prize, runway, global eligibility and the absence of any face/voice or live-pitch requirement.

---

## What PAPCast does

```
forecaster_questions.csv ──► features.py ──► QuestionFeatures
  unit / outcome / contrast /             scale (9 types) · outcome domain (15)
  population / follow-up / estimand       treatment domain (11) · estimand type (6)
  + registry_fields.csv (sample size)     follow-up months · unspecified count · magnitude hints
  + paps/ (optional text, audit only)                      │
                                                           ▼
training_corpus.csv ──► EmpiricalBayesModel ──►   priors.py ──► Prior(mu, sigma, family)
  (optional; shrinks domain cells                   domain prior × treatment × estimand
   toward the prior, k = 20)                        × subgroup × follow-up × completeness × n
                                                           │
                                                           ▼
                                               model.py ──► Forecast(mu, sigma, family, rationale)
                                                           │
                                                           ▼
                                         quantiles.py ──► 7 quantiles (t / normal / lognormal)
                                                           │
                                                           ▼
                                         submission.py ──► submission CSV + validation
                                                           │
                        evaluate.py ◄── resolved.csv ─────┘   (convolved log score · coverage · bootstrap CI)
```

### 1. Scale classification (`features.py`)

The single most consequential feature is the **unit**, because a forecast in the wrong unit is scored as a large miss. Nine scale types:

| scale | example unit text | prior shape (before domain/treatment multipliers) |
| --- | --- | --- |
| `standardized` | "standard deviation (SD) of the outcome" | domain-specific: mean 0.05–0.12 SD, SD 0.12–0.22 SD |
| `pp` | "percentage points" / "percent" | mean 1.2 × domain factor, SD 3.0 × domain factor |
| `proportion` | "proportion (0-1)" / "share" | mean 0.02, SD 0.05 |
| `currency` | "USD per month", "KES", "$" | mean 0 (sign unknown), SD = max(10, 0.4 × largest amount in the question) |
| `logpoints` | "log points", "% change" | mean 0.02, SD 0.10 |
| `ratio` | "odds ratio", "relative risk" | **log-normal**: log-mean 0.03, log-SD 0.15 → median ≈ 1.03 |
| `count` | "days", "visits", "kg/ha" | mean 0, SD 1 (or span/10 when a range is stated) |
| `index` | "index points (0-100)", "Likert 1–5" | mean 0.04 × span, SD span/8 when a range is stated; else SD 1 |
| `other` | anything unrecognised | mean 0, SD 1 |

### 2. Domains and multipliers

- **Outcome domains (15)**: consumption, income, education, health, mental_health, labor, agriculture, empowerment, finance, political, crime, technology, migration, fertility, other. First keyword match count wins (the `outcome` column first, then the question text).
- **Treatment domains (11)**: cash, credit_savings, in_kind, information, training_education, health, psych_social, policy, community, technology, other.
- **Estimand types (6)**: itt, att, late, subgroup, interaction, other. Interaction / difference-between-effects questions get **mean 0** and 1.4× width.
- **Width adjustments** (all multiplicative, recorded in `Forecast.rationale["factors"]`): unspecified fields ×1.08 each (up to 3); no supporting definitions ×1.03; follow-up > 24 months ×1.15 and mean ×0.90, > 48 months ×1.25 / ×0.85, < 3 months ×0.95 / ×1.05; sample size < 150 ×1.05, < 60 ×1.15, < 30 ×1.30; named subgroup population ×1.15 / mean ×0.85; treatment multipliers (e.g. information ×0.80 width, cash ×1.15 mean).
- **Sigma floors** prevent a point mass: standardized 0.02, pp 0.25, proportion 0.005, currency 0.5, ratio 0.02, index/count 0.1.

The **quantile family** is Student-t (df = 5) for magnitude forecasts — slightly heavier tails than a normal, which is a cheap hedge against a miss; log-normal for ratio units so every quantile stays positive.

### 3. Empirical-Bayes calibration (optional)

`EmpiricalBayesModel` reads a resolved-effect corpus with columns `scale, outcome_domain, effect` (ratio effects on the log scale; the synthetic demo also carries `se`, `n`) and computes per `(scale, outcome_domain)` counts, means and variances. For a new question it blends toward the prior with weight `w = n / (n + k)` (default `k = 20`):

```
mu    = w · mean_cell + (1 − w) · mu_prior
var   = w · var_cell + (1 − w) · var_prior + w(1 − w)(mean_cell − mu_prior)²
sigma = sqrt(var)
```

The real corpus (1,600+ 3ie papers) does not come with a ready-made `effect` column — extracting comparable standardized effects from those papers is a curation task documented in `docs/EXPERIMENTS.md`. The prior-only pipeline is the default until a corpus backtest proves the blend helps.

### 4. Two baselines and the metrics harness

| model | what it knows | purpose |
| --- | --- | --- |
| `baseline-zero` | only the scale (very wide zero-centred: 0.5 SD · 10 pp · 100 USD · 0.5 log ratio) | floor |
| `baseline-global` | one generic prior per scale (no domains/treatment/follow-up) | simple benchmark analogue |
| `papcast-prior` | scale + domain + treatment + estimand + follow-up + completeness + sample size | **main model** (deterministic, offline, Reproducible-eligible) |
| `papcast-eb` | `papcast-prior` + 3ie-corpus empirical Bayes | calibration layer |

`evaluate.py` reproduces the official aggregation: score each resolved question with the convolved log score, average within trial, average across trials. It also reports 50/80/95 % interval coverage, median absolute error of the median, per-scale and per-domain breakdowns, and a **paired trial-level bootstrap** (2,000 resamples) of the score difference against the baseline.

## Synthetic demo — mechanics check only

`python -m papcast demo --out build/demo` generates a synthetic 120-trial / 486-question world (362 resolved), a synthetic 1,500-row corpus and synthetic PAPs, then forecasts, validates and scores every model. The synthetic truth is drawn **around PAPCast's own prior** with a trial-level and question-level variance that add up to the prior variance; this is a plumbing check, **not evidence of real-world skill** (the full report is `docs/synthetic_demo_report.json`).

| model | convolved log score ↓ | 95 % coverage (true effect) | 50 % coverage | Δ vs. zero baseline [95 % CI] |
| --- | ---: | ---: | ---: | --- |
| baseline-zero | 2.0686 | 0.983 | 0.867 | — |
| baseline-global | 1.4895 | 0.903 | 0.442 | **−0.579** [−0.711, −0.447] |
| **papcast-prior** | **1.4252** | 0.967 | 0.459 | **−0.643** [−0.765, −0.520] |
| papcast-eb | 1.4460 | 0.939 | 0.414 | −0.623 [−0.762, −0.478] |

- All four submission files passed `validate` (486 rows, seven strictly increasing quantiles per row).
- `papcast-prior` beats the zero baseline on every scale (e.g. standardized 0.12 vs 0.42; pp 2.79 vs 3.32; currency 3.89 vs 5.53), and edges the domain-blind baseline.
- `papcast-eb` is statistically tied with the prior here (the synthetic corpus was drawn from the same prior, so it only adds sampling noise). With the real 3ie corpus the blend earns its place only if a backtest says so.

## Quick start

Requirements: Python 3.10+, `numpy`, `scipy` (tested on Python 3.12, numpy 2.5, scipy 1.18). No pandas needed.

```bash
cd projects/papcast
pip install -e .            # or just run from the repo root with PYTHONPATH=.
python -m papcast demo --out build/demo
python -m pytest -q         # 129 tests, ~1 s
```

Other commands:

```bash
# 1. synthetic bundle only
python -m papcast synth --out build/synth --trials 120 --corpus 1500

# 2. forecast a real questions file (prior model) with an audit table
python -m papcast forecast \
  --questions data/forecaster_questions.csv \
  --registry  data/supplied_sources/registry_fields.csv \
  --paps      data/supplied_sources/paps \
  --model prior \
  --out build/submission.csv \
  --audit-out build/audit.csv

# 3. same, with the empirical-Bayes corpus once curated
python -m papcast forecast --questions ... --model eb --eb-corpus build/corpus_effects.csv --out build/submission.csv

# 4. validate the upload rules (every question, strictly increasing, finite)
python -m papcast validate --submission build/submission.csv --questions data/forecaster_questions.csv

# 5. score a submission against a resolved ground-truth CSV
python -m papcast evaluate --submission build/submission.csv --resolved build/resolved.csv --questions data/forecaster_questions.csv --out build/report.json
```

`resolved.csv` for local backtests needs four columns: `question_id, study_id, theta_hat, se` (a `true_effect` column is optional and, when present, is used for coverage/MAE instead of `theta_hat`).

## Run on the real data

The competition files are behind a free DrivenData account; **no account was created and no data was downloaded** during this build (account creation is the user's step).

1. Create an individual DrivenData account (18+), open the competition page and press **Compete!** (free, no card). Registration closes 2027-03-01 23:59 UTC.
2. Download `forecaster_questions.csv`, `supplied_sources.zip` and (optionally) `training_corpus_manifest.csv` into `data/`.
3. Unzip `supplied_sources.zip` next to the questions file, so the layout is `data/forecaster_questions.csv` and `data/supplied_sources/{registry_fields.csv,paps/}`.
4. `pip install pypdf` if you want PAP PDF text in the audit table (`pap_chars` column only; the forecast does not read PAP text).
5. Run steps 2–5 above. The pipeline streams the CSV with the standard library, so ~53,000 rows fit easily in memory; forecasting is deterministic per question.
6. Re-run when the second batch of trials is added (mid-January 2027) — every question in the final prediction set must have a row.
7. Upload the validated CSV before the **2027-03-01 23:59 UTC** lock date; keep the exact submission file that produced each leaderboard score. Later rounds only require re-uploading when forecasts change.

What the real run still needs from a human (see `SUBMISSION.md` for the checklist):

- the DrivenData account and **Compete!** enrolment;
- a curated `effect` table from the 3ie corpus for `papcast-eb` (optional; backtest first);
- deciding whether to enter Open, Reproducible or both (Open allows an LLM-assisted feature extractor; Reproducible requires offline-only code and weights).

## Project structure

```
projects/papcast/
├── papcast/
│   ├── schema.py        # columns, Question, Forecast, vocabularies
│   ├── quantiles.py     # 7-quantile generation, distribution fitting, convolved log score
│   ├── features.py      # scale / domain / treatment / estimand / follow-up extraction
│   ├── priors.py        # prior library and multiplicative adjustments
│   ├── model.py         # baselines, PriorForecaster, EmpiricalBayesModel
│   ├── data.py          # CSV streaming, registry, DOCX/PDF PAP text
│   ├── submission.py    # write + validate the submission CSV
│   ├── evaluate.py      # trial-weighted scoring, coverage, bootstrap CIs
│   ├── llm.py           # optional Open-division prompt/parser helpers (never called by default)
│   ├── synth.py         # synthetic bundle generator
│   └── cli.py           # synth | forecast | validate | evaluate | demo
├── tests/test_papcast.py  # 129 tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EXPERIMENTS.md
│   ├── MUSE_REVIEW.md
│   └── synthetic_demo_report.json
├── README.md
├── SUBMISSION.md
├── LICENSE (MIT)
├── pyproject.toml
└── requirements.txt
```

## Limits and honest caveats

- The prior numbers are **literature-informed starting points**, not fitted to this competition's trials. The leaderboard (and a curated 3ie corpus) is where they should be recalibrated.
- Unit detection is keyword-based. A unit the classifier has never seen falls to `other` (SD = 1) or a wrong family; the `--audit-out` table exists to inspect and fix such rows before upload.
- Currency-unit questions have no way to know the dollar scale from the unit alone; the code only uses explicit amounts in the question (`USD 1.50`) and otherwise falls back to a wide SD of 10.
- The convolved log score applies to a full distribution built from the seven quantiles; the organisers' conversion formula is provisional. `fit_quantiles` approximates it by fitting a normal / Student-t / log-normal to the quantiles; once the official scoring code is released, plug it into `evaluate.py`.
- The synthetic demo cannot validate the priors (the world is generated from them). It only proves that the pipeline, validation, scoring, weighting and bootstrap work end-to-end.
- Nothing here was submitted; no account, card, video or external action was involved. All sample names and numbers come from a random generator.
