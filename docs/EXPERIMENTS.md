# PAPCast — pre-registered experiment plan (real data)

Written before downloading any competition data (2026-12-30). The point is to
avoid tuning on the noise of a single leaderboard round and to keep every
change tied to a paired backtest.

## 0. Timeline (UTC)

| milestone | date (UTC) | KST |
| --- | --- | --- |
| Registration open | December 2026 | now |
| Second batch of trials added | mid-January 2027 | — |
| Submissions open | late January 2027 | — |
| **Round 1 lock** | **2027-03-01 23:59** | 2027-03-02 08:59 |
| Round 1 scored | Mar–May 2027 | — |
| Round 2 lock / scored | ~late May / Jun–Aug 2027 | — |
| Round 3 lock / scored | ~late Aug / Sep–Nov 2027 | — |
| Final stretch | Dec 2027 – Feb 2028 | — |
| Winners | early 2028 | — |

## 1. Questions we will answer on real data

- **Q1 (unit sanity).** What share of questions fall into each scale type, and how many land in `other`? Target: `other` ≤ 10 %. Every `other` row in the audit table is inspected by hand.
- **Q2 (calibration).** On the worked example and resolved trials, what are the 50 / 80 / 95 % coverages of `papcast-prior` against the true effect? Target: 95 % coverage between 0.93 and 0.97; 50 % between 0.45 and 0.55.
- **Q3 (score vs baselines).** Does `papcast-prior` beat `baseline-global` and `baseline-zero` in trial-weighted convolved log score, with a paired bootstrap 95 % CI excluding 0?
- **Q4 (domain information).** Which outcome domains / scales contribute the most to the gain, and which ones are miscalibrated (mean z-score far from 0, |z| dispersion far from 1)?
- **Q5 (empirical Bayes).** After curating standardized effects from the 3ie corpus, does `papcast-eb` improve the backtest score over `papcast-prior` with a CI excluding 0? If not, keep `papcast-prior` as the submission.

## 2. Planned changes (each gated by a backtest)

| # | hypothesis | change | gate |
| --- | --- | --- | --- |
| H1 | Scale-specific widths are better than one global prior | `papcast-prior` vs `baseline-global` | CI excludes 0 |
| H2 | Domain means/sds matter | per-domain z-score table | at least 3 domains improve vs `other` prior |
| H3 | Follow-up and estimand adjust widths | compare prior with/without those multipliers on a held-out split of resolved trials | CI excludes 0 |
| H4 | 3ie corpus helps via empirical Bayes | `papcast-eb` with k tuned only on the backtest, never on the leaderboard | CI excludes 0 |
| H5 (Open only) | LLM reads the PAP and improves sign/magnitude | precision-weighted blend with `papcast-prior` | backtest CI excludes 0 and no rule violation |

## 3. Curating the 3ie training corpus (Q5 only)

The training corpus is 1,600+ open-access impact evaluations from 3ie's
Development Evidence Portal (Markdown via the 3ie API, licence per paper:
public domain / CC BY). It has papers, not a tidy effect table.

Plan:
1. Download `training_corpus_manifest.csv` and the Markdown papers for listed IDs only (3ie's API may return more papers; those are removed).
2. Extract candidate standardized effects with a transparent parser: abstract/conclusion sentences with "standardized" / "SD" / "effect size" or a numeric coefficient with a standard error; record paper id, outcome domain (same lexicon as `features.py`), scale (`standardized` preferred), `effect` and `se`.
3. Keep only rows where both the effect and its SE parse; store `n` when reported.
4. Convert ratio-type outcomes to log scale before saving (matching `EmpiricalBayesModel`).
5. Save `build/corpus_effects.csv` (`paper_id, outcome_domain, scale, effect, se, n`) — not committed if any licence is unclear; CC BY / public-domain rows only.
6. Fit `EmpiricalBayesModel(k=20)`; compare k ∈ {5, 10, 20, 50} **only on the local backtest**, never on the public leaderboard.

## 4. Scoring protocol (same for every experiment)

- Candidate set: resolved questions with `theta_hat` and `se` (worked example + closed trials as they become public).
- Metric: trial-weighted convolved log score (`evaluate_forecasts`).
- Uncertainty: paired trial-level bootstrap, 2,000 resamples, seed 42.
- Secondary: coverage 50/80/95 %, median absolute error of q50, per-scale and per-domain breakdown.
- Any change that does not move the primary metric with a CI excluding 0 is reverted.

## 5. Round cadence

- At each lock date: re-run `forecast` on the full prediction set (including new trials), validate, upload, record the file hash and the leaderboard score in `SUBMISSION.md`.
- Between rounds: only backtest-gated changes; no last-minute edits without a local validation pass.
- Keep a single working submission file per round under `build/rounds/` (git-ignored).
