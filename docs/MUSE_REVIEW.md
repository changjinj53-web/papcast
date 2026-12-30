# PAPCast — design review (self checklist; muse.ai unavailable)

## muse.ai status (2026-12-30 ~10:08–10:12 KST)

`https://muse.ai` opened in the shared browser after a 30 s load. It landed on the
logged-out **"Muse, 나를 위해 일해주는 AI / 로그인 또는 계정 만들기"** page: the
"계정 옵션 읽어들이는 중" spinner never resolved and a "로그인" button was shown (the
saved session used on 12-21/12-23/12-25/12-28 was not present). No message could be
sent; no sign-in was attempted (account creation/sign-in is not part of this task).
Per the brief, the review was replaced by this checklist.

## Why this competition (vs. alternatives in the 2026-12-30 scan)

| option | idea | why not chosen |
| --- | --- | --- |
| **A. AI & Social Science Prediction League ($500,000, DrivenData) — chosen** | forecast 300+ RCTs' effects from PAPs; teams' probabilistic forecasts scored against published results in quarterly rounds | — largest prize, 18+ individuals worldwide (Korea included), free, online, no video/pitch/interview, 14-month runway, registration open now |
| B. Mozilla Speaking Fast and Slow ($10,000, Jan 19 2027) | speech-rate conversion for language learners | good fit for a speech pipeline (cf. LitEcho) but 10× smaller, only 2 weeks left, audio-model compute |
| C. MYOCARDIA — AP-HP cardiac MRI segmentation (€25,000, Mar 31 2027) | segmentation of LGE-MRI | medical imaging compute/data and no prior edge |
| D. AI Agents for RAN (€20,000, Feb 5 2027) | LLM agents for radio-access-network engineering | 1,333 registrations already, telecom domain gap |
| E. Algonauts 2027 (€15,000, Jun 20 2027) | fMRI response prediction | smaller prize, needs CNeuroMod access paperwork |
| F. NFL Big Data Bowl ($100,000, Jan 6 2027) | Kaggle feature design | closes in 7 days with 1,653 teams; no time to build/validate |
| G. Devpost/DoraHacks/Lablab/Korean platforms | usual sources | no new eligible high-prize contest (details in README / mini-app evidence) |

## Checklist against the competition criteria and brief

| criterion | question | PAPCast's answer | verdict |
| --- | --- | --- | --- |
| Eligibility | 18+, global, individual, free, no card | 18+ natural persons resident in a non-sanctioned Territory; Korea eligible; Russia excluded; legal entities not eligible; no purchase necessary | ✅ (confirm on signup) |
| Prize | total ≥ $5,000 or 1st ≥ $2,000 | $500,000 total; $80,000 1st in each of two divisions; $10,000 round prizes | ✅ |
| Online | no travel, no live pitch | asynchronous CSV uploads; no presentation, interview or face/voice recording | ✅ |
| Deadline | not D-3 or less | registration closes 2027-03-01; first lock 2027-03-01 23:59 UTC (D-61 at build time); final early 2028 | ✅ |
| No AI-generated-entry ban | rules allow ML/AI | ML competition; Open division explicitly permits hosted models and APIs; Reproducible offline | ✅ |
| What we build | open-source prototype + tests + README + SUBMISSION + MIT | `projects/papcast/`, 129 tests, README, SUBMISSION.md, docs, MIT | ✅ |
| Reproducible | offline, deterministic, standard library only | numpy + scipy only; no network; seeded; MIT licence | ✅ |
| Unit correctness | forecasts in question's unit | 9-scale classifier + audit table; log-normal for ratios; currency scale hint | ✅ with real-data audit (Q1) |
| Metric fidelity | official convolved log score, trial weighting | matches formula and trial-equal weighting; quantile-to-distribution fit is provisional until official code | ⚠️ re-check when scoring code is released |
| Improvement evidence | beats baselines with CIs | synthetic mechanics check only; real backtest `[TO FILL]` | ⚠️ needs real data |
| Rules compliance | no payment, no multiple accounts, no external data without rights | uses only competition files by default; 3ie corpus optional and open-access | ✅ |
| Constraints respected | no account creation, no final submission, no card, no video | none performed | ✅ |

## Risks and open items

1. **Priors are literature-informed, not fitted.** The first real leaderboard round (Mar–May 2027) is the first true feedback. Keep the pre-registered protocol (`docs/EXPERIMENTS.md`) and change only what beats the baseline with a CI.
2. **Units are free text.** The keyword classifier may misclassify rare units; the `--audit-out` table and the Q1 threshold (`other` ≤ 10 %) gate the first upload.
3. **Currency scale.** Without a baseline amount, USD questions get a wide SD of 10; explicit amounts in the question (`USD 1.50`) scale it. Spot-check 20 currency questions by hand.
4. **Quantile → distribution conversion is provisional.** The organisers said the formula/columns may change when submissions open. Re-run validation and `fit_quantiles` against the finalised spec.
5. **Data access is a user step.** Account creation and **Compete!** enrolment were not done here. Download is ~300 MB; PAP PDFs need `pypdf` for audit text only.
6. **3ie corpus effect extraction is labour.** Without a credible extraction, leave `papcast-eb` off; the prior model stands alone.
7. **Team composition.** The league allows teams; the user is entering solo unless decided otherwise before the lock date.
