# Pre-registration v5: the frozen debate adjudicator in the controlled pipeline

Written and committed, together with the cells, tests and analysis code, before any run or
analysis below. Frozen protocols (`3cf1f67`), the designs of v3 and v4, the 0.20 Sharpe margin
and the classification rule are unchanged.

## 1. Question

Two results on LLM adjudication point in opposite directions for Claude Haiku 5.5 over 2022-2024
(ten runs each):

- **Frozen cells.** The debate cell beats the ensemble vote on the same first-pass views in
  every run (+0.28, 95% interval [0.02, 0.57]).
- **Controlled cells (v4).** An LLM judge trails the vote in every run: B - A = -0.15 with factor
  values shown, B' - A = -0.23 with the vote's inputs only.

The two judges differ in two groups of design choices that the existing cells cannot separate:

1. **Adjudicator format.** The frozen debate adjudicator decides one instrument per call, receives
   the specialists split into a bull list and a bear list (direction, conviction, factor values),
   never sees neutral specialists, and is flat when its reply cannot be parsed. The controlled
   judge decides all ten instruments in one call per week, receives every specialist including
   neutral ones as one list per instrument, and falls back to the vote.
2. **Pipeline (the views that are judged).** Frozen: first-pass views, with the frozen cross-asset
   specialist that reads the macro and narrative views. Controlled: views after one revision
   round, with the cross-asset specialist that reasons from its own market evidence.

This experiment holds the pipeline at the controlled one and swaps in the frozen adjudicator.

## 2. New cells

| Cell | Revision | Aggregation |
|---|---|---|
| E `ctrl_isolated_debate` | isolated (identical outputs to A, B, B') | frozen debate adjudicator |
| F `ctrl_shared_debate` | communicating (identical outputs to C, D, D') | the same adjudicator |

The adjudicator is the one of `coordination/debate.py` with one round: the same system prompt,
payload layout (instrument, date, bull list, bear list, each entry with agent, direction,
conviction, factors, in the frozen agent order), 400-token budget, no call when no specialist
holds a non-neutral view (flat), and a flat position when the reply cannot be parsed.
`tests/test_controlled.py` checks that, given the same views, the frozen debate protocol and
the new cells send byte-identical adjudicator calls. The factor values shown are those the list
judge of cell B sees.

Model and window: Claude Haiku 5.5, runs `frontier_haiku_r2` ... `r11`, 2022-2024. Each run
reuses its cached first-pass and revision responses, so the only new calls are the adjudicator's
(at most ten per decision date and cell). Claude Sonnet is not run. Environment as in v4
(`OPENBLAS_CORETYPE=SKYLAKEX`, `PACT_SKIP_RATIONALE=1`).

## 3. Contrasts and inference

Sharpe-ratio differences, mean over the ten runs.

- **Principal:** **E - A** (frozen adjudicator vs vote on the controlled views) and **E - B**
  (frozen adjudicator vs list judge, same views and factor values).
- **Supporting:** F - E (communication with the adjudicator fixed), F - C, and the pipeline
  contrast **(debate - ensemble) - (E - A)**, i.e. the adjudicator's gain over the vote in the
  frozen pipeline minus its gain in the controlled pipeline, using the frozen cells of the same
  ten runs.

Inference exactly as in v4: each of 2,000 bootstrap draws resamples runs with replacement and
applies one common 21-session circular block resample of days to every run and cell (seed
20261206, sensitivity 5 and 63 sessions); percentile intervals. Classification in order:
improvement (95% lower bound > 0), equivalent (90% interval inside +/-0.20), gain excluded (95%
upper bound < 0.20), otherwise inconclusive. An improvement counts only if the Bonferroni
interval over the two principal contrasts (97.5%) also excludes zero. The known over-coverage
of this interval (`docs/bootstrap_inference.md`) applies. The number of runs with a positive
difference is reported as a description of stability to model sampling, not as evidence of
significance, because all runs share one market path.

Interpretation fixed in advance:

- **E - A is an improvement (adjusted):** the frozen adjudicator improves on the vote in the
  controlled pipeline as well; the reversal between the frozen and controlled judges is due to
  the adjudicator format.
- **E - A is equivalent or gain excluded:** the frozen adjudicator's gain does not carry over to
  the controlled pipeline; the reversal is not explained by the adjudicator format, and the
  debate result is specific to the frozen pipeline's views. If in addition the pipeline
  contrast's 95% interval excludes zero, the pipeline dependence is itself established;
  otherwise it is reported as a point estimate only.
- **E - B is an improvement (adjusted) while E - A is not:** the format matters relative to the
  list judge without making adjudication better than voting.
- **Anything else is inconclusive.** Signs over runs are then reported descriptively and no
  post hoc contrast is promoted.

Which element of the format (one instrument per call, the bull/bear split, omission of neutral
views) or of the pipeline (revision round, cross-asset specialist) is responsible is not
separated by this experiment and will be stated as untested.

## 4. Mechanism measures (descriptive)

From an offline replay of A, B, C, E, F per run: check that E and F use the revised views of A
and C; share of instrument-weeks in which the final direction differs (E vs A, E vs B, B vs A,
F vs E, F vs C); how often each aggregator follows the specialists when at least two hold a
non-neutral view and all agree; share of flat final positions per cell; share of
instrument-weeks in which the specialists are split (at least one long and one short) and, on
those, how often B and E depart from the vote; number of adjudicator calls and of unparseable
replies. The replay must reproduce the saved returns.

## 5. Execution rules

- A cell with any failed API call is rerun (cached calls are reused) before analysis.
  Unparseable replies are counted and kept flat, as in the frozen debate protocol.
- **Budget.** The authors approved about 8 USD. After run `r2` of both cells the cost is
  computed from the recorded token usage, before any return is looked at. If the projected
  total for both cells and ten runs exceeds 10 USD, only cell E is run for the ten runs and F
  is reported as not run.
- Results are reported whatever their direction. The paper states this experiment as a
  follow-up specified after the v4 results were known.

## 6. Not covered

Contamination of Claude by the 2022-2024 window, as in v4. One model. The elements of format
and pipeline named in section 3 are not separated.

---

## Execution record and deviations (added 7 December 2026, after the runs; the plan above is unchanged)

1. **Concurrent calls.** The adjudicator calls were issued concurrently by
   `scripts/prewarm_ctrl_debate.py` (same prompts, client, run tags and token budget); each cell
   was then built by the standard runner from the response cache. A first sequential launch of run
   `r2` was stopped after 93 calls; those responses are part of the cache and are used.
2. **Shared prompts in run `r2`.** E and F send the same prompt for an instrument-week when its
   isolated and communicating revised views coincide. In run `r2` both cells' calls were issued at
   the same time, so 124 shared prompts were requested twice; the response written last is the
   one both cells use. From `r3` on, E was completed first and F reused the shared responses.
3. **Thread count of the linear-algebra library.** The v5 runs were launched from an environment
   in which OpenBLAS used two threads; every earlier run used one. The GARCH factor depends on
   the thread count as well as on the OpenBLAS kernel, because its optimiser does not always
   converge to the same point. Over the 1,570 instrument-weeks, the one- and two-thread values
   differ in 74%; the median relative difference where they differ is 1e-8, but it exceeds 1e-6
   in 14% and 1e-4 in 2.0% of instrument-weeks, with a maximum of 21%
   (`scripts/analyze_garch_threads.py`, `results/tables/garch_thread_sensitivity.json`).
   936 of the 1,570 adjudicator prompts in run `r2` of cell E therefore differ from what a
   single-threaded run would send. Section 2's statement that the factor values are those the
   list judge of cell B sees does not hold for this one factor on those instrument-weeks. The
   technical specialist's direction and conviction do not use the factor, and the revised views
   of E and F are identical to those of A and C (checked by replay). The cells were not rerun,
   so the contrast E - B changes this factor's values together with the adjudicator format. The
   reproduction script and the offline replay set two threads for E and F and one thread for
   every other cell (`OPENBLAS_NUM_THREADS`; `BLAS_THREADS` in `scripts/analyze_controlled.py`),
   which reproduces all prompts exactly (checked in a fresh clone with only the released caches).
4. **Cost.** 28,284 API calls, 8.10 USD from recorded token usage. The projection after run `r2`
   was 8.6 USD, below the 10 USD limit, so both cells were run for all ten runs.
5. **Calls.** No call failed. Unparseable adjudicator replies (position flat): four in E (runs
   `r2`, `r7`, `r9`, `r10`), none in F.
