# Pre-registration v6: the paper's comparisons after the model's training cutoff

Written and committed, with the analysis script, before any run on the window below. No strategy
has been run on this window. Frozen protocols (`3cf1f67`), the controlled cells of v3-v5, the
0.20 Sharpe margin and the classification rule are unchanged.

## 1. Why

Claude Haiku 5.5 and Claude Sonnet 5.5 were trained on data that include the 2022-2024 window of
every LLM result in the paper. Anthropic's model documentation (read 7 December 2026) gives June
2026 as the training-data cutoff of both models. This plan repeats the paper's comparisons on the
only data after that cutoff.

## 2. Window, model, cells

- **Window d:** 1 July 2026 to 4 December 2026 (`window_d` in `configs/ablation_matrix.yaml`):
  23 weekly decisions and about 109 sessions. The end date is the last complete session before
  this plan was written.
- **Model:** Claude Haiku 5.5, runs `frontier_haiku_r2` ... `r11` (ten runs), settings as in the
  paper. Claude Sonnet 5.5 is not run (cost); the paper will say so.
- **Cells (13 per run):** `independent_ensemble`, `sequential_pipeline`, `pipeline_placebo`,
  `hierarchical`, `debate`, and the eight controlled cells A, B, B', C, D, D', E, F.
- **Inputs,** fetched on 7 December 2026 into a separate store (`PACT_DATA_CACHE_DIR`), so the
  released 2016-2024 inputs are untouched: prices from Yahoo Finance frozen through 4 December
  2026; GDELT daily files; first-release FRED/ALFRED values through the API; NOAA; blockchain.info;
  EIA crude stocks from EIA's public history spreadsheet (`scripts/fetch_eia_public.py`, which
  requires equality with every cached API value: 864 of 864 matched). File hashes go into the
  run manifest before the runs.
- **Numerical environment:** `OPENBLAS_CORETYPE=SKYLAKEX`, `OPENBLAS_NUM_THREADS=1` for every
  cell, including E and F.

## 3. What this window can and cannot show

With 109 sessions, intervals are about 2.6 times wider than in 2022-2024. A difference of 0.2
Sharpe cannot be detected and equivalence within +/-0.20 cannot be established for any contrast.
The test is therefore a **consistency check**, not a second confirmation. It can contradict the
2022-2024 results; it cannot confirm their null findings. The paper will describe it in these
terms whatever the outcome.

## 4. Contrasts and reporting

Sharpe-ratio differences, mean over the ten runs; multi-run bootstrap as in v4 (2,000 draws,
each resampling runs and applying one common circular block resample of days; 21-session blocks,
sensitivity 5 and 42; seed 20261207); verdict by the paper's rule.

**Communication (8):** pipeline - ensemble, placebo - ensemble, pipeline - placebo, conviction
gate - ensemble, C - A, D - B, D' - B', F - E.

**Adjudication (6):** E - B, E - A, debate - ensemble, B - A, B' - A, F - C.

For every contrast the paper reports: the estimate, its 95% interval, the verdict, the number of
runs with a positive difference, the 2022-2024 estimate for the same runs and cells, whether the
two estimates have the same sign, and whether the 2022-2024 estimate lies inside the window-d
95% interval ("consistent") or outside it ("inconsistent").

Stated in advance:

- **Communication.** The paper's claim is contradicted in this window if any of the eight
  communication contrasts is classified as an improvement. Otherwise the claim is reported as
  not contradicted, with the caveat of section 3.
- **Judge format.** One confirmatory contrast: **E - B** (debate judge minus list judge, same
  views, same factor values; +0.28 in 2022-2024). The format hypothesis is confirmed on fresh
  data only if E - B is classified as an improvement. If not, the paper reports whether the three
  predicted signs hold (E - A > 0, B' - A < 0, E - B > 0) and in how many runs, and continues to
  call the format effect a hypothesis.
- **Any "inconsistent" contrast** is reported as such in the main text.
- Agreement of signs across the ten runs describes stability to model sampling; all runs share
  one market path.

Descriptive mechanism measures as in v5 (share of flat positions per aggregator, departures from
the vote, behaviour when specialists disagree), from an offline replay that must reproduce the
saved returns.

## 5. Execution rules

- A cell with a failed API call or a failed input fetch (any "fetch failed" warning in its log)
  is invalid and is rerun after the cause is fixed; cached calls are reused.
- **Budget.** The authors approved about 8 USD. After run `r2` of all cells the cost is computed
  from recorded token usage, before any return is examined. If the projected total exceeds
  12 USD, the controlled cells B', D' and then D, F are dropped, in that order, until it does
  not, and the paper reports which were not run.
- The window is not extended, shortened or shifted after the runs, and results are reported
  whatever their direction.

## 6. Not covered

One model and one five-month period. A model whose cutoff precedes a longer period (for example
Claude Haiku 4.5, cutoff July 2025) would give a stronger test and was not run for cost.

---

## Execution record and deviations (added 12 December 2026, after the runs; the plan above is unchanged)

1. **Inputs.** Prices, GDELT, NOAA, blockchain.info and EIA inputs were fetched on 7 December
   2026 as planned. The FRED/ALFRED first-release series were fetched on 12 December 2026, when
   an API key became available; they include releases published after 4 December, which the
   pipeline uses only from their release date. Hashes of all inputs were committed before the
   runs (`docs/inputs_window_d.json`, commit `0d5cf57`). A dry run without a model confirmed that
   no input fetch failed.
2. **Runs.** All 130 cells (13 per run, ten runs) were run on 12 December 2026 with one
   OpenBLAS thread. No API call failed and no input fetch failed; 25 replies could not be parsed
   (none of them from the debate adjudicator of E and F). Cost from recorded token usage:
   0.47 USD after run `r2` (projection 4.7 USD, below the 12 USD limit, so no cell was
   dropped) and 4.78 USD in total for 10,216 calls.
3. **Interval width.** Section 3 expected intervals about 2.6 times wider than in 2022-2024
   (the square root of the ratio of sample lengths). The observed ratio for the controlled
   contrasts is 2.5 to 5.7.
4. **Outcome by the rules of section 4** (21-session blocks; `results/tables/postcutoff_haiku.json`).
   - Communication: none of the eight contrasts is an improvement, so the claim is not
     contradicted. Conviction gate - ensemble is equivalent (inconclusive with 5-session
     blocks); F - E excludes a gain; the other six are inconclusive.
   - Judge format: E - B = -0.36, 95% interval [-1.45, 1.16], inconclusive. The format
     hypothesis is not confirmed. The predicted signs do not hold: E - A = -0.55 (positive in
     0 of 10 runs), E - B negative (positive in 2 of 10); B' - A = -0.19, as predicted.
     Debate - ensemble = -0.05 (positive in 4 of 10 runs).
   - Consistency: every 2022-2024 estimate lies inside its window-d 95% interval with 21- and
     5-session blocks; with 42-session blocks those of F - E, E - A and F - C do not.
   - Offline replay of A, B, C, E, F in all ten runs: 0 cache misses, saved returns reproduced
     exactly, revised views of E and F identical to those of A and C.
