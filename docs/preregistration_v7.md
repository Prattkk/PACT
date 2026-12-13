# Pre-registration v7: the debate judge with an earlier-cutoff model (Claude Haiku 4.5)

Written and committed, with the analysis script and the input hashes, before any run with this
model. Frozen protocols (`3cf1f67`), the controlled cells of v3-v5, the 0.20 Sharpe margin and
the classification rule are unchanged.

## 1. Why

With Claude Haiku 5.5 the debate judge led the vote in every run on 2022-2024 data and trailed it
in every run on the five months after that model's training cutoff (v6). Five months of one
market path cannot separate contamination from chance. Claude Haiku 4.5 has a training-data
cutoff of July 2025 (Anthropic model documentation, read 13 December 2026), which leaves sixteen
months it cannot have seen. This plan asks, with that model, whether the debate judge's lead
exists inside the training period and whether it persists outside it.

## 2. Design

- **Model:** `claude-haiku-4-5-20251001`, thinking disabled, no effort parameter (the model
  rejects it), no tools; otherwise the client and prompts of the paper. Five runs,
  `haiku45_r2` ... `haiku45_r6`.
- **Windows:** b, 2022-2024 (inside the model's training data; 157 decisions), and **e,
  1 August 2025 to 4 December 2026** (after its cutoff; 71 decisions, about 340 sessions).
  Window e contains window d of v6, so the two post-cutoff tests share five months of market
  path and are not independent.
- **Cells (6 per run and window):** `independent_ensemble`, `debate`, and the controlled cells
  A (`ctrl_isolated_vote`), B (`ctrl_isolated_judge`), B' (`ctrl_isolated_judge_views`) and
  E (`ctrl_isolated_debate`). The matched pipeline, placebo and gate cells and the communicating
  controlled cells are not run (cost); the communication claim is not tested here.
- **Inputs:** window b uses the released 2016-2024 inputs. Window e uses the price snapshot
  frozen on 7 December 2026 and inputs fetched on 13 December 2026 into the separate store of
  v6 (`docs/inputs_window_e.json`). GDELT published no daily file for 14 June to 1 July 2025;
  the pipeline treats those days as missing. They precede window e but lie inside the
  narrative specialist's look-back for its first weeks.
- **Numerical environment:** `OPENBLAS_CORETYPE=SKYLAKEX`, `OPENBLAS_NUM_THREADS=1` for every
  cell.

## 3. Contrasts and inference

Per window: E - A, debate - ensemble, E - B, B - A, B' - A (Sharpe differences, mean over the
five runs). Multi-run bootstrap as in v4 (2,000 draws; each resamples runs and applies one common
circular block resample of days; 21-session blocks, sensitivity 5 and 63; seeds 20261214 for
window b and 20261213 for window e); verdict by the paper's rule.

**Principal contrasts:** E - A and debate - ensemble **in window e**. An improvement counts only
if the Bonferroni interval over the two (97.5%) also excludes zero.

**Across windows:** for each principal contrast, the in-sample estimate minus the post-cutoff
estimate, with a 95% interval from independent bootstrap draws of the two windows (different
days and independently sampled runs).

Interpretation, fixed in advance and applied separately to each principal contrast:

- **(b) The judge pays on unseen data:** the window-e contrast is an improvement (adjusted).
  The Haiku 5.5 reversal of v6 is then attributed to its short window, and the paper reports
  that a debate judge improved on the vote out of sample for this model.
- **(c) No in-sample lead:** the window-b contrast is not positive, or is positive in fewer
  than four of the five runs. This model does not show the lead that Haiku 5.5 and Sonnet 5.5
  showed in 2022-2024, and the test says nothing about contamination.
- **(a) Lead confined to the training period:** there is an in-sample lead (positive, in at
  least four of five runs) and, in window e, the contrast is equivalent or excludes a gain, or
  the in-sample minus post-cutoff interval excludes zero. This is reported as a second model in
  which the judge's lead does not carry over to unseen data.
- **(d) Otherwise inconclusive:** estimates, intervals and run counts are reported and no claim
  is made.

Whatever the outcome the paper states that the two periods differ in market conditions as well
as in whether the model saw them, so (a) is evidence consistent with contamination, not proof
of it, and that this is an older and smaller model than those of the main experiments.

## 4. Execution rules

- A cell with a failed API call or a failed input fetch is invalid and is rerun after the cause
  is fixed; cached calls are reused. Unparseable replies are counted and handled as in the
  paper.
- **Budget.** The authors approved about 130 USD; hard limit 160 USD. When run `haiku45_r2` of
  window e is complete, the cost per decision is computed from recorded token usage, before any
  return is examined, and projected to the full design. If the projection exceeds 160 USD, cell
  B is dropped; if it still does, the number of runs is reduced to four, then three. The paper
  reports what was not run.
- If the model is withdrawn before the runs finish, the completed runs are reported as they
  are, with their number.
- Windows are not changed after the runs, and results are reported whatever their direction.

---

## Execution record (in progress, 13 December 2026; the plan above is unchanged)

1. **Concurrent calls.** After a first sequential launch proved slow (about 6.5 s per call), the
   calls of each cell were issued concurrently, layer by layer, with `scripts/prewarm_layers.py`
   (same prompts, client, run tags and token budget); each cell was then built by the standard
   runner from the response cache with `--offline-llm`, which records any missing response.
   No built cell has a missing response.
2. **Cost check.** Run `haiku45_r2` of window e cost about 7.6 USD (0.107 USD per decision),
   projecting to about 122 USD for the full design, below the 160 USD limit. No cell or run was
   dropped.
3. **Runs paused.** After 22,282 calls (about 81 USD) the API account ran out of credit. At
   that point window e was complete for all five runs (30 cells) and window b was complete for
   run `r2` (6 cells) and had only the ensemble cell for runs `r3` to `r6`. All jobs were
   stopped before any cell could be built with missing responses. The remaining 20 window-b
   cells will be run when credit is restored; responses already received are reused.
4. **Seen so far.** Because window e was complete, its contrasts were computed while the
   window-b runs were pending. The design, cells, windows and analysis were fixed before any
   run and are not changed.
