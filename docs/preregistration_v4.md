# Pre-registration v4: Claude execution of the controlled experiment, views-only judge, cost and universe sensitivities

Written and committed before any run or analysis below. It responds to three workshop reviews
(December 2026) that asked (i) why the controlled 2x2 was not run with a capable model, (ii)
whether the judge's gain comes from the aggregation rule or from the factor values only the
judge sees, (iii) whether cost assumptions (uniform cost, no borrow fee), bitcoin's later close
and the choice of ten instruments affect the conclusions. Frozen protocols (`3cf1f67`), the v3
design, the 0.20 Sharpe margin and the classification rule are unchanged.

## 1. Controlled 2x2 with Claude (design of v3, unchanged)

Cells A-D exactly as in pre-registration v3, section 1, executed over 2022-2024 with

- **Claude Haiku 5.5, ten runs** (`frontier_haiku_r2` ... `r11`), and
- **Claude Sonnet 5.5, five runs** (`frontier_r2` ... `r6`) only if the authors approve its
  cost before it starts; if not approved it is reported as not run.

Each run reuses that run's cached first-pass specialist responses (the same ones the frozen
ensemble of that run votes on), so within a run the first pass is identical in all cells and
identical to the frozen cells. New calls per run: the cross-asset first pass, isolated and
communicating revisions, and the judges.

## 2. Views-only judge (new cells)

| Cell | Revision | Aggregation |
|---|---|---|
| B' `ctrl_isolated_judge_views` | isolated (identical outputs to A and B) | LLM judge that receives only each specialist's revised direction and conviction |
| D' `ctrl_shared_judge_views` | communicating (identical outputs to C and D) | the same views-only judge |

The views-only judge receives exactly the inputs of the deterministic vote (no factor
evidence); its prompt is the judge prompt with the words referring to evidence removed.
B' vs A therefore changes only the aggregation rule under identical information, and B vs B'
changes only whether the judge also sees the factor values.

## 3. Contrasts and inference

Sharpe-ratio differences, mean over runs. Principal (per model): **D - B** (communication with
the judge fixed), **B - A** (judge with evidence vs vote), **B' - A** (judge vs vote, identical
information). Supporting: C - A, the interaction (D - B) - (C - A), **B - B'** (value of
evidence to the judge), D' - B'.

Inference as in the confirmatory analysis: each bootstrap draw resamples runs with replacement
and applies one common 21-session circular block resample of days to every run and cell (2,000
draws; sensitivity 5 and 63 sessions); percentile intervals. Classification in order: I (95%
lower bound > 0), E (90% interval inside +/-0.20), X (95% upper bound < 0.20), otherwise ?.
An I is reported as unadjusted unless the Bonferroni interval over the three principal
contrasts (98.33%) also excludes zero. The known over-coverage of this interval
(`docs/bootstrap_inference.md`) applies.

Interpretation fixed in advance:

- If B' - A is E or X: with identical information, an LLM judge does not improve on the vote in
  this setting; any gain of B over A is attributable to the evidence the judge reads.
- If B' - A is I (adjusted): the aggregation rule itself matters.
- If D - B and C - A are both E or X: communication does not help under either aggregator.
- Anything else is reported as inconclusive; no post hoc contrast is promoted.

## 4. Mechanism measures (descriptive)

From an offline replay of every cell: share of specialist-instrument-weeks in which revision
changes the first direction (isolated, communicating); share in which the communicating and
isolated revised directions differ (how much specialists use peers' views); share of
instrument-weeks in which the final direction differs between cells (C vs A, B vs A, B' vs A,
B vs B', D vs B); how often each aggregator follows the specialists when at least two hold a
non-neutral view and all agree. These separate "communication is not used" (revisions do not
change) from "used but absorbed by the vote" (revisions change, the vote does not).

## 5. Cost-assumption sensitivity (no model calls)

Computed post hoc from the saved daily weights and returns of the confirmatory cells:

- **Short borrow fee**: 0.50% and 1.00% a year on short notional, accrued daily.
- **Asset-specific costs**: one-way cost doubled (30 bp) for bitcoin and oil (USO), others 15 bp.

Reported: every primary matched difference under each assumption, and whether any
classification changes (point estimate and the same bootstrap).

## 6. Universe sensitivity (no model calls)

For Sonnet run 2 and Haiku run 2 (the runs used for all existing single-run sensitivities),
each of the ten instruments in turn is held at zero weight from the cached responses and the
four primary matched differences and debate vs ensemble are recomputed. Reported: the range of
each difference over the ten exclusions and the number of sign changes. Single runs, so no
classification is attached.

## 7. Bitcoin timing (analysis of the engine, no run)

Before the ETF splice, bitcoin's daily close (00:00 UTC) is 3-4 hours after the ETF close of
the same date. Every decision uses closes dated up to the decision date and is executed at the
close of the next session (`execution_lag_days >= 1` is enforced by the engine). The latest
price that can enter any instrument's signal therefore precedes execution by about 20 hours,
so the offset cannot give any instrument's signal information from after its execution price.
It does mean that pre-splice signals use bitcoin information up to four hours later than the
ETF close they are dated with; section 6 (bitcoin exclusion) bounds its effect on results.

## 8. Not covered

Contamination of Claude by the 2022-2024 window is not resolved by anything above: the
controlled experiment compares protocols under the same contaminated model. The
capable-checkpoint test of v3 (section 2) remains specified and not run.
