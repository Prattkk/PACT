"""Controlled communication x adjudication 2x2 (pre-registration v3, section 1): contrasts and mechanisms.

Contrasts (Sharpe-ratio differences; one deterministic run per regime, so the bootstrap resamples
21-day circular blocks of days, common to all four cells; sensitivity 5 and 63):
  principal D-B (communication, judge fixed) and B-A (judge vs vote, isolated revision);
  supporting C-A (communication under the vote) and the interaction (D-B)-(C-A).
Mechanisms (offline replay from the response cache, checked against the saved cells): how often
revision changes a specialist's direction in each condition, how often the two conditions'
revised directions differ, and how often final directions differ between cells; plus a check
that A/B and C/D used identical revised views. Writes results/tables/controlled_<regime>.json.

  python -m scripts.analyze_controlled --regime clean
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backtest.engine import BacktestConfig, run_backtest
from data.universe import TRADEABLE_SYMBOLS
from evaluation.statistical_tests import _circular_block_indices
from portfolio.construction import PortfolioConfig
from scripts._common import RAW_DIR, TABLES_DIR, build_agents, build_llm_client, build_protocol, load_config
from scripts.analyze_decision_flow import window

CELLS = {"A": "ctrl_isolated_vote", "B": "ctrl_isolated_judge", "C": "ctrl_shared_vote", "D": "ctrl_shared_judge"}
CONTRASTS = {"D-B": (("D", 1), ("B", -1)), "B-A": (("B", 1), ("A", -1)), "C-A": (("C", 1), ("A", -1)),
             "interaction": (("D", 1), ("B", -1), ("C", -1), ("A", 1))}
PRINCIPAL = ("D-B", "B-A")
# Pre-registration v4: views-only judge cells (the judge sees exactly the vote's inputs) and
# replicated Claude runs. Contrasts involving B'/D' are added when those cells exist.
EXTRA_CELLS = {"Bv": "ctrl_isolated_judge_views", "Dv": "ctrl_shared_judge_views"}
EXTRA_CONTRASTS = {"Bv-A": (("Bv", 1), ("A", -1)), "B-Bv": (("B", 1), ("Bv", -1)),
                   "Dv-Bv": (("Dv", 1), ("Bv", -1))}
PRINCIPAL_V4 = ("D-B", "B-A", "Bv-A")
# Pre-registration v5: the frozen debate adjudicator on the controlled specialists' revised views
# (E isolated, F communicating), and the frozen debate and ensemble cells of the same runs, so that
# the adjudicator's gain can be compared between the frozen and the controlled pipelines.
V5_CELLS = {"E": "ctrl_isolated_debate", "F": "ctrl_shared_debate",
            "Deb": "debate", "Ens": "independent_ensemble"}
V5_CONTRASTS = {"E-A": (("E", 1), ("A", -1)), "E-B": (("E", 1), ("B", -1)),
                "F-E": (("F", 1), ("E", -1)), "F-C": (("F", 1), ("C", -1)),
                "Deb-Ens": (("Deb", 1), ("Ens", -1)),
                "pipeline": (("Deb", 1), ("Ens", -1), ("E", -1), ("A", 1))}
PRINCIPAL_V5 = ("E-A", "E-B")
GROUPS = {"sonnet": [f"frontier_r{k}" for k in range(2, 7)],
          "haiku": [f"frontier_haiku_r{k}" for k in range(2, 12)]}
MARGIN, ANN = 0.20, np.sqrt(252)
# The GARCH factor that enters judge and adjudicator prompts at full precision depends, in its last
# digits, on the number of OpenBLAS threads as well as on the OpenBLAS kernel. All cells were run
# with one thread except the v5 cells E and F, which were run with two (docs/preregistration_v5.md,
# deviations). An offline replay must use the thread count of the original run to find the responses.
BLAS_THREADS = {"ctrl_isolated_debate": 2, "ctrl_shared_debate": 2}     # window b only; later windows use one thread


def _sr(x: np.ndarray) -> np.ndarray:
    return x.mean(-1) / x.std(-1, ddof=1) * ANN


def _cls(lo95, hi95, lo90, hi90):
    if lo95 > 0:
        return "I"
    if lo90 > -MARGIN and hi90 < MARGIN:
        return "E"
    if hi95 < MARGIN:
        return "X"
    return "?"


def contrasts(regime: str, w: str, n_boot: int = 2000) -> dict:
    ret = {k: pd.read_parquet(RAW_DIR / f"{w}__{regime}__{c}" / "excess_returns.parquet").iloc[:, 0]
           for k, c in CELLS.items()}
    df = pd.DataFrame(ret).dropna()
    X = df[list(CELLS)].to_numpy().T            # (4, T)
    n = X.shape[1]
    sr = dict(zip(CELLS, _sr(X)))
    out = {"sharpe": {k: float(v) for k, v in sr.items()}, "T": n, "n_boot": n_boot}
    for block in (5, 21, 63):
        rng = np.random.default_rng(20261105)
        draws = np.array([_sr(X[:, _circular_block_indices(n, block, rng)]) for _ in range(n_boot)])  # (K, 4)
        res = {}
        for name, terms in CONTRASTS.items():
            obs = sum(s * sr[c] for c, s in terms)
            d = sum(s * draws[:, list(CELLS).index(c)] for c, s in terms)
            lo95, hi95, lo90, hi90, lo975, hi975 = np.quantile(d, [0.025, 0.975, 0.05, 0.95, 0.0125, 0.9875])
            p = float(np.mean(np.abs(d - d.mean()) >= abs(obs)))
            res[name] = {"diff": float(obs), "lo": float(lo95), "hi": float(hi95), "lo90": float(lo90),
                         "hi90": float(hi90), "p": p, "cls": _cls(lo95, hi95, lo90, hi90)}
            if name in PRINCIPAL:
                res[name].update({"simlo": float(lo975), "simhi": float(hi975)})
        out[f"block{block}"] = res
    return out


def contrasts_multirun(regimes: list[str], w: str, n_boot: int = 2000) -> dict:
    """Replicated runs (pre-registration v4): each draw resamples runs with replacement and applies
    one common circular day-block resample to every run and cell, as in
    evaluation.statistical_tests.multirun_sharpe_diff; a contrast is the mean over drawn runs."""
    cells = dict(CELLS)
    cells.update({k: c for k, c in {**EXTRA_CELLS, **V5_CELLS}.items()
                  if all((RAW_DIR / f"{w}__{r}__{c}" / "excess_returns.parquet").exists() for r in regimes)})
    names = list(cells)
    frames = [pd.DataFrame({k: pd.read_parquet(RAW_DIR / f"{w}__{r}__{c}" / "excess_returns.parquet").iloc[:, 0]
                            for k, c in cells.items()}).dropna() for r in regimes]
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.intersection(f.index)
    X = np.stack([f.loc[idx, names].to_numpy().T for f in frames])      # (R, C, T)
    R, _, n = X.shape
    sr = _sr(X)                                                          # (R, C)
    cons = dict(CONTRASTS)
    cons.update({k: v for k, v in {**EXTRA_CONTRASTS, **V5_CONTRASTS}.items() if all(c in cells for c, _ in v)})
    principal = [c for c in PRINCIPAL_V4 if c in cons]
    principal_v5 = [c for c in PRINCIPAL_V5 if c in cons]
    # Bonferroni within each pre-registered family of principal contrasts (v4: three, v5: two)
    a_fam = {c: 0.05 / len(principal) for c in principal}
    a_fam.update({c: 0.05 / len(principal_v5) for c in principal_v5})
    a_sim = 0.05 / len(principal)
    out = {"runs": regimes, "cells": cells, "T": n, "n_boot": n_boot, "principal": principal,
           "principal_v5": principal_v5, "simultaneous_level_v5": (1 - 0.05 / len(principal_v5)) if principal_v5 else None,
           "simultaneous_level": 1 - a_sim,
           "sharpe": {k: float(sr[:, j].mean()) for j, k in enumerate(names)},
           "sharpe_per_run": {k: [float(x) for x in sr[:, j]] for j, k in enumerate(names)}}
    for block in (5, 21, 63):
        rng = np.random.default_rng(20261206)
        draws = np.empty((n_boot, len(names)))
        for k in range(n_boot):
            runs = rng.integers(0, R, R)
            bi = _circular_block_indices(n, block, rng)
            draws[k] = _sr(X[:, :, bi])[runs].mean(0)
        res = {}
        for name, terms in cons.items():
            per_run = sum(s * sr[:, names.index(c)] for c, s in terms)
            obs = float(per_run.mean())
            d = sum(s * draws[:, names.index(c)] for c, s in terms)
            a_c = a_fam.get(name, a_sim)
            lo95, hi95, lo90, hi90, slo, shi = np.quantile(d, [0.025, 0.975, 0.05, 0.95, a_c / 2, 1 - a_c / 2])
            res[name] = {"diff": obs, "lo": float(lo95), "hi": float(hi95), "lo90": float(lo90), "hi90": float(hi90),
                         "p": float(np.mean(np.abs(d - d.mean()) >= abs(obs))), "cls": _cls(lo95, hi95, lo90, hi90),
                         "npos": int((per_run > 0).sum()), "nruns": R, "per_run": [float(x) for x in per_run]}
            if name in a_fam:
                res[name].update({"simlo": float(slo), "simhi": float(shi)})
        out[f"block{block}"] = res
    return out


def replay(regime: str, key: str, w: str) -> dict:
    cfg = load_config("ablation_matrix.yaml")
    start, end = window(cfg, w)
    llm = build_llm_client(regime, offline=True)
    proto = build_protocol(key, build_agents(llm, TRADEABLE_SYMBOLS, cell_window=(start, end), enable_altdata=True),
                           llm, TRADEABLE_SYMBOLS)
    rec = {"first": {}, "revised": {}, "final": {}}
    rev0, run0 = proto._revise, proto.run

    def rev(as_of, first):
        out = rev0(as_of, first)
        rec["first"][as_of] = {n: {v.instrument: v.direction for v in d.views} for n, d in first.items()}
        rec["revised"][as_of] = {n: {v.instrument: (v.direction, round(v.conviction, 6)) for v in d.views}
                                 for n, d in out.items()}
        return out

    def run(as_of):
        r = run0(as_of)
        rec["final"][as_of] = {v.instrument: v.direction for v in r.final_views}
        return r
    proto._revise, proto.run = rev, run
    with threadpool_limits(limits=BLAS_THREADS.get(key, 1) if w == "b" else 1, user_api="blas"):
        res = run_backtest(proto, TRADEABLE_SYMBOLS, BacktestConfig(
            start=start, end=end, rebalance_freq=cfg["backtest"]["rebalance_freq"], portfolio=PortfolioConfig()))
    fails = sum(v for k, v in res.metadata.get("llm_stats", {}).items() if k.endswith(":call_failed"))
    if fails:
        raise RuntimeError(f"{key}: {fails} calls missing from the cache")
    saved = pd.read_parquet(RAW_DIR / f"{w}__{regime}__{key}" / "excess_returns.parquet").iloc[:, 0]
    r = res.excess_returns.iloc[:, 0] if isinstance(res.excess_returns, pd.DataFrame) else res.excess_returns
    rec["replay_max_abs_diff"] = float((r.reindex(saved.index) - saved).abs().max())
    rec["llm_stats"] = res.metadata.get("llm_stats", {})
    return rec


def _unanimous(revised: dict, sym: str):
    """Common direction when at least two specialists hold a non-neutral revised view on `sym`
    and all of them agree; otherwise None."""
    dirs = [v[sym][0] for v in revised.values() if sym in v and v[sym][0] != 0]
    return dirs[0] if len(dirs) >= 2 and len(set(dirs)) == 1 else None


def mechanisms(regime: str, w: str, extra: bool = False) -> dict:
    R = {k: replay(regime, c, w) for k, c in {**CELLS, **(EXTRA_CELLS if extra else {})}.items()}
    dates = sorted(R["A"]["final"])
    revised_specs = ("macro_regime", "narrative_event", "fundamentals_carry", "cross_asset_transmission")

    def share(f):
        vals = [f(d, s) for d in dates for s in TRADEABLE_SYMBOLS]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def rev_changed(cell):
        return share(lambda d, s: np.mean([R[cell]["revised"][d][n][s][0] != R[cell]["first"][d][n][s]
                                           for n in revised_specs]))
    out = {
        "identical_revisions_A_B": all(R["A"]["revised"][d] == R["B"]["revised"][d] for d in dates),
        "identical_revisions_C_D": all(R["C"]["revised"][d] == R["D"]["revised"][d] for d in dates),
        "identical_first_pass": all(R["A"]["first"][d] == R[k]["first"][d] for d in dates for k in "BCD"),
        "revision_changes_direction_isolated": rev_changed("A"),
        "revision_changes_direction_shared": rev_changed("C"),
        "revised_direction_differs_shared_vs_isolated": share(
            lambda d, s: np.mean([R["C"]["revised"][d][n][s][0] != R["A"]["revised"][d][n][s][0] for n in revised_specs])),
        "final_direction_differs": {f"{x}-{y}": share(lambda d, s, x=x, y=y: R[x]["final"][d][s] != R[y]["final"][d][s])
                                    for x, y in (("C", "A"), ("B", "A"), ("D", "B"), ("D", "C"))},
        # judge diagnostics (added after the cells ran; descriptive, not pre-registered): does the
        # aggregator follow the specialists when every non-neutral revised view agrees, and how
        # balanced are its long and short calls across instruments in a week?
        "unanimous_share": share(lambda d, s: _unanimous(R["A"]["revised"][d], s) is not None),
        "follows_unanimous": {k: share(lambda d, s, k=k: None if _unanimous(R[k]["revised"][d], s) is None
                                       else float(R[k]["final"][d][s] == _unanimous(R[k]["revised"][d], s)))
                              for k in R},
        "mean_abs_net_calls": {k: float(np.mean([abs(sum(R[k]["final"][d].values())) for d in dates])) for k in R},
        "replay_max_abs_diff": {k: R[k]["replay_max_abs_diff"] for k in R},
        "unparseable_or_failed": {k: {s: v for s, v in R[k]["llm_stats"].items()
                                      if s.endswith(("unparseable", "call_failed"))} for k in R},
        "n_decisions": len(dates),
    }
    if extra:   # views-only judge: does it reproduce the vote it shares its inputs with?
        out["identical_revisions_B_Bv"] = all(R["B"]["revised"][d] == R["Bv"]["revised"][d] for d in dates)
        out["final_direction_differs"].update({
            f"{x}-{y}": share(lambda d, s, x=x, y=y: R[x]["final"][d][s] != R[y]["final"][d][s])
            for x, y in (("Bv", "A"), ("B", "Bv"), ("Dv", "C"))})
    return out


def mechanisms_v5(regime: str, w: str) -> dict:
    """Pre-registration v5, descriptive: what the frozen debate adjudicator does with the controlled
    specialists' revised views, against the vote (A, C) and the list judge (B) on the same views."""
    cells = {**{k: CELLS[k] for k in "ABC"}, "E": V5_CELLS["E"], "F": V5_CELLS["F"]}
    R = {k: replay(regime, c, w) for k, c in cells.items()}
    dates = sorted(R["A"]["final"])

    def share(f):
        vals = [f(d, s) for d in dates for s in TRADEABLE_SYMBOLS]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def split(d, s):        # True when the isolated revised views on (d, s) hold both a long and a short
        dirs = {v[s][0] for v in R["A"]["revised"][d].values() if s in v}
        return 1 in dirs and -1 in dirs
    return {
        "identical_revisions_A_E": all(R["A"]["revised"][d] == R["E"]["revised"][d] for d in dates),
        "identical_revisions_C_F": all(R["C"]["revised"][d] == R["F"]["revised"][d] for d in dates),
        "final_direction_differs": {f"{x}-{y}": share(lambda d, s, x=x, y=y: R[x]["final"][d][s] != R[y]["final"][d][s])
                                    for x, y in (("E", "A"), ("E", "B"), ("B", "A"), ("F", "E"), ("F", "C"))},
        "follows_unanimous": {k: share(lambda d, s, k=k: None if _unanimous(R[k]["revised"][d], s) is None
                                       else float(R[k]["final"][d][s] == _unanimous(R[k]["revised"][d], s)))
                              for k in R},
        "final_flat_share": {k: share(lambda d, s, k=k: float(R[k]["final"][d][s] == 0)) for k in R},
        "split_share": share(lambda d, s: float(split(d, s))),
        # on instrument-weeks where the specialists are split: does the aggregator side with the vote?
        "differs_from_vote_when_split": {k: share(lambda d, s, k=k: float(R[k]["final"][d][s] != R["A"]["final"][d][s])
                                                  if split(d, s) else None) for k in ("B", "E")},
        "mean_abs_net_calls": {k: float(np.mean([abs(sum(R[k]["final"][d].values())) for d in dates])) for k in R},
        "replay_max_abs_diff": {k: R[k]["replay_max_abs_diff"] for k in R},
        "unparseable_or_failed": {k: {s: v for s, v in R[k]["llm_stats"].items()
                                      if s.endswith(("unparseable", "call_failed"))} for k in R},
        "adjudicator_calls": {k: R[k]["llm_stats"].get("ctrl_debate_adjudicator:calls", 0) for k in ("E", "F")},
        "n_decisions": len(dates),
    }


def _mean_mechanisms(per_run: list[dict]) -> dict:
    """Average numeric mechanism measures over runs; booleans must hold in every run."""
    out = {}
    for k, v in per_run[0].items():
        vals = [m[k] for m in per_run]
        if isinstance(v, bool):
            out[k] = all(vals)
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean(vals))
        elif isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
            out[k] = {kk: float(np.mean([m[k][kk] for m in per_run])) for kk in v}
        else:
            out[k] = vals
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="clean")
    ap.add_argument("--group", choices=sorted(GROUPS), help="replicated Claude runs (pre-registration v4)")
    ap.add_argument("--window", default="b")
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args()
    if a.group:
        regs = [r for r in GROUPS[a.group]
                if (RAW_DIR / f"{a.window}__{r}__{CELLS['D']}" / "excess_returns.parquet").exists()]
        out = {"group": a.group, "window": a.window, "contrasts": contrasts_multirun(regs, a.window)}
        if not a.no_replay:
            extra = "Bv" in out["contrasts"]["cells"]
            per_run = []
            for r in regs:      # one file per run, so an interrupted replay resumes
                f = TABLES_DIR / f"_controlled_mechanisms_{r}.json"
                if not f.exists():
                    f.write_text(json.dumps(mechanisms(r, a.window, extra=extra), indent=1, default=float))
                per_run.append(json.loads(f.read_text()))
            out["mechanisms"] = _mean_mechanisms(per_run)
            out["mechanisms_per_run"] = per_run
            if "E" in out["contrasts"]["cells"]:
                per_run5 = []
                for r in regs:
                    f = TABLES_DIR / f"_controlled_mechanisms_v5_{r}.json"
                    if not f.exists():
                        f.write_text(json.dumps(mechanisms_v5(r, a.window), indent=1, default=float))
                    per_run5.append(json.loads(f.read_text()))
                out["mechanisms_v5"] = _mean_mechanisms(per_run5)
                out["mechanisms_v5_per_run"] = per_run5
        (TABLES_DIR / f"controlled_{a.group}.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out["contrasts"]["block21"], indent=1))
        return
    out = {"regime": a.regime, "window": a.window, "contrasts": contrasts(a.regime, a.window)}
    if not a.no_replay:
        out["mechanisms"] = mechanisms(a.regime, a.window)
    (TABLES_DIR / f"controlled_{a.regime}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out["contrasts"]["block21"].items()}, indent=1))
    if "mechanisms" in out:
        print(json.dumps(out["mechanisms"], indent=1, default=float))


if __name__ == "__main__":
    main()
