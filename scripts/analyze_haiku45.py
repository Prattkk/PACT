"""Pre-registration v7: the debate judge with Claude Haiku 4.5, in-sample (2022-2024) and after
its training cutoff (window e, 1 August 2025 .. 4 December 2026).

Per window: mean Sharpe difference over the five runs, multi-run block-bootstrap interval of
pre-registration v4 (2,000 draws; 21-session blocks, sensitivity 5 and 63), verdict of the paper's
rule, runs with a positive difference. Across windows: the in-sample minus post-cutoff difference
of E - A and of debate - ensemble, from independent draws of the two windows.
Writes results/tables/haiku45.json.

  python -m scripts.analyze_haiku45
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts._common import TABLES_DIR
from scripts.analyze_controlled import RAW_DIR, _circular_block_indices, _cls, _sr

RUNS = [f"haiku45_r{k}" for k in range(2, 7)]
CELLS = {"Ens": "independent_ensemble", "Deb": "debate", "A": "ctrl_isolated_vote",
         "B": "ctrl_isolated_judge", "Bv": "ctrl_isolated_judge_views", "E": "ctrl_isolated_debate"}
CONTRASTS = {"E-A": (("E", 1), ("A", -1)), "Deb-Ens": (("Deb", 1), ("Ens", -1)), "E-B": (("E", 1), ("B", -1)),
             "B-A": (("B", 1), ("A", -1)), "Bv-A": (("Bv", 1), ("A", -1))}
PRINCIPAL = ("E-A", "Deb-Ens")          # in window e; Bonferroni over two
SEEDS = {"b": 20261214, "e": 20261213}
BLOCKS, N_BOOT = (21, 5, 63), 2000


def load(w: str, runs=RUNS, cells=CELLS) -> np.ndarray:
    frames = [pd.DataFrame({k: pd.read_parquet(RAW_DIR / f"{w}__{r}__{c}" / "excess_returns.parquet").iloc[:, 0]
                            for k, c in cells.items()}).dropna() for r in runs]
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.intersection(f.index)
    return np.stack([f.loc[idx, list(cells)].to_numpy().T for f in frames])      # (R, C, T)


def window_result(w: str) -> tuple[dict, dict]:
    names = list(CELLS)
    X = load(w)
    R, _, n = X.shape
    sr = _sr(X)
    out = {"T": n, "runs": RUNS, "sharpe": {k: float(sr[:, j].mean()) for j, k in enumerate(names)},
           "sharpe_per_run": {k: [float(x) for x in sr[:, j]] for j, k in enumerate(names)}}
    draws_by_block = {}
    for block in BLOCKS:
        rng = np.random.default_rng(SEEDS[w])
        draws = np.empty((N_BOOT, len(names)))
        for k in range(N_BOOT):
            runs = rng.integers(0, R, R)
            draws[k] = _sr(X[:, :, _circular_block_indices(n, block, rng)])[runs].mean(0)
        res, dd = {}, {}
        for name, terms in CONTRASTS.items():
            per_run = sum(s * sr[:, names.index(c)] for c, s in terms)
            d = sum(s * draws[:, names.index(c)] for c, s in terms)
            dd[name] = d
            a = 0.05 / len(PRINCIPAL)
            lo, hi, lo90, hi90, slo, shi = (float(x) for x in np.quantile(d, [0.025, 0.975, 0.05, 0.95, a / 2, 1 - a / 2]))
            res[name] = {"diff": float(per_run.mean()), "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90,
                         "cls": _cls(lo, hi, lo90, hi90), "npos": int((per_run > 0).sum()), "nruns": R,
                         "per_run": [float(x) for x in per_run]}
            if w == "e" and name in PRINCIPAL:
                res[name].update({"simlo": slo, "simhi": shi})
        out[f"block{block}"] = res
        draws_by_block[block] = dd
    return out, draws_by_block


def reference() -> dict:
    """Claude Haiku 5.5 estimates for the same contrasts (2022-2024 and its own post-cutoff window d)."""
    runs = [f"frontier_haiku_r{k}" for k in range(2, 12)]
    names = list(CELLS)
    ref = {}
    for w in ("b", "d"):
        sr = _sr(load(w, runs))
        ref[w] = {n: float(sum(s * sr[:, names.index(c)] for c, s in t).mean()) for n, t in CONTRASTS.items()}
    return ref


def main() -> None:
    out = {"model": "claude-haiku-4-5-20251001", "cells": CELLS, "principal_window_e": list(PRINCIPAL), "n_boot": N_BOOT}
    draws = {}
    for w in ("b", "e"):
        out[w], draws[w] = window_result(w)
    out["in_sample_minus_post_cutoff"] = {}
    for block in BLOCKS:
        res = {}
        for name in ("E-A", "Deb-Ens"):
            d = draws["b"][block][name] - draws["e"][block][name]          # independent windows and draws
            lo, hi = (float(x) for x in np.quantile(d, [0.025, 0.975]))
            res[name] = {"diff": out["b"][f"block{block}"][name]["diff"] - out["e"][f"block{block}"][name]["diff"],
                         "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
        out["in_sample_minus_post_cutoff"][f"block{block}"] = res
    b, e = out["b"]["block21"], out["e"]["block21"]
    lead_in = {n: bool(b[n]["diff"] > 0 and b[n]["npos"] >= 4) for n in PRINCIPAL}
    conf = {n: bool(e[n]["cls"] == "I" and e[n]["simlo"] > 0) for n in PRINCIPAL}
    gone = {n: bool(e[n]["cls"] in ("E", "X") or out["in_sample_minus_post_cutoff"]["block21"][n]["excludes_zero"]) for n in PRINCIPAL}
    out["summary"] = {"in_sample_lead": lead_in, "post_cutoff_gain_confirmed": conf, "post_cutoff_lead_gone": gone,
                      "outcome": {n: ("b: judge pays on unseen data" if conf[n] else
                                      "c: no in-sample lead" if not lead_in[n] else
                                      "a: lead confined to the training period" if gone[n] else "d: inconclusive")
                                  for n in PRINCIPAL}}
    out["haiku55_reference"] = reference()
    (TABLES_DIR / "haiku45.json").write_text(json.dumps(out, indent=1, default=float))
    show = lambda r: {k: r[k] for k in ("diff", "lo", "hi", "cls", "npos")}
    print(json.dumps({"T": {w: out[w]["T"] for w in "be"}, "summary": out["summary"],
                      "b": {k: show(v) for k, v in b.items()}, "e": {k: show(v) for k, v in e.items()},
                      "in_sample_minus_post_cutoff": out["in_sample_minus_post_cutoff"]["block21"],
                      "haiku55_reference": out["haiku55_reference"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
