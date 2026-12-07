"""Pre-registration v6: the comparisons of the paper on data after the model's training cutoff.

Window d (2026-07-01 .. 2026-12-04) lies after the training-data cutoff of Claude Haiku 5.5
(June 2026). For every contrast this script reports the mean Sharpe difference over the runs,
the multi-run block-bootstrap interval of pre-registration v4 (seed 20261207; 21-session blocks,
sensitivity 5 and 42), the verdict of the paper's rule, the number of runs with a positive
difference, the 2022-2024 estimate for the same runs and cells, and whether that estimate lies
inside the window-d 95% interval ("consistent"). Writes results/tables/postcutoff_haiku.json.

  PACT_PX_DIR=<2026 snapshot> PACT_DATA_CACHE_DIR=data/cache/store_d python -m scripts.analyze_postcutoff
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts._common import TABLES_DIR
from scripts.analyze_controlled import RAW_DIR, _circular_block_indices, _cls, _sr, mechanisms_v5

RUNS = [f"frontier_haiku_r{k}" for k in range(2, 12)]
CELLS = {"Ens": "independent_ensemble", "Pip": "sequential_pipeline", "Pla": "pipeline_placebo",
         "Gate": "hierarchical", "Deb": "debate",
         "A": "ctrl_isolated_vote", "B": "ctrl_isolated_judge", "Bv": "ctrl_isolated_judge_views",
         "C": "ctrl_shared_vote", "D": "ctrl_shared_judge", "Dv": "ctrl_shared_judge_views",
         "E": "ctrl_isolated_debate", "F": "ctrl_shared_debate"}
COMMUNICATION = {"Pip-Ens": (("Pip", 1), ("Ens", -1)), "Pla-Ens": (("Pla", 1), ("Ens", -1)),
                 "Pip-Pla": (("Pip", 1), ("Pla", -1)), "Gate-Ens": (("Gate", 1), ("Ens", -1)),
                 "C-A": (("C", 1), ("A", -1)), "D-B": (("D", 1), ("B", -1)),
                 "Dv-Bv": (("Dv", 1), ("Bv", -1)), "F-E": (("F", 1), ("E", -1))}
ADJUDICATION = {"E-B": (("E", 1), ("B", -1)), "E-A": (("E", 1), ("A", -1)), "Deb-Ens": (("Deb", 1), ("Ens", -1)),
                "B-A": (("B", 1), ("A", -1)), "Bv-A": (("Bv", 1), ("A", -1)), "F-C": (("F", 1), ("C", -1))}
PRINCIPAL = "E-B"      # the one confirmatory contrast of the format hypothesis
SEED, BLOCKS, N_BOOT = 20261207, (21, 5, 42), 2000


def load(w: str) -> np.ndarray:
    frames = [pd.DataFrame({k: pd.read_parquet(RAW_DIR / f"{w}__{r}__{c}" / "excess_returns.parquet").iloc[:, 0]
                            for k, c in CELLS.items()}).dropna() for r in RUNS]
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.intersection(f.index)
    return np.stack([f.loc[idx, list(CELLS)].to_numpy().T for f in frames])      # (R, C, T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args()
    names = list(CELLS)
    X, Xb = load("d"), load("b")
    R, _, n = X.shape
    sr, srb = _sr(X), _sr(Xb)
    cons = {**COMMUNICATION, **ADJUDICATION}
    out = {"window": "d", "runs": RUNS, "cells": CELLS, "T": n, "n_boot": N_BOOT, "seed": SEED, "principal": PRINCIPAL,
           "sharpe": {k: float(sr[:, j].mean()) for j, k in enumerate(names)},
           "sharpe_per_run": {k: [float(x) for x in sr[:, j]] for j, k in enumerate(names)},
           "sharpe_2022_2024": {k: float(srb[:, j].mean()) for j, k in enumerate(names)}}
    for block in BLOCKS:
        rng = np.random.default_rng(SEED)
        draws = np.empty((N_BOOT, len(names)))
        for k in range(N_BOOT):
            runs = rng.integers(0, R, R)
            draws[k] = _sr(X[:, :, _circular_block_indices(n, block, rng)])[runs].mean(0)
        res = {}
        for name, terms in cons.items():
            per_run = sum(s * sr[:, names.index(c)] for c, s in terms)
            ref = float(sum(s * srb[:, names.index(c)] for c, s in terms).mean())
            d = sum(s * draws[:, names.index(c)] for c, s in terms)
            lo, hi, lo90, hi90 = (float(x) for x in np.quantile(d, [0.025, 0.975, 0.05, 0.95]))
            obs = float(per_run.mean())
            res[name] = {"family": "communication" if name in COMMUNICATION else "adjudication",
                         "diff": obs, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "cls": _cls(lo, hi, lo90, hi90),
                         "npos": int((per_run > 0).sum()), "nruns": R, "per_run": [float(x) for x in per_run],
                         "ref_2022_2024": ref, "same_sign": bool(np.sign(obs) == np.sign(ref)),
                         "consistent": bool(lo <= ref <= hi)}
        out[f"block{block}"] = res
    b = out["block21"]
    out["summary"] = {
        "communication_improvements": [k for k in COMMUNICATION if b[k]["cls"] == "I"],
        "same_sign": {fam: f"{sum(b[k]['same_sign'] for k in grp)}/{len(grp)}"
                      for fam, grp in (("communication", COMMUNICATION), ("adjudication", ADJUDICATION))},
        "inconsistent_with_2022_2024": [k for k in cons if not b[k]["consistent"]],
        "format_hypothesis_confirmed": b[PRINCIPAL]["cls"] == "I",
        "format_signs_as_predicted": bool(b["E-A"]["diff"] > 0 and b["Bv-A"]["diff"] < 0 and b["E-B"]["diff"] > 0),
    }
    if not a.no_replay:
        per_run = []
        for r in RUNS:
            f = TABLES_DIR / f"_postcutoff_mechanisms_{r}.json"
            if not f.exists():
                f.write_text(json.dumps(mechanisms_v5(r, "d"), indent=1, default=float))
            per_run.append(json.loads(f.read_text()))
        out["mechanisms_per_run"] = per_run
    (TABLES_DIR / "postcutoff_haiku.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"T": n, "summary": out["summary"],
                      "block21": {k: {x: v[x] for x in ("diff", "lo", "hi", "cls", "npos", "ref_2022_2024", "consistent")}
                                  for k, v in b.items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
