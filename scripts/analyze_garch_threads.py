"""How much the GARCH volatility factor depends on the number of OpenBLAS threads.

The factor (`garch_vol_ann_1d`, technical specialist) enters judge and adjudicator prompts at full
precision. This script recomputes it for every decision date and instrument of the 2022-2024
window with one and with two BLAS threads and reports the relative differences. The technical
specialist's direction and conviction do not use this factor. Writes
results/tables/garch_thread_sensitivity.json.

  OPENBLAS_CORETYPE=SKYLAKEX python -m scripts.analyze_garch_threads
"""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from backtest.engine import decision_dates
from data.fetchers.prices import fetch_panel
from data.universe import TRADEABLE_SYMBOLS as U
from scripts._common import TABLES_DIR, build_agents, load_config
from scripts.analyze_decision_flow import window


def main() -> None:
    cfg = load_config("ablation_matrix.yaml")
    start, end = window(cfg, "b")
    px = fetch_panel(list(U), start, end)
    dates = [d.date() if hasattr(d, "date") else d
             for d in decision_dates(px.index, start, end, cfg["backtest"]["rebalance_freq"])]
    out = {}
    for n in (1, 2):
        agent = build_agents(None, U, cell_window=(start, end), enable_altdata=True)["technical_trend"]
        with threadpool_limits(limits=n, user_api="blas"):
            out[n] = {(d, v.instrument): v.factors["garch_vol_ann_1d"] for d in dates for v in agent.run(d).views}
    a = np.array([out[1][k] for k in out[1]])
    b = np.array([out[2][k] for k in out[1]])
    rel = np.abs(a - b) / np.abs(a)
    res = {"instrument_weeks": int(len(a)), "share_differing": float((rel > 0).mean()),
           "max_rel_diff": float(rel.max()),
           "median_rel_diff_when_differing": float(np.median(rel[rel > 0])),
           "p99_rel_diff": float(np.quantile(rel, 0.99)),
           "share_rel_diff_above_1e-6": float((rel > 1e-6).mean()),
           "share_rel_diff_above_1e-4": float((rel > 1e-4).mean())}
    (TABLES_DIR / "garch_thread_sensitivity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
