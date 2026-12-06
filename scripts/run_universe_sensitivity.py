"""Universe sensitivity (pre-registration v4, section 6); no model calls.

For one run per model (run 2, as for the other single-run sensitivities), each instrument in turn
is held at zero weight (cached responses are unchanged) and the primary matched differences and
debate vs ensemble are recomputed. Writes results/tables/universe_sensitivity_<regime>.json.

  python -m scripts.run_universe_sensitivity --regime frontier_haiku_r2
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from backtest.engine import BacktestConfig, run_backtest
from data.universe import TRADEABLE_SYMBOLS
from evaluation.metrics import sharpe
from portfolio.construction import PortfolioConfig
from scripts._common import TABLES_DIR, build_agents, build_llm_client, build_protocol, load_config
from scripts.analyze_robustness import EXTRA, PRIMARY

PROTOCOLS = ("independent_ensemble", "sequential_pipeline", "pipeline_placebo", "hierarchical", "debate")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    a = ap.parse_args()
    cfg = load_config("ablation_matrix.yaml")
    start = datetime.strptime(cfg["window_b"]["start"], "%Y-%m-%d").date()
    end = datetime.strptime(cfg["window_b"]["end"], "%Y-%m-%d").date()
    path = TABLES_DIR / f"universe_sensitivity_{a.regime}.json"
    out = json.loads(path.read_text()) if path.exists() else {"sharpe": {}}
    for sym in TRADEABLE_SYMBOLS:
        row = out["sharpe"].setdefault(sym, {})
        for p in PROTOCOLS:
            if p in row:
                continue
            llm = build_llm_client(a.regime, offline=True)
            proto = build_protocol(p, build_agents(llm, TRADEABLE_SYMBOLS, cell_window=(start, end),
                                                   enable_altdata=True), llm, TRADEABLE_SYMBOLS)
            r = run_backtest(proto, TRADEABLE_SYMBOLS, BacktestConfig(
                start=start, end=end, rebalance_freq=cfg["backtest"]["rebalance_freq"],
                portfolio=PortfolioConfig(), exclude_symbols=(sym,)))
            fails = sum(v for k, v in r.metadata.get("llm_stats", {}).items() if k.endswith(":call_failed"))
            if fails:
                raise RuntimeError(f"{p} without {sym}: {fails} replies missing from the cache")
            row[p] = sharpe(r.excess_returns)
            path.write_text(json.dumps(out, indent=1))
            print(sym, p, round(row[p], 3), flush=True)
    out["diffs"] = {f"{x}:{y}": {s: out["sharpe"][s][x] - out["sharpe"][s][y] for s in TRADEABLE_SYMBOLS}
                    for x, y in PRIMARY + EXTRA}
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
