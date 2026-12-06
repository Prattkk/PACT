"""Cost-assumption sensitivity (pre-registration v4, section 5); no model calls.

Post hoc, from the saved daily weights and returns of the confirmatory cells:
  borrow fee     0.50% and 1.00% a year on short notional, accrued daily on the previous close's
                 short weights;
  asset costs    one-way cost doubled (30 bp instead of 15 bp) for bitcoin and oil (USO): the extra
                 15 bp is charged on each rebalance trade in those two instruments, where a trade is
                 the change from the drifted pre-trade weight to the post-trade weight.
Every primary matched difference and debate vs ensemble is re-estimated with the confirmatory
bootstrap and re-classified. Writes results/tables/cost_assumptions.json.

  python -m scripts.analyze_cost_assumptions
"""

from __future__ import annotations

import json

import pandas as pd

from data.fetchers.prices import fetch_panel
from evaluation.statistical_tests import multirun_sharpe_diff
from scripts._common import RAW_DIR, TABLES_DIR
from scripts.analyze_robustness import EXTRA, PRIMARY, classify

GROUPS = {"sonnet": [f"frontier_r{k}" for k in range(2, 7)],
          "haiku": [f"frontier_haiku_r{k}" for k in range(2, 12)]}
SCENARIOS = {"base": {}, "borrow50": {"borrow": 0.005}, "borrow100": {"borrow": 0.010},
             "btc_uso_double": {"extra_bp": {"BTC": 15.0, "USO": 15.0}}}
_RET: pd.DataFrame | None = None


def _asset_returns(index: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    global _RET
    if _RET is None:
        px = fetch_panel(cols, (index[0] - pd.Timedelta(days=10)).date(), index[-1].date())
        _RET = px.pct_change()
    return _RET.reindex(index)[cols]


def adjusted(regime: str, protocol: str, borrow: float = 0.0, extra_bp: dict | None = None) -> pd.Series | None:
    d = RAW_DIR / f"b__{regime}__{protocol}"
    if not (d / "excess_returns.parquet").exists():
        return None
    stats = json.loads((d / "metadata.json").read_text()).get("llm_stats", {})
    if any(v for k, v in stats.items() if k.endswith(":call_failed")):
        raise RuntimeError(f"{d.name}: responses missing from the cache (see README: OPENBLAS_CORETYPE)")
    ex = pd.read_parquet(d / "excess_returns.parquet").iloc[:, 0]
    w = pd.read_parquet(d / "weights.parquet")
    out = ex.copy()
    if borrow:
        out = out - borrow / 252.0 * (-w.clip(upper=0)).sum(axis=1).shift(1).fillna(0.0)
    if extra_bp:
        total = pd.read_parquet(d / "returns.parquet").iloc[:, 0]
        r = _asset_returns(w.index, list(w.columns)).fillna(0.0)
        pre = w.shift(1).fillna(0.0) * (1.0 + r).div(1.0 + total, axis=0)       # drifted pre-trade weights
        traded = (w - pre).abs()
        rebal = pd.read_parquet(d / "turnover.parquet").iloc[:, 0] > 0
        cost = sum(traded[s] * bp / 1e4 for s, bp in extra_bp.items())
        out = out - cost.where(rebal, 0.0)
    return out


def main() -> None:
    res = {"scenarios": {k: v for k, v in SCENARIOS.items()}, "rows": {}}
    for g, regs in GROUPS.items():
        for a, b in PRIMARY + EXTRA:
            row = {}
            for name, kw in SCENARIOS.items():
                pairs = [(adjusted(r, a, **kw), adjusted(r, b, **kw)) for r in regs]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                if not pairs:
                    continue
                r95 = multirun_sharpe_diff(pairs, block=21, n_boot=2000)
                r90 = multirun_sharpe_diff(pairs, block=21, n_boot=2000, alpha=0.10)
                row[name] = {"diff": r95["diff"], "ci_lo": r95["ci_lo"], "ci_hi": r95["ci_hi"],
                             "class": classify(r95, r90), "n_runs": r95["n_runs"]}
            if row:
                res["rows"][f"{g}:{a}:{b}"] = row
                print(g, a, b, {k: (round(v["diff"], 3), v["class"]) for k, v in row.items()}, flush=True)
    base = {k: v["base"]["class"] for k, v in res["rows"].items()}
    res["classification_changes"] = {k: {s: v[s]["class"] for s in v if v[s]["class"] != base[k]}
                                     for k, v in res["rows"].items()}
    res["n_changes"] = sum(len(v) for v in res["classification_changes"].values())
    res["max_abs_shift"] = max(abs(v[s]["diff"] - v["base"]["diff"]) for v in res["rows"].values() for s in v)
    (TABLES_DIR / "cost_assumptions.json").write_text(json.dumps(res, indent=1, default=float))
    print("classification changes:", res["n_changes"], "max shift:", round(res["max_abs_shift"], 3))


if __name__ == "__main__":
    main()
