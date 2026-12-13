"""Optional speed-up: issue a cell's model calls concurrently, layer by layer.

Within a run, the calls of one decision date never depend on another date, and they fall into
three layers: first-pass specialist calls (inputs are data only), revision calls (inputs include
first-pass replies) and judge or adjudicator calls (inputs include revised or first-pass views).
This script replays the cell offline with a recording client that returns a placeholder for every
uncached call, then sends the recorded calls of the lowest uncached layer through the normal
client (same prompt, model, run tag, token budget) from a thread pool, and repeats until nothing
is uncached. Calls recorded in a pass above the lowest uncached layer rest on placeholders and are
discarded. Nothing is saved besides the response cache; the cell itself is produced afterwards by
the standard runner (`scripts.run_ablation_matrix --offline-llm`), which fails if any response is
missing.

  python -m scripts.prewarm_layers --window e --regime haiku45_r2 --protocol ctrl_isolated_vote
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from backtest.engine import BacktestConfig, run_backtest
from coordination.controlled import (DEBATE_ADJUDICATOR_PROMPT, HORIZON, JUDGE_PROMPT, JUDGE_VIEWS_PROMPT,
                                     REVISION_PROMPT, ROLE)
from data.universe import TRADEABLE_SYMBOLS
from portfolio.construction import PortfolioConfig
from scripts._common import build_agents, build_llm_client, build_protocol, load_config
from scripts.analyze_decision_flow import window


REVISION_PROMPTS = {REVISION_PROMPT.format(role=ROLE[n], h=HORIZON[n]) for n in HORIZON}


def layer(system: str) -> int:
    if system in REVISION_PROMPTS:
        return 2
    if system in (JUDGE_PROMPT, JUDGE_VIEWS_PROMPT, DEBATE_ADJUDICATOR_PROMPT):
        return 3
    return 1


class Recorder:
    """Serves cached responses; records every uncached call and answers it with a placeholder."""

    def __init__(self, offline_client):
        self.off, self.pending = offline_client, {}

    def __getattr__(self, name):
        return getattr(self.off, name)

    def complete(self, *, system, user, max_tokens=2048, **kw):
        try:
            return self.off.complete(system=system, user=user, max_tokens=max_tokens, **kw)
        except KeyError:
            self.pending[(system, user)] = max_tokens
            r = type("Placeholder", (), {})()
            r.text = "placeholder (not a model reply)"
            return r


def record(regime: str, protocol: str, w: str) -> dict:
    cfg = load_config("ablation_matrix.yaml")
    start, end = window(cfg, w)
    rec = Recorder(build_llm_client(regime, offline=True))
    proto = build_protocol(protocol, build_agents(rec, TRADEABLE_SYMBOLS, cell_window=(start, end),
                                                  enable_altdata=True), rec, TRADEABLE_SYMBOLS)
    run_backtest(proto, TRADEABLE_SYMBOLS, BacktestConfig(
        start=start, end=end, rebalance_freq=cfg["backtest"]["rebalance_freq"], portfolio=PortfolioConfig()))
    return rec.pending


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--window", default="b")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    live = build_llm_client(a.regime)
    summary = {"regime": a.regime, "protocol": a.protocol, "window": a.window, "passes": []}
    for _ in range(6):
        pending = record(a.regime, a.protocol, a.window)
        if not pending:
            break
        lowest = min(layer(s) for s, _ in pending)
        batch = [(s, u, m) for (s, u), m in pending.items() if layer(s) == lowest]
        done = failed = 0
        with ThreadPoolExecutor(a.threads) as pool:
            futs = [pool.submit(live.complete, system=s, user=u, max_tokens=m) for s, u, m in batch]
            for f in as_completed(futs):
                try:
                    f.result()
                    done += 1
                except Exception as e:      # left uncached; the next pass retries it
                    failed += 1
                    print("failed:", type(e).__name__, str(e)[:200], flush=True)
        summary["passes"].append({"layer": lowest, "issued": len(batch), "done": done, "failed": failed})
        print(json.dumps(summary["passes"][-1]), flush=True)
    summary["uncached_left"] = len(record(a.regime, a.protocol, a.window)) if summary["passes"] else 0
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
