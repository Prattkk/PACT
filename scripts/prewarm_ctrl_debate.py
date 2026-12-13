"""Optional speed-up for the debate-style controlled cells (pre-registration v5).

The adjudicator calls of `ctrl_isolated_debate` / `ctrl_shared_debate` depend only on the revised
views, which are already in the response cache, so they can be issued concurrently instead of
one after another. This script replays the cell offline with a recording client that returns a
neutral placeholder for every adjudicator call not yet cached, then sends the recorded calls
through the normal client (same prompt, model, run tag and token budget) from a thread pool.
Nothing is saved besides the response cache; the cell itself is produced afterwards by the
standard runner (`scripts.run_ablation_matrix`), which then finds every response in the cache.
Any call that is not an adjudicator call must already be cached, so no other call is paid for.

  python -m scripts.prewarm_ctrl_debate --regime frontier_haiku_r2 --protocol ctrl_isolated_debate
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from backtest.engine import BacktestConfig, run_backtest
from coordination.controlled import DEBATE_ADJUDICATOR_PROMPT
from data.universe import TRADEABLE_SYMBOLS
from portfolio.construction import PortfolioConfig
from scripts._common import build_agents, build_llm_client, build_protocol, load_config
from scripts.analyze_decision_flow import window


class Recorder:
    """Serves cached responses; records adjudicator calls that are not cached yet."""

    def __init__(self, offline_client):
        self.off, self.pending, self.other_misses = offline_client, [], 0

    def __getattr__(self, name):
        return getattr(self.off, name)

    def complete(self, *, system, user, max_tokens=2048, **kw):
        try:
            return self.off.complete(system=system, user=user, max_tokens=max_tokens, **kw)
        except KeyError:
            if system != DEBATE_ADJUDICATOR_PROMPT:
                self.other_misses += 1
                raise
            self.pending.append((system, user, max_tokens))
            r = type("Placeholder", (), {})()
            r.text = '{"direction": 0, "conviction": 0.0, "rationale": "placeholder"}'
            return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--protocol", required=True, choices=("ctrl_isolated_debate", "ctrl_shared_debate", "debate"))   # the frozen debate cell sends the same adjudicator calls
    ap.add_argument("--window", default="b")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config("ablation_matrix.yaml")
    start, end = window(cfg, a.window)
    rec = Recorder(build_llm_client(a.regime, offline=True))
    proto = build_protocol(a.protocol, build_agents(rec, TRADEABLE_SYMBOLS, cell_window=(start, end),
                                                    enable_altdata=True), rec, TRADEABLE_SYMBOLS)
    run_backtest(proto, TRADEABLE_SYMBOLS, BacktestConfig(
        start=start, end=end, rebalance_freq=cfg["backtest"]["rebalance_freq"], portfolio=PortfolioConfig()))
    if rec.other_misses:
        raise SystemExit(f"{rec.other_misses} non-adjudicator calls are not cached; run the v4 cells first")
    live = build_llm_client(a.regime)
    done = failed = 0
    with ThreadPoolExecutor(a.threads) as pool:
        futs = [pool.submit(live.complete, system=s, user=u, max_tokens=m) for s, u, m in rec.pending]
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as e:      # left uncached; a rerun of this script retries it
                failed += 1
                print("failed:", type(e).__name__, str(e)[:200], flush=True)
            if (done + failed) % 200 == 0:
                print(f"{done + failed}/{len(futs)}", flush=True)
    print(json.dumps({"regime": a.regime, "protocol": a.protocol, "pending": len(rec.pending),
                      "done": done, "failed": failed}))


if __name__ == "__main__":
    main()
