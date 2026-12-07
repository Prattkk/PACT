"""Fill the EIA cache entry for an evaluation window from EIA's public history spreadsheet.

The API (`data/fetchers/eia.py`) needs a key. The same weekly series (WCESTUS1, U.S. ending stocks
of crude oil excluding SPR, thousand barrels) is published without a key at
https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls. This script reads that file, checks it
against every cached API response it overlaps (same dates and values required), and writes the
cache entry that `crude_oil_inventory_us(start, end)` will look up for the given window.

  PACT_DATA_CACHE_DIR=data/cache/store_d python -m scripts.fetch_eia_public --window d
"""

from __future__ import annotations

import argparse
import glob
import io
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests

from data.cache import cache
from scripts._common import load_config
from scripts.analyze_decision_flow import window

URL = "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls"
RELEASED_STORE = Path(cache.__file__).parent / "store" / "eia"


def public_series() -> pd.Series:
    r = requests.get(URL, headers={"User-Agent": "PACT-research/0.1 (academic)"}, timeout=120)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="Data 1", skiprows=2)
    df.columns = ["period", "value"]
    df = df.dropna()
    return pd.Series(df["value"].astype(float).values, index=pd.to_datetime(df["period"])).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="d")
    a = ap.parse_args()
    s = public_series()
    checked = 0
    for f in glob.glob(str(RELEASED_STORE / "*.json")):       # equivalence with the API on every cached range
        rows = json.load(open(f))["payload"]["rows"]
        api = pd.Series([r["value"] for r in rows], index=pd.to_datetime([r["period"] for r in rows]))
        pub = s[(s.index >= api.index[0]) & (s.index <= api.index[-1])]
        if not (len(pub) == len(api) and (pub.index == api.index).all() and (pub.values == api.values).all()):
            raise SystemExit(f"public spreadsheet differs from the cached API response {f}")
        checked += len(api)
    start, end = window(load_config("ablation_matrix.yaml"), a.window)
    start = start - timedelta(days=400)                       # as agents/fundamentals_carry.py requests it
    sel = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    rows = [{"period": d.date().isoformat(), "value": float(v)} for d, v in sel.items()]
    params = {"route": "petroleum/stoc/wstk", "series": "WCESTUS1", "frequency": "weekly",
              "start": start.isoformat(), "end": end.isoformat()}
    path = cache.write("eia", params, {"rows": rows, "source": URL})
    print(json.dumps({"api_values_matched": checked, "rows_written": len(rows), "first": rows[0], "last": rows[-1],
                      "cache_file": str(path)}))


if __name__ == "__main__":
    main()
