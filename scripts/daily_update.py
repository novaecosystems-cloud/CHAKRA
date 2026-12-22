#!/usr/bin/env python3
"""
CHAKRA — Cross-Platform Daily Market Updater & Champion-vs-Challenger Logger.
Used by both GitHub Actions autopilot (.github/workflows/daily_ledger.yml) and local runs.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LEDGER = ROOT / "ledger" / "live_calls.csv"
EXE = ROOT / "target" / "release" / ("test_subject_1.exe" if os.name == "nt" else "test_subject_1")

TICKERS = [
    ("^GSPC", "sp500"),
    ("^NSEI", "nifty50"),
    ("^BSESN", "sensex"),
    ("^VIX", "vix"),
    ("^TNX", "us10y"),
    ("GC=F", "gold"),
    ("DX-Y.NYB", "dxy"),
]


def fetch_series(symbol: str, p1: int, p2: int) -> dict[str, float]:
    enc = urllib.parse.quote(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?period1={p1}&period2={p2}&interval=1d"
    cmd = ["curl.exe" if os.name == "nt" else "curl", "-sL", "--fail", "--retry", "3", "-A", "Mozilla/5.0", url]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"Failed to download {symbol}: {proc.stderr.strip()}")
    obj = json.loads(proc.stdout)
    res = obj["chart"]["result"][0]
    ts = res["timestamp"]
    closes = res["indicators"]["quote"][0]["close"]
    dmap: dict[str, float] = {}
    for t, c in zip(ts, closes):
        if c is not None and c > 0:
            day = dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")
            dmap[day] = float(c)
    return dmap


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = 631152000  # 1990-01-01 UTC
    p2 = int(time.time()) + 86400

    print("[1/3] Fetching latest 1990-present daily bars...")
    raw = {}
    for sym, name in TICKERS:
        raw[name] = fetch_series(sym, p1, p2)
        print(f"  {name:8s}: {len(raw[name]):5d} days (latest {max(raw[name])})")

    print("[2/3] Aligning 26-year leak-free CSV (Sensex spliced onto Nifty 50 pre-2007)...")
    anchor = min(raw["nifty50"].keys())
    scale = raw["nifty50"][anchor] / raw["sensex"][anchor]
    india = dict(raw["nifty50"])
    for d, v in raw["sensex"].items():
        if d < anchor:
            india[d] = v * scale

    series = {
        "sp500": raw["sp500"],
        "nifty50": india,
        "vix": raw["vix"],
        "us10y": raw["us10y"],
        "gold": raw["gold"],
        "dxy": raw["dxy"],
    }
    names = ["sp500", "nifty50", "vix", "us10y", "gold", "dxy"]
    last_seen: dict[str, float | None] = {n: None for n in names}
    out_rows = []
    for d in sorted(raw["sp500"].keys()):
        for n in names:
            if d in series[n]:
                last_seen[n] = series[n][d]
        if all(last_seen[n] is not None for n in names):
            out_rows.append([d] + [f"{last_seen[n]:.4f}" for n in names])

    out_csv = DATA_DIR / "market_2000_2026.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date"] + names)
        w.writerows(out_rows)
    print(f"  Aligned {len(out_rows)} trading days ({out_rows[0][0]} -> {out_rows[-1][0]})")

    if not EXE.exists():
        raise FileNotFoundError(f"Missing compiled Rust binary: {EXE}. Run `cargo build --release` first.")

    print("[3/3] Logging Champion vs Challengers & grading past live calls...")
    portfolios = [
        ("default_us_india", "0.35,0.25,0.20,0.15,0.05"),
        ("nifty50_india", "0,1,0,0,0"),
        ("sp500_us", "1,0,0,0,0"),
    ]
    for label, w_str in portfolios:
        proc = subprocess.run(
            [str(EXE), "--weights", w_str, "--label", label, "--log-live", str(LEDGER)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            if any(k in line for k in ("Next-Session", "[LEDGER]", "[RECORD]")):
                print(line)

    grade = subprocess.run(
        [str(EXE), "--score-ledger", str(LEDGER)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    print("\n" + grade.stdout.strip())


if __name__ == "__main__":
    main()
