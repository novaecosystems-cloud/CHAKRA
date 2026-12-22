#!/usr/bin/env python3
"""
Test Subject 1 — Bloomberg-Style Risk Terminal Server (Python stdlib + curl.exe)

Endpoints:
  - GET  /api/run?weights=...&fee_bps=...   -> Pure-Rust deterministic risk engine (--json)
  - GET  /api/company?ticker=NVDA           -> Live Yahoo Finance 1Y bars + exact crash risk math + Google News RSS
  - POST /api/explain                       -> Strictly READ-ONLY plain-English explainer (portfolio OR company)
  - GET  /api/status                        -> Server & open-source LLM backend status
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import datetime as dt
import io
import json
import math
import os
import re
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
EXE_PATH = ROOT / "target" / "release" / ("test_subject_1.exe" if os.name == "nt" else "test_subject_1")
PORT = int(os.environ.get("PORT", os.environ.get("TS1_PORT", "8765")))
HOST = os.environ.get("TS1_HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")

CUSTOM_LLM_URL = os.environ.get("TS1_LLM_URL", "").strip()
CUSTOM_LLM_MODEL = os.environ.get("TS1_LLM_MODEL", "").strip()


def curl_get(url: str, timeout: int = 12) -> str:
    """Use Windows/OS native curl (respects system TLS certs cleanly)."""
    cmd = ["curl.exe" if os.name == "nt" else "curl", "-sL", "--max-time", str(timeout), "-A", "Mozilla/5.0", url]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(proc.stderr.strip() or f"Failed to fetch {url}")
    return proc.stdout


def run_rust_engine(weights: str, fee_bps: str) -> dict[str, Any]:
    if not EXE_PATH.exists():
        raise FileNotFoundError(f"Compiled binary missing at {EXE_PATH}. Run `cargo build --release`.")
    proc = subprocess.run(
        [str(EXE_PATH), "--weights", weights, "--fee-bps", fee_bps, "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"engine exited {proc.returncode}")
    return json.loads(proc.stdout)


def compute_company_metrics(symbol: str, meta: dict[str, Any], dates: list[str], closes: list[float], volumes: list[int]) -> dict[str, Any]:
    """100% exact, transparent financial math on real daily closes."""
    n = len(closes)
    if n < 25:
        raise ValueError(f"Not enough price history for {symbol} ({n} days).")

    last = closes[-1]
    prev1 = closes[-2]
    prev1m = closes[max(0, n - 22)]
    prev1y = closes[0]

    d1 = (last / prev1) - 1.0
    m1 = (last / prev1m) - 1.0
    y1 = (last / prev1y) - 1.0

    # Exact daily simple returns
    rets = [(closes[i] / closes[i - 1]) - 1.0 for i in range(1, n)]

    def sample_std(xs: list[float]) -> float:
        k = len(xs)
        if k < 2:
            return 0.0
        mu = sum(xs) / k
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / (k - 1))

    vol20_daily = sample_std(rets[-20:])
    vol1y_daily = sample_std(rets)
    vol20_ann = vol20_daily * math.sqrt(252.0)
    vol1y_ann = vol1y_daily * math.sqrt(252.0)
    vol_ratio = vol20_daily / max(vol1y_daily, 1e-6)

    # Exact 1-year peak-to-trough max drawdown
    peak = closes[0]
    max_dd = 0.0
    for c in closes:
        if c > peak:
            peak = c
        dd = (peak - c) / peak
        if dd > max_dd:
            max_dd = dd

    # 200-day trend check (or full-window average if <200 days)
    sma_win = min(200, n)
    sma200 = sum(closes[-sma_win:]) / sma_win
    trend_up = last >= sma200

    # Exact empirical 10-trading-day (2-week) rolling returns for VaR 95%, VaR 99%, CVaR 99%
    losses_10d = sorted([1.0 - (closes[i] / closes[i - 10]) for i in range(10, n)])
    m = len(losses_10d)
    idx95 = min(m - 1, round((m - 1) * 0.95))
    idx99 = min(m - 1, round((m - 1) * 0.99))
    tail_99 = losses_10d[idx99:]
    var95_10d = max(0.0, losses_10d[idx95])
    var99_10d = max(0.0, losses_10d[idx99])
    cvar99_10d = max(0.0, sum(tail_99) / max(1, len(tail_99)))

    # Clear, honest risk grade
    if vol_ratio >= 1.5 or (not trend_up and vol20_ann >= 0.35):
        risk_status = "HIGH RISK"
    elif vol_ratio >= 1.15 or not trend_up or vol20_ann >= 0.30:
        risk_status = "ELEVATED"
    else:
        risk_status = "CALM"

    # Downsample chart nicely (~120 points max)
    stride = max(1, n // 120)
    chart = [{"d": dates[i], "c": round(closes[i], 2)} for i in range(0, n, stride)]
    if chart[-1]["d"] != dates[-1]:
        chart.append({"d": dates[-1], "c": round(closes[-1], 2)})

    return {
        "symbol": meta.get("symbol", symbol),
        "name": meta.get("longName") or meta.get("shortName") or symbol,
        "exchange": meta.get("exchangeName", ""),
        "currency": meta.get("currency", "USD"),
        "date": dates[-1],
        "price": round(last, 2),
        "d1": d1,
        "m1": m1,
        "y1": y1,
        "high_52w": round(max(closes), 2),
        "low_52w": round(min(closes), 2),
        "volume": volumes[-1] if volumes else 0,
        "sma200": round(sma200, 2),
        "trend": "UP" if trend_up else "DOWN",
        "vol20_ann": vol20_ann,
        "vol1y_ann": vol1y_ann,
        "vol_ratio": vol_ratio,
        "max_dd_1y": max_dd,
        "var95_10d": var95_10d,
        "var99_10d": var99_10d,
        "cvar99_10d": cvar99_10d,
        "risk_status": risk_status,
        "chart": chart,
    }


def fetch_company_news(query: str, limit: int = 5) -> list[dict[str, str]]:
    try:
        q = urllib.parse.quote(f"{query} stock")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        xml_txt = curl_get(url, timeout=8)
        root = ET.fromstring(xml_txt)
        items: list[dict[str, str]] = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title and "META_TITLE_" not in title:
                items.append({"title": title, "link": link, "date": pub[:16]})
            if len(items) >= limit:
                break
        return items
    except Exception:
        return []


def parse_holdings_csv(csv_text: str) -> list[dict[str, Any]]:
    """
    Parses Zerodha Kite `holdings.csv` (Instrument, Qty., LTP / Cur. val)
    OR simple custom CSV (`ticker,value` or `ticker,qty`).
    """
    text = csv_text.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("CSV is empty.")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Missing CSV header row.")

    cols = {c.strip().lower(): c for c in reader.fieldnames if c}
    sym_col = next((cols[k] for k in ("instrument", "symbol", "ticker", "tradingsymbol", "stock") if k in cols), None)
    val_col = next((cols[k] for k in ("cur. val", "cur val", "current value", "value", "amount", "market value") if k in cols), None)
    qty_col = next((cols[k] for k in ("qty.", "qty", "quantity", "shares") if k in cols), None)
    ltp_col = next((cols[k] for k in ("ltp", "price", "close", "avg. cost") if k in cols), None)

    if not sym_col:
        raise ValueError("CSV must include a ticker column (e.g. 'Instrument', 'Symbol', or 'Ticker').")

    def to_num(s: str | None) -> float:
        if not s:
            return 0.0
        cleaned = re.sub(r"[,₹$\s]", "", s.strip())
        try:
            return float(cleaned)
        except ValueError:
            return 0.0

    parsed: list[dict[str, Any]] = []
    for row in reader:
        raw_sym = (row.get(sym_col) or "").strip().upper()
        if not raw_sym:
            continue
        val = to_num(row.get(val_col)) if val_col else 0.0
        qty = to_num(row.get(qty_col)) if qty_col else 0.0
        ltp = to_num(row.get(ltp_col)) if ltp_col else 0.0
        if val <= 0.0 and qty > 0.0 and ltp > 0.0:
            val = qty * ltp
        if val <= 0.0 and qty <= 0.0:
            continue
        parsed.append({"raw_symbol": raw_sym, "value": val, "qty": qty})
    if not parsed:
        raise ValueError("No valid holdings rows found (need positive value or qty).")
    if len(parsed) > 15:
        parsed = sorted(parsed, key=lambda x: x["value"] or x["qty"], reverse=True)[:15]
    return parsed


def fetch_stock_series(raw_sym: str, prefer_india: bool = True) -> dict[str, Any]:
    sym = re.sub(r"[^A-Za-z0-9.\-^=]", "", raw_sym.upper())
    if "." in sym or sym.startswith("^"):
        cands = [sym]
    else:
        cands = [f"{sym}.NS", sym] if prefer_india else [sym, f"{sym}.NS"]
    last_err = "not found"
    for cand in cands:
        try:
            enc = urllib.parse.quote(cand)
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range=1y&interval=1d"
            obj = json.loads(curl_get(url, timeout=10))
            res_list = obj.get("chart", {}).get("result")
            if not res_list:
                continue
            res = res_list[0]
            meta = res.get("meta", {})
            ts = res.get("timestamp") or []
            closes = res.get("indicators", {}).get("quote", [{}])[0].get("close") or []
            dmap: dict[str, float] = {}
            for t, c in zip(ts, closes):
                if c is None or c <= 0:
                    continue
                dmap[dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")] = float(c)
            if len(dmap) >= 30:
                return {
                    "symbol": meta.get("symbol", cand),
                    "name": meta.get("shortName") or meta.get("longName") or cand,
                    "currency": meta.get("currency", "INR"),
                    "series": dmap,
                }
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"{raw_sym}: {last_err}")


def compute_holdings_risk(items: list[dict[str, Any]], fetched: list[dict[str, Any]]) -> dict[str, Any]:
    """100% exact multi-stock portfolio risk, correlation, concentration & crash attribution."""
    # Compute live value (use live last close * qty if value wasn't provided)
    enriched = []
    for item, info in zip(items, fetched):
        dates = sorted(info["series"].keys())
        last_px = info["series"][dates[-1]]
        val = item["value"] if item["value"] > 0 else item["qty"] * last_px
        enriched.append({**info, "value": val, "last_px": last_px})

    total_val = sum(x["value"] for x in enriched)
    if total_val <= 0:
        raise ValueError("Total portfolio value must be > 0.")

    weights = [x["value"] / total_val for x in enriched]
    k = len(enriched)

    # Align on union of all dates with strict causal forward-fill once every stock has started
    all_dates = sorted({d for x in enriched for d in x["series"].keys()})
    last_seen: list[float | None] = [None] * k
    aligned_dates: list[str] = []
    aligned_px: list[list[float]] = []
    for d in all_dates:
        for i in range(k):
            if d in enriched[i]["series"]:
                last_seen[i] = enriched[i]["series"][d]
        if all(p is not None for p in last_seen):
            aligned_dates.append(d)
            aligned_px.append([float(p) for p in last_seen])  # type: ignore[arg-type]

    n = len(aligned_dates)
    if n < 25:
        raise ValueError(f"Only {n} overlapping trading days found across holdings.")

    # Exact daily simple returns per stock + portfolio
    stock_rets: list[list[float]] = [[] for _ in range(k)]
    port_rets: list[float] = []
    eq = [1.0]
    for t in range(1, n):
        pr = 0.0
        for i in range(k):
            ri = (aligned_px[t][i] / aligned_px[t - 1][i]) - 1.0
            stock_rets[i].append(ri)
            pr += weights[i] * ri
        port_rets.append(pr)
        eq.append(eq[-1] * (1.0 + pr))

    def sstd(xs: list[float]) -> float:
        m = len(xs)
        if m < 2:
            return 0.0
        mu = sum(xs) / m
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / (m - 1))

    vol20 = sstd(port_rets[-20:])
    vol1y = sstd(port_rets)
    vol_ratio = vol20 / max(vol1y, 1e-6)

    # Exact 1Y peak-to-trough max drawdown & 200-day trend
    peak, max_dd = 1.0, 0.0
    for e in eq:
        if e > peak:
            peak = e
        dd = (peak - e) / peak
        if dd > max_dd:
            max_dd = dd
    sma_win = min(200, len(eq))
    trend_up = eq[-1] >= (sum(eq[-sma_win:]) / sma_win)

    # Exact TS1 v1.0 style exposure recommendation on YOUR real holdings
    base_exp = max(0.20, min(1.0, vol1y / max(vol20, 1e-4)))
    trend_brake = 1.0 if trend_up else 0.65
    suggested_exp = max(0.20, min(1.0, base_exp * trend_brake))

    # Exact empirical 10-day rolling losses -> VaR 95%, VaR 99%, CVaR 99%
    losses_10d = sorted([1.0 - (eq[t] / eq[t - 10]) for t in range(10, len(eq))])
    mlen = len(losses_10d)
    idx95 = min(mlen - 1, round((mlen - 1) * 0.95))
    idx99 = min(mlen - 1, round((mlen - 1) * 0.99))
    var95_10d = max(0.0, losses_10d[idx95])
    var99_10d = max(0.0, losses_10d[idx99])
    tail = losses_10d[idx99:]
    cvar99_10d = max(0.0, sum(tail) / max(1, len(tail)))

    # Average pairwise correlation (detects fake diversification!)
    pair_corrs = []
    for i in range(k):
        si = sstd(stock_rets[i])
        mi = sum(stock_rets[i]) / len(stock_rets[i])
        for j in range(i + 1, k):
            sj = sstd(stock_rets[j])
            mj = sum(stock_rets[j]) / len(stock_rets[j])
            if si > 1e-9 and sj > 1e-9:
                cov = sum((a - mi) * (b - mj) for a, b in zip(stock_rets[i], stock_rets[j])) / (len(stock_rets[i]) - 1)
                pair_corrs.append(max(-1.0, min(1.0, cov / (si * sj))))
    avg_corr = sum(pair_corrs) / len(pair_corrs) if pair_corrs else 0.0

    # Worst 5% day crash attribution per holding
    ranked_days = sorted(range(len(port_rets)), key=lambda idx: port_rets[idx])
    worst_n = max(1, len(port_rets) // 20)
    worst_idx = ranked_days[:worst_n]

    holdings_out = []
    for i in range(k):
        avg_crash_hit = sum(weights[i] * stock_rets[i][d] for d in worst_idx) / worst_n
        y1_ret = (aligned_px[-1][i] / aligned_px[0][i]) - 1.0
        holdings_out.append(
            {
                "symbol": enriched[i]["symbol"],
                "name": enriched[i]["name"],
                "value": round(enriched[i]["value"], 2),
                "weight": weights[i],
                "last_px": round(enriched[i]["last_px"], 2),
                "y1": y1_ret,
                "crash_day_pct": avg_crash_hit,
                "crash_day_money": avg_crash_hit * total_val,
            }
        )
    holdings_out.sort(key=lambda x: x["crash_day_pct"])

    # Concentration & diversification warnings
    warnings = []
    max_w = max(holdings_out, key=lambda x: x["weight"])
    if max_w["weight"] > 0.30:
        warnings.append(f"High single-stock concentration: {max_w['symbol']} is {max_w['weight']*100:.0f}% of your portfolio.")
    if k >= 3 and avg_corr > 0.50:
        warnings.append(f"Fake diversification warning: average stock correlation is +{avg_corr:.2f} (stocks move together in drops).")
    if not trend_up:
        warnings.append("Portfolio is below its 200-day trend — TS1 recommends holding extra cash cushion.")

    status = "HIGH RISK" if (vol_ratio >= 1.4 or (not trend_up and vol20 * math.sqrt(252) > 0.25)) else ("ELEVATED" if (vol_ratio >= 1.15 or not trend_up) else "CALM")
    stride = max(1, len(aligned_dates) // 100)
    chart = [{"d": aligned_dates[i], "e": round(eq[i], 4)} for i in range(0, len(aligned_dates), stride)]
    if chart[-1]["d"] != aligned_dates[-1]:
        chart.append({"d": aligned_dates[-1], "e": round(eq[-1], 4)})

    return {
        "as_of": aligned_dates[-1],
        "days": n - 1,
        "total_value": round(total_val, 2),
        "y1_return": eq[-1] - 1.0,
        "vol20_ann": vol20 * math.sqrt(252.0),
        "vol1y_ann": vol1y * math.sqrt(252.0),
        "vol_ratio": vol_ratio,
        "max_dd_1y": max_dd,
        "trend": "UP" if trend_up else "DOWN",
        "suggested_exp": suggested_exp,
        "status": status,
        "avg_corr": avg_corr,
        "var95_10d": var95_10d,
        "var99_10d": var99_10d,
        "cvar99_10d": cvar99_10d,
        "warnings": warnings,
        "holdings": holdings_out,
        "chart": chart,
    }


def analyze_holdings_csv(csv_text: str, prefer_india: bool = True) -> dict[str, Any]:
    items = parse_holdings_csv(csv_text)
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        fetched = list(pool.map(lambda it: fetch_stock_series(it["raw_symbol"], prefer_india=prefer_india), items))
    return compute_holdings_risk(items, fetched)


def lookup_company(raw_ticker: str) -> dict[str, Any]:
    sym = re.sub(r"[^A-Za-z0-9.\-^=]", "", raw_ticker.strip().upper())
    if not sym:
        raise ValueError("Enter a ticker like NVDA, AAPL, RELIANCE.NS, or TCS.NS")

    # Try exact ticker first; if no dot and fails, auto-try Indian NSE (.NS) fallback!
    candidates = [sym] if "." in sym or sym.startswith("^") else [sym, f"{sym}.NS"]
    last_err = "Ticker not found"
    for cand in candidates:
        try:
            enc = urllib.parse.quote(cand)
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range=1y&interval=1d"
            raw = curl_get(url, timeout=10)
            obj = json.loads(raw)
            res_list = obj.get("chart", {}).get("result")
            if not res_list:
                continue
            res = res_list[0]
            meta = res.get("meta", {})
            ts = res.get("timestamp") or []
            q = res.get("indicators", {}).get("quote", [{}])[0]
            raw_closes = q.get("close") or []
            raw_vols = q.get("volume") or [0] * len(raw_closes)
            dates, closes, vols = [], [], []
            for t, c, v in zip(ts, raw_closes, raw_vols):
                if c is None or c <= 0:
                    continue
                dates.append(dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d"))
                closes.append(float(c))
                vols.append(int(v or 0))
            if len(closes) < 25:
                continue
            data = compute_company_metrics(cand, meta, dates, closes, vols)
            data["news"] = fetch_company_news(data["name"] if len(data["name"]) <= 35 else cand)
            return data
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"Could not find live data for '{sym}' ({last_err}). Try e.g. NVDA, AAPL, RELIANCE.NS, TCS.NS.")


def detect_llm_backend() -> tuple[str, str, str]:
    candidates: list[tuple[str, str, str]] = []
    if CUSTOM_LLM_URL:
        candidates.append(("Custom Open-Source Model", CUSTOM_LLM_URL.rstrip("/"), CUSTOM_LLM_MODEL or "local-model"))
    candidates.extend(
        [
            ("llama.cpp (Open-Source)", "http://127.0.0.1:8080/v1", CUSTOM_LLM_MODEL or "qwen2.5"),
            ("LM Studio (Open-Source)", "http://127.0.0.1:1234/v1", CUSTOM_LLM_MODEL or "local-model"),
            ("Ollama Runner", "http://127.0.0.1:11434/v1", CUSTOM_LLM_MODEL or ""),
        ]
    )
    for label, base, model in candidates:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=1.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    ids = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
                    if not model and ids:
                        preferred = sorted(
                            ids,
                            key=lambda x: (
                                0 if any(k in x.lower() for k in ("qwen3", "qwen2.5", "deepseek", "phi4", "mistral", "gemma")) else 1,
                                x,
                            ),
                        )
                        model = preferred[0]
                    return label, base, model or "local-model"
        except Exception:
            continue
    return "Verified Plain-English Explainer", "", "verified-rules"


def fmt_money(v: float, currency: str) -> str:
    n = round(v)
    if currency == "₹":
        s = str(abs(n))
        if len(s) > 3:
            head, tail = s[:-3], s[-3:]
            groups = []
            while len(head) > 2:
                groups.append(head[-2:])
                head = head[:-2]
            if head:
                groups.append(head)
            s = ",".join(reversed(groups)) + "," + tail
        return f"{'-' if n < 0 else ''}₹{s}"
    return f"{'-' if n < 0 else ''}{currency}{abs(n):,}"


def easy_verified_answer(question: str, snap: dict[str, Any], company: dict[str, Any] | None, amount: float, currency: str) -> str:
    q = question.lower()

    # If a company is loaded and the user asks about it
    if company and (
        company.get("symbol", "").lower() in q
        or any(tok in q for tok in ("company", "stock", "share", "this ticker", "news"))
    ):
        c = company
        c_cur = "₹" if c.get("currency") == "INR" else "$"
        cvar_m = fmt_money(amount * c.get("cvar99_10d", 0.0), currency)
        return (
            f"Plain-English check on {c['name']} ({c['symbol']}) — {c['risk_status']}\n"
            f"• Price: {c_cur}{c['price']:,.2f} ({c['d1']*100:+.1f}% today, {c['y1']*100:+.1f}% over 1 year). Long-term trend is {c['trend']}.\n"
            f"• Roughness: Swinging {c['vol_ratio']:.1f}x its own 1-year average ({c['vol20_ann']*100:.0f}% annualized volatility).\n"
            f"• Real Crash Risk: Worst 1-year drop was -{c['max_dd_1y']*100:.1f}%. In a bad 2-week crash (worst 1%), "
            f"expect ~-{c['cvar99_10d']*100:.1f}% (~{cvar_m} on a {fmt_money(amount, currency)} position)."
        )

    live = snap.get("live", {})
    mc = snap.get("monte_carlo", {})
    strats = {s["name"]: s for s in snap.get("strategies", [])}
    v1 = strats.get("TS1 v1.0 (Combined)", {})
    bh = strats.get("Buy & Hold", {})
    contrib = sorted(snap.get("tail_contrib", []), key=lambda x: x["avg_hit"])
    weakest = contrib[0] if contrib else {"name": "N/A", "avg_hit": 0.0}

    exp_pct = round(live.get("ts1_v1_next_exp", 0.0) * 100.0)
    cash_pct = 100 - exp_pct
    vol_now = live.get("vol20", 0.0) * 100.0
    vol_norm = live.get("sigma_base", 0.0) * 100.0
    ratio = vol_now / max(vol_norm, 0.01)
    trend = live.get("trend200", "UP")
    light = live.get("traffic_light", "CALM")
    cvar = mc.get("hybrid", {}).get("cvar99", 0.0)
    var95 = mc.get("hybrid", {}).get("var95", 0.0)

    if any(k in q for k in ("lose", "loss", "crash", "risk", "worst", "var", "cvar", "money", "safe")):
        return (
            f"Money-at-Risk on {fmt_money(amount, currency)} (200,000 simulated 2-week paths):\n"
            f"• Normal bumpy 2 weeks (1-in-20): up to -{var95*100:.1f}% ({fmt_money(amount * var95, currency)}).\n"
            f"• Severe crash (average of worst 1%): -{cvar*100:.1f}% ({fmt_money(amount * cvar, currency)}).\n"
            f"• Biggest weak spot on crash days: {weakest['name']} ({weakest['avg_hit']*100:+.2f}%/day avg hit).\n"
            f"• Every figure above comes straight from our verified Rust math engine."
        )

    if any(k in q for k in ("why", "today", "exposure", "invest", "cash", "split", "status")):
        vol_word = (
            f"swinging {ratio:.1f}x harder than usual ({vol_now:.2f}%/day vs {vol_norm:.2f}% normal)"
            if ratio >= 1.25
            else f"moving calmly ({vol_now:.2f}%/day vs {vol_norm:.2f}% normal)"
        )
        trend_word = "pointing DOWN (below its 200-day average)" if trend == "DOWN" else "pointing UP (healthy uptrend)"
        hedge_word = (
            "Stocks and bonds are falling together right now (safety net weakened)."
            if live.get("hedge_broken")
            else "Bonds are still cushioning stock drops normally."
        )
        return (
            f"Plain-English call for {live.get('date', 'latest')} — Status: {light}\n"
            f"• Split on {fmt_money(amount, currency)}: keep {exp_pct}% invested ({fmt_money(amount * exp_pct / 100.0, currency)}) and {cash_pct}% in cash ({fmt_money(amount * cash_pct / 100.0, currency)}).\n"
            f"• Why: Your portfolio is {vol_word}, and its long-term trend is {trend_word}.\n"
            f"• Safety net: {hedge_word}"
        )

    return (
        f"Summary ({live.get('date', 'latest')} — {light}):\n"
        f"• Action: Keep {exp_pct}% invested ({fmt_money(amount * exp_pct / 100.0, currency)}) and {cash_pct}% cash ({fmt_money(amount * cash_pct / 100.0, currency)}).\n"
        f"• 2-Week Crash Risk (worst 1%): -{cvar*100:.1f}% ({fmt_money(amount * cvar, currency)}). Weakest link: {weakest['name']}.\n"
        f"• 19-Year Record (after {snap.get('meta', {}).get('fee_bps', 10):.0f} bps fees): Protected worst drop -{v1.get('max_dd', 0)*100:.1f}% vs unprotected -{bh.get('max_dd', 0)*100:.1f}%."
    )


def ask_readonly_analyst(question: str, snap: dict[str, Any], company: dict[str, Any] | None, amount: float, currency: str) -> dict[str, str]:
    provider, base_url, model = detect_llm_backend()
    if not base_url:
        return {
            "provider": provider,
            "model": model,
            "answer": easy_verified_answer(question, snap, company, amount, currency),
        }

    compact: dict[str, Any] = {
        "portfolio_amount": amount,
        "currency": currency,
        "weights": snap.get("weights"),
        "live": snap.get("live"),
        "crises": snap.get("crises"),
        "monte_carlo": snap.get("monte_carlo"),
        "tail_contrib": snap.get("tail_contrib"),
        "watchlist": snap.get("watchlist"),
    }
    if company:
        compact["active_company"] = {k: v for k, v in company.items() if k != "chart"}

    sys_msg = (
        "You are a calm, trustworthy, READ-ONLY financial risk explainer. "
        "Explain in simple everyday English — NO jargon. Use 3-4 short bullet points with real money amounts. "
        "NEVER invent or modify numbers; rely strictly on VERIFIED_DATA."
    )
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 240,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"VERIFIED_DATA:\n{json.dumps(compact)}\n\nQUESTION: {question}"},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        return {"provider": provider, "model": model, "answer": out["choices"][0]["message"]["content"].strip()}
    except Exception:
        return {
            "provider": "Verified Plain-English Explainer",
            "model": "verified-rules",
            "answer": easy_verified_answer(question, snap, company, amount, currency),
        }


class TerminalHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html_bytes = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if parsed.path == "/api/status":
            provider, _, model = detect_llm_backend()
            self._send_json(200, {"ok": True, "analyst_provider": provider, "analyst_model": model})
            return

        if parsed.path == "/api/run":
            qs = urllib.parse.parse_qs(parsed.query)
            weights = qs.get("weights", ["0.35,0.25,0.20,0.15,0.05"])[0]
            fee_bps = qs.get("fee_bps", ["10"])[0]
            try:
                self._send_json(200, run_rust_engine(weights, fee_bps))
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/company":
            qs = urllib.parse.parse_qs(parsed.query)
            ticker = qs.get("ticker", [""])[0]
            try:
                self._send_json(200, lookup_company(ticker))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if parsed.path == "/api/sample-holdings":
            sample = (ROOT / "data" / "sample_zerodha_holdings.csv").read_text(encoding="utf-8")
            self._send_json(200, {"csv": sample})
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/holdings":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
                csv_text = str(body.get("csv", ""))
                prefer_india = bool(body.get("prefer_india", True))
                res = analyze_holdings_csv(csv_text, prefer_india=prefer_india)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if parsed.path == "/api/explain":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
                q = str(body.get("question", "")).strip() or "Why is this exposure recommended today?"
                snap = body.get("snapshot", {})
                company = body.get("company")
                amount = float(body.get("amount", 1000000))
                currency = str(body.get("currency", "₹"))
                self._send_json(200, ask_readonly_analyst(q, snap, company, amount, currency))
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        self.send_error(404, "Not Found")


def main() -> None:
    provider, _, model = detect_llm_backend()
    print("=== TEST SUBJECT 1 — Bloomberg-Style Risk Terminal ===")
    print(f"  URL     : http://{HOST}:{PORT}")
    print(f"  Analyst : {provider} [{model}] (STRICTLY READ-ONLY)")
    server = ThreadingHTTPServer((HOST, PORT), TerminalHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down terminal server.")


if __name__ == "__main__":
    main()
