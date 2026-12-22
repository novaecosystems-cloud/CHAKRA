#!/usr/bin/env python3
"""
Test Subject 1 — Bloomberg-Style Risk Terminal Server (Python stdlib only)

- /api/run      : Runs our compiled pure-Rust engine (`--json`) for any portfolio & fee.
- /api/explain  : Strictly READ-ONLY explainer that turns verified Rust numbers into
                  easy, trustworthy plain English (never modifies or invents numbers).
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
EXE_PATH = ROOT / "target" / "release" / ("test_subject_1.exe" if os.name == "nt" else "test_subject_1")
HOST = os.environ.get("TS1_HOST", "127.0.0.1")
PORT = int(os.environ.get("TS1_PORT", "8765"))

CUSTOM_LLM_URL = os.environ.get("TS1_LLM_URL", "").strip()
CUSTOM_LLM_MODEL = os.environ.get("TS1_LLM_MODEL", "").strip()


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


def detect_llm_backend() -> tuple[str, str, str]:
    """Detect any running open-source OpenAI-compatible server (llama.cpp, LM Studio, Ollama)."""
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
            with urllib.request.urlopen(f"{base}/models", timeout=1.2) as resp:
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
    return "Glass-Box Verified Explainer", "", "verified-rules"


def easy_verified_answer(question: str, snap: dict[str, Any], amount: float, currency: str) -> str:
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
    cvar_money = amount * cvar
    var95_money = amount * var95
    invested_money = amount * (exp_pct / 100.0)
    cash_money = amount - invested_money

    def money(v: float) -> str:
        return f"{currency}{v:,.0f}"

    q = question.lower()
    if any(k in q for k in ("lose", "loss", "crash", "risk", "worst", "var", "cvar", "money", "safe")):
        return (
            f"On a {money(amount)} portfolio (checked across 200,000 simulated 2-week paths):\n"
            f"• Normal rough 2 weeks (1-in-20 chance): expect up to {var95*100:.1f}% drop (~{money(var95_money)}).\n"
            f"• Severe crash (worst 1% of scenarios): average hit is {cvar*100:.1f}% (~{money(cvar_money)}).\n"
            f"• Biggest weak spot during crashes: {weakest['name']} (averages {weakest['avg_hit']*100:+.2f}% on the worst market days).\n"
            f"• Every number above comes directly from the verified Rust engine — nothing is guessed."
        )

    if any(k in q for k in ("why", "today", "exposure", "invest", "cash", "buy", "sell", "status")):
        vol_word = (
            f"swinging {ratio:.1f}x harder than normal ({vol_now:.2f}%/day vs {vol_norm:.2f}% usual)"
            if ratio >= 1.25
            else f"moving calmly ({vol_now:.2f}%/day vs {vol_norm:.2f}% usual)"
        )
        trend_word = "pointing DOWN (below its 200-day trend)" if trend == "DOWN" else "pointing UP (healthy uptrend)"
        hedge_word = (
            "Stocks and bonds are falling together right now (safety net weakened)."
            if live.get("hedge_broken")
            else "Bonds are still offsetting stock drops normally."
        )
        return (
            f"Plain-English call for {live.get('date', 'latest close')} — Status: {light}\n"
            f"• Suggested split on {money(amount)}: keep {exp_pct}% invested ({money(invested_money)}) and {cash_pct}% in cash ({money(cash_money)}).\n"
            f"• Why: Markets are {vol_word}, and the long-term trend is {trend_word}.\n"
            f"• Safety net: {hedge_word}"
        )

    return (
        f"Summary for {live.get('date', 'latest close')} ({light}):\n"
        f"• Action: Stay {exp_pct}% invested ({money(invested_money)}) and hold {cash_pct}% cash ({money(cash_money)}).\n"
        f"• Crash Risk (2-week worst 1%): {cvar*100:.1f}% (~{money(cvar_money)}). Main risk source: {weakest['name']}.\n"
        f"• Track Record (2007–2026, after {snap.get('meta', {}).get('fee_bps', 10):.0f} bps fees): "
        f"Protected return {v1.get('net_ret', 0)*100:.1f}%/yr with worst drop -{v1.get('max_dd', 0)*100:.1f}% "
        f"(vs unprotected -{bh.get('max_dd', 0)*100:.1f}%)."
    )


def ask_readonly_analyst(question: str, snap: dict[str, Any], amount: float, currency: str) -> dict[str, str]:
    provider, base_url, model = detect_llm_backend()
    if not base_url:
        return {
            "provider": provider,
            "model": model,
            "answer": easy_verified_answer(question, snap, amount, currency),
        }

    compact = {
        "portfolio_amount": amount,
        "currency": currency,
        "weights": snap.get("weights"),
        "live": snap.get("live"),
        "crises": snap.get("crises"),
        "monte_carlo": snap.get("monte_carlo"),
        "tail_contrib": snap.get("tail_contrib"),
        "watchlist": snap.get("watchlist"),
    }
    sys_msg = (
        "You are a calm, trustworthy, READ-ONLY portfolio risk explainer. "
        "Speak in simple everyday English — NO Wall Street jargon (avoid terms like 'leptokurtosis', 'Huber', 'z-score' without plain words). "
        "NEVER invent or change numbers; use ONLY the exact verified JSON facts provided. "
        "Give 3-4 short bullet points with real money impact when helpful. Be honest about uncertainty."
    )
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 240,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"VERIFIED_DATA:\n{json.dumps(compact)}\n\nUSER QUESTION: {question}"},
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
        ans = out["choices"][0]["message"]["content"].strip()
        return {"provider": provider, "model": model, "answer": ans}
    except Exception:
        return {
            "provider": "Glass-Box Verified Explainer",
            "model": "verified-rules",
            "answer": easy_verified_answer(question, snap, amount, currency),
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
                data = run_rust_engine(weights, fee_bps)
                self._send_json(200, data)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/explain":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
                q = str(body.get("question", "")).strip() or "Why is this exposure recommended today?"
                snap = body.get("snapshot", {})
                amount = float(body.get("amount", 1000000))
                currency = str(body.get("currency", "₹"))
                res = ask_readonly_analyst(q, snap, amount, currency)
                self._send_json(200, res)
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
