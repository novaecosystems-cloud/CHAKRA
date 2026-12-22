#!/usr/bin/env python3
"""
Test Subject 1 — Bloomberg-Style Terminal Server (Python stdlib only, zero pip deps)

Architecture:
  - /api/run?weights=0.35,0.25,0.20,0.15,0.05&fee_bps=10
      Executes our compiled pure-Rust engine (`target/release/test_subject_1.exe --json`)
      and returns 100% deterministic, verified risk numbers + 19-year chart data.
  - /api/explain  (POST {"question": "...", "snapshot": {...}})
      READ-ONLY AI Analyst: inspects ONLY Rust's verified JSON snapshot and answers
      in plain English. Supports any OpenAI-compatible open-source LLM backend
      (llama.cpp llama-server, LM Studio, vLLM, or Ollama — e.g. Qwen2.5-3B / Qwen3-4B),
      with an instant deterministic Glass-Box fallback if no local LLM is running.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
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

# Open-source OpenAI-compatible endpoints checked in priority order:
# 1) Custom env override (e.g. llama.cpp server / LM Studio / vLLM / DeepSeek / Qwen3)
# 2) Local llama-server on :8080 (Qwen2.5-3B / Qwen3-4B GGUF)
# 3) Local LM Studio on :1234
# 4) Local Ollama OpenAI-compat API on :11434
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
    """Return (provider_label, base_url, model_name) for the strongest running open-source backend."""
    candidates: list[tuple[str, str, str]] = []
    if CUSTOM_LLM_URL:
        candidates.append(("Custom Open-Source API", CUSTOM_LLM_URL.rstrip("/"), CUSTOM_LLM_MODEL or "local-model"))
    candidates.extend(
        [
            ("llama.cpp (Open-Source GGUF)", "http://127.0.0.1:8080/v1", CUSTOM_LLM_MODEL or "qwen2.5"),
            ("LM Studio (Open-Source)", "http://127.0.0.1:1234/v1", CUSTOM_LLM_MODEL or "local-model"),
            ("Ollama Open-Source Runner", "http://127.0.0.1:11434/v1", CUSTOM_LLM_MODEL or ""),
        ]
    )
    for label, base, model in candidates:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=1.2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    ids = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
                    if not model and ids:
                        # Prefer Qwen / DeepSeek / Mistral / larger models over tiny 1B models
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
    return "Deterministic Glass-Box Analyst (Zero-LLM)", "", "glassbox-rules"


def glassbox_fallback_answer(question: str, snap: dict[str, Any]) -> str:
    live = snap.get("live", {})
    mc = snap.get("monte_carlo", {})
    strats = {s["name"]: s for s in snap.get("strategies", [])}
    v1 = strats.get("TS1 v1.0 (Combined)", {})
    bh = strats.get("Buy & Hold", {})
    ma = strats.get("200-DMA Baseline", {})
    contrib = sorted(snap.get("tail_contrib", []), key=lambda x: x["avg_hit"])
    weakest = contrib[0] if contrib else {"name": "N/A", "avg_hit": 0.0}

    q = question.lower()
    exp_pct = live.get("ts1_v1_next_exp", 0.0) * 100.0
    vol20 = live.get("vol20", 0.0) * 100.0
    sbase = live.get("sigma_base", 0.0) * 100.0
    light = live.get("traffic_light", "CALM")
    trend = live.get("trend200", "UP")
    cvar = mc.get("hybrid", {}).get("cvar99", 0.0) * 100.0
    g_cvar = mc.get("gaussian", {}).get("cvar99", 0.0) * 100.0

    if any(k in q for k in ("var", "cvar", "tail", "crash", "worst", "lose", "loss")):
        return (
            f"Under current regime ({light}), TS1's Huber Hybrid Monte Carlo (200,000 10-day paths) estimates "
            f"10-day VaR 99% = {mc.get('hybrid', {}).get('var99', 0)*100:.2f}% and CVaR 99% (average worst-1% crash) = {cvar:.2f}% "
            f"(vs Gaussian's thin-tailed {g_cvar:.2f}%). The weakest link on worst 1% historical days is "
            f"{weakest['name']} ({weakest['avg_hit']*100:+.2f}% avg daily hit)."
        )
    if any(k in q for k in ("why", "exposure", "today", "status", "signal", "trend")):
        return (
            f"As of {live.get('date', 'latest')}, TS1 v1.0 sets next-session exposure to {exp_pct:.0f}% "
            f"(Traffic Light: {light}, P_danger = {live.get('p_danger', 0)*100:.1f}%). "
            f"Drivers: 20-day daily vol is {vol20:.2f}% vs normal baseline {sbase:.2f}% (Vol Z = {live.get('z_vol', 0):+.2f}), "
            f"200-day trend is {trend}, VIX Z = {live.get('z_vix', 0):+.2f}, and S&P-Bond 60d correlation is {live.get('sb_corr60', 0):+.2f}."
        )
    return (
        f"Snapshot ({live.get('date', '?')}): TS1 v1.0 recommends {exp_pct:.0f}% exposure ({light}, 200d trend {trend}). "
        f"Net of {snap.get('meta', {}).get('fee_bps', 10):.0f} bps fees over 19 years, TS1 v1.0 achieved Sharpe {v1.get('sharpe', 0):.2f} "
        f"(vs Buy & Hold {bh.get('sharpe', 0):.2f} and 200-DMA {ma.get('sharpe', 0):.2f}) with {v1.get('turn_yr', 0):.1f}x/yr turnover. "
        f"10-day Hybrid CVaR 99% is {cvar:.2f}%; weakest link in crashes is {weakest['name']} ({weakest['avg_hit']*100:+.2f}%)."
    )


def ask_readonly_analyst(question: str, snap: dict[str, Any]) -> dict[str, str]:
    provider, base_url, model = detect_llm_backend()
    if not base_url:
        return {"provider": provider, "model": model, "answer": glassbox_fallback_answer(question, snap)}

    compact = {
        "meta": snap.get("meta"),
        "weights": snap.get("weights"),
        "live": snap.get("live"),
        "strategies": snap.get("strategies"),
        "crises": snap.get("crises"),
        "logreg": snap.get("logreg"),
        "monte_carlo": snap.get("monte_carlo"),
        "tail_contrib": snap.get("tail_contrib"),
    }
    sys_msg = (
        "You are the READ-ONLY Quantitative Risk Analyst for Test Subject 1. "
        "You NEVER modify or invent numbers. Answer strictly from the verified Rust JSON snapshot provided. "
        "Keep answers concise (2-4 sharp institutional sentences), cite exact percentages from the JSON, "
        "and clearly explain the math in plain English when asked."
    )
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 220,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"VERIFIED_RUST_JSON:\n{json.dumps(compact)}\n\nQUESTION: {question}"},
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
            "provider": "Deterministic Glass-Box Analyst (LLM Fallback)",
            "model": "glassbox-rules",
            "answer": glassbox_fallback_answer(question, snap),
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
            self._send_json(200, {"ok": True, "engine": str(EXE_PATH.name), "analyst_provider": provider, "analyst_model": model})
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
                q = str(body.get("question", "")).strip() or "Summarize today's risk reading."
                snap = body.get("snapshot", {})
                res = ask_readonly_analyst(q, snap)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        self.send_error(404, "Not Found")


def main() -> None:
    provider, _, model = detect_llm_backend()
    print(f"=== TEST SUBJECT 1 — Bloomberg-Style Risk Terminal ===")
    print(f"  URL     : http://{HOST}:{PORT}")
    print(f"  Engine  : {EXE_PATH}")
    print(f"  Analyst : {provider} [{model}] (STRICTLY READ-ONLY)")
    server = ThreadingHTTPServer((HOST, PORT), TerminalHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down terminal server.")


if __name__ == "__main__":
    main()
