# Test Subject 1 v2.0 — 1-Command Daily Market Updater & Live Timestamped Ledger
# Pulls fresh 1990-present daily bars (including BSE Sensex pre-2007 splice onto Nifty 50),
# builds leak-free data\market_2000_2026.csv (26+ years, 5 crises),
# logs Champion vs Challengers to ledger\live_calls.csv, and auto-grades past calls.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

$dataDir = Join-Path $PSScriptRoot "data"
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

$p1 = 631152000 # 1990-01-01 UTC
$p2 = [int64][double]::Parse((Get-Date -UFormat %s)) + 86400

$tickers = @(
    @{ s = "^GSPC";    n = "sp500"   },
    @{ s = "^NSEI";    n = "nifty50" },
    @{ s = "^BSESN";   n = "sensex"  },
    @{ s = "^VIX";     n = "vix"     },
    @{ s = "^TNX";     n = "us10y"   },
    @{ s = "GC=F";     n = "gold"    },
    @{ s = "DX-Y.NYB"; n = "dxy"     }
)

Write-Host "[1/3] Fetching latest 1990-present daily market bars..." -ForegroundColor Cyan
foreach ($t in $tickers) {
    $enc = [uri]::EscapeDataString($t.s)
    $url = "https://query1.finance.yahoo.com/v8/finance/chart/$($enc)?period1=$p1&period2=$p2&interval=1d"
    $out = Join-Path $dataDir "$($t.n).json"
    curl.exe -sL -A "Mozilla/5.0" "$url" -o "$out"
    if ((Get-Item $out).Length -lt 1000) {
        throw "Download failed or empty for $($t.s)"
    }
}

Write-Host "[2/3] Aligning 26-year leak-free CSV (Sensex spliced cleanly onto Nifty 50 pre-2007)..." -ForegroundColor Cyan
python -c "
import json, csv, datetime as dt
from pathlib import Path

data_dir = Path(r'$dataDir')
def load_j(n):
    obj = json.loads((data_dir / f'{n}.json').read_text(encoding='utf-8'))
    res = obj['chart']['result'][0]
    dmap = {}
    for t, c in zip(res['timestamp'], res['indicators']['quote'][0]['close']):
        if c is not None and c > 0:
            dmap[dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%d')] = float(c)
    return dmap

sp, ni, bs, vx, ty, gd, dx = [load_j(k) for k in ('sp500','nifty50','sensex','vix','us10y','gold','dxy')]
anchor = min(ni.keys())
scale = ni[anchor] / bs[anchor]
india = dict(ni)
for d, v in bs.items():
    if d < anchor:
        india[d] = v * scale

series = {'sp500': sp, 'nifty50': india, 'vix': vx, 'us10y': ty, 'gold': gd, 'dxy': dx}
names = ['sp500', 'nifty50', 'vix', 'us10y', 'gold', 'dxy']
last_seen = {n: None for n in names}
rows = []
for d in sorted(sp.keys()):
    for n in names:
        if d in series[n]:
            last_seen[n] = series[n][d]
    if all(last_seen[n] is not None for n in names):
        rows.append([d] + [f'{last_seen[n]:.4f}' for n in names])

out_csv = data_dir / 'market_2000_2026.csv'
with out_csv.open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['date'] + names)
    w.writerows(rows)
print(f'  Aligned {len(rows)} trading days ({rows[0][0]} -> {rows[-1][0]})')
"

$exe = Join-Path $PSScriptRoot "target\release\test_subject_1.exe"
if (-not (Test-Path $exe)) {
    cargo build --release
}

Write-Host "[3/3] Logging Champion vs Challengers live calls..." -ForegroundColor Cyan
$ledger = "ledger\live_calls.csv"
& $exe --weights 0.35,0.25,0.20,0.15,0.05 --label default_us_india --log-live $ledger | Select-String -Pattern "TS1 v1.0 Next-Session|LEDGER|RECORD"
& $exe --weights 0,1,0,0,0               --label nifty50_india    --log-live $ledger | Select-String -Pattern "TS1 v1.0 Next-Session|LEDGER|RECORD"
& $exe --weights 1,0,0,0,0               --label sp500_us         --log-live $ledger | Select-String -Pattern "TS1 v1.0 Next-Session|LEDGER|RECORD"

Write-Host "`n=== Auto-Grading Live Champion vs Challenger Track Record ===" -ForegroundColor Green
& $exe --score-ledger $ledger
Write-Host "`nTo timestamp permanently in Git:" -ForegroundColor Yellow
Write-Host '  git add ledger/live_calls.csv; git commit -m "Live call $(Get-Date -Format yyyy-MM-dd)"; git push'
