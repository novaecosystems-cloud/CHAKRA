use std::fs;

pub const N_ASSETS: usize = 5; // [sp500, nifty50, bond10y_proxy, gold, dxy]
pub const ASSET_NAMES: [&str; N_ASSETS] = ["S&P 500", "Nifty 50", "10Y Bond*", "Gold", "USD (DXY)"];

#[derive(Clone)]
pub struct MarketRow {
    pub date: String,
    pub sp500: f64,
    pub nifty50: f64,
    pub vix: f64,
    pub us10y: f64,
    pub gold: f64,
    pub dxy: f64,
}

#[derive(Clone, Copy)]
pub struct ReturnDay {
    pub r: [f64; N_ASSETS],
    pub vix: f64,
}

pub fn load_market_csv(path: &str) -> Vec<MarketRow> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("Failed to read {path}: {e}"));
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 7 {
            continue;
        }
        let Ok(sp500) = parts[1].parse::<f64>() else { continue };
        let Ok(nifty50) = parts[2].parse::<f64>() else { continue };
        let Ok(vix) = parts[3].parse::<f64>() else { continue };
        let Ok(us10y) = parts[4].parse::<f64>() else { continue };
        let Ok(gold) = parts[5].parse::<f64>() else { continue };
        let Ok(dxy) = parts[6].parse::<f64>() else { continue };
        rows.push(MarketRow {
            date: parts[0].to_string(),
            sp500,
            nifty50,
            vix,
            us10y,
            gold,
            dxy,
        });
    }
    rows
}

pub fn build_returns(rows: &[MarketRow]) -> Vec<ReturnDay> {
    let mut out = Vec::with_capacity(rows.len().saturating_sub(1));
    for w in rows.windows(2) {
        let prev = &w[0];
        let cur = &w[1];
        let r_sp = (cur.sp500 / prev.sp500) - 1.0;
        let r_ni = (cur.nifty50 / prev.nifty50) - 1.0;
        // Transparent duration-7 bond price proxy from 10Y yield change (yield up => bond price down).
        let r_bond = (-7.0 * (cur.us10y - prev.us10y) / 100.0).clamp(-0.08, 0.08);
        let r_gold = (cur.gold / prev.gold) - 1.0;
        let r_dxy = (cur.dxy / prev.dxy) - 1.0;
        out.push(ReturnDay {
            r: [r_sp, r_ni, r_bond, r_gold, r_dxy],
            vix: cur.vix,
        });
    }
    out
}

pub fn dot(w: &[f64; N_ASSETS], r: &[f64; N_ASSETS]) -> f64 {
    let mut s = 0.0;
    for i in 0..N_ASSETS {
        s += w[i] * r[i];
    }
    s
}

pub fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    if n < 2.0 {
        return (vals.first().copied().unwrap_or(0.0), 1e-9);
    }
    let m = vals.iter().sum::<f64>() / n;
    let v = vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    (m, v.sqrt().max(1e-9))
}
