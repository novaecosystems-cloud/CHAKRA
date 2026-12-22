use std::fs;

use crate::data::{ASSET_NAMES, MarketRow, N_ASSETS};
use crate::monte_carlo::RiskSummary;
use crate::regimes::RegimePoint;
use crate::strategies::{FEAT_NAMES, N_FEATS, Perf};

pub struct StrategyJsonRow<'a> {
    pub name: &'a str,
    pub net: Perf,
    pub gross: Perf,
    pub switches: usize,
    pub turn_per_yr: f64,
}

pub struct CrisisJsonRow<'a> {
    pub name: &'a str,
    pub bh: f64,
    pub ma: f64,
    pub vol: f64,
    pub v1: f64,
}

pub struct CurvePoint {
    pub date: String,
    pub bh_eq: f64,
    pub ma_eq: f64,
    pub v1_eq: f64,
    pub bh_dd: f64,
    pub v1_dd: f64,
    pub v1_exp: f64,
}

pub fn build_curve_series(
    rows: &[MarketRow],
    bh_net: &[f64],
    ma_net: &[f64],
    v1_net: &[f64],
    v1_exp: &[f64],
    stride: usize,
) -> Vec<CurvePoint> {
    let mut out = Vec::new();
    let (mut bh_e, mut ma_e, mut v1_e) = (1.0, 1.0, 1.0);
    let (mut bh_pk, mut v1_pk) = (1.0, 1.0);
    let n = bh_net.len();
    for i in 0..n {
        bh_e *= 1.0 + bh_net[i];
        ma_e *= 1.0 + ma_net[i];
        v1_e *= 1.0 + v1_net[i];
        if bh_e > bh_pk {
            bh_pk = bh_e;
        }
        if v1_e > v1_pk {
            v1_pk = v1_e;
        }
        if i % stride == 0 || i + 1 == n {
            out.push(CurvePoint {
                date: rows[i + 1].date.clone(),
                bh_eq: bh_e,
                ma_eq: ma_e,
                v1_eq: v1_e,
                bh_dd: (bh_pk - bh_e) / bh_pk,
                v1_dd: (v1_pk - v1_e) / v1_pk,
                v1_exp: v1_exp[i],
            });
        }
    }
    out
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[allow(clippy::too_many_arguments)]
pub fn print_json_report(
    rows: &[MarketRow],
    weights: &[f64; N_ASSETS],
    fee_bps: f64,
    n_threads: usize,
    strategies: &[StrategyJsonRow<'_>],
    crises: &[CrisisJsonRow<'_>],
    ml_b: f64,
    ml_w: &[f64; N_FEATS],
    latest: &RegimePoint,
    next_v1_exp: f64,
    lambda_stress: f64,
    ra: RiskSummary,
    rb: RiskSummary,
    rd: RiskSummary,
    worst_contrib: &[f64; N_ASSETS],
    curves: &[CurvePoint],
    ledger_path: &str,
) {
    let mut s = String::with_capacity(64 * 1024);
    s.push('{');
    s.push_str(&format!(
        "\"meta\":{{\"days\":{},\"start_date\":\"{}\",\"end_date\":\"{}\",\"fee_bps\":{:.2},\"threads\":{}}},",
        rows.len().saturating_sub(1),
        esc(&rows[0].date),
        esc(&rows.last().unwrap().date),
        fee_bps,
        n_threads
    ));

    // Live 6-market watchlist (latest close, 1D%, 1M/21d%, 1Y/252d%)
    let last = rows.last().unwrap();
    let idx_1d = rows.len().saturating_sub(2);
    let idx_1m = rows.len().saturating_sub(22);
    let idx_1y = rows.len().saturating_sub(253);
    let pct_chg = |now: f64, prev: f64| -> f64 {
        if prev.abs() < 1e-9 { 0.0 } else { (now / prev) - 1.0 }
    };
    let watch_items = [
        ("SPX", "S&P 500 (US)", last.sp500, rows[idx_1d].sp500, rows[idx_1m].sp500, rows[idx_1y].sp500),
        ("NIFTY", "Nifty 50 (India)", last.nifty50, rows[idx_1d].nifty50, rows[idx_1m].nifty50, rows[idx_1y].nifty50),
        ("VIX", "Fear Index (VIX)", last.vix, rows[idx_1d].vix, rows[idx_1m].vix, rows[idx_1y].vix),
        ("US10Y", "US 10Y Yield (%)", last.us10y, rows[idx_1d].us10y, rows[idx_1m].us10y, rows[idx_1y].us10y),
        ("GOLD", "Gold Futures", last.gold, rows[idx_1d].gold, rows[idx_1m].gold, rows[idx_1y].gold),
        ("DXY", "US Dollar Index", last.dxy, rows[idx_1d].dxy, rows[idx_1m].dxy, rows[idx_1y].dxy),
    ];
    s.push_str("\"watchlist\":[");
    for (i, &(sym, name, now, p1d, p1m, p1y)) in watch_items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"sym\":\"{sym}\",\"name\":\"{name}\",\"price\":{now:.2},\"d1\":{:.5},\"m1\":{:.5},\"y1\":{:.5}}}",
            pct_chg(now, p1d),
            pct_chg(now, p1m),
            pct_chg(now, p1y)
        ));
    }
    s.push_str("],");

    // Weights
    s.push_str("\"weights\":[");
    for i in 0..N_ASSETS {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{{\"name\":\"{}\",\"weight\":{:.4}}}", esc(ASSET_NAMES[i]), weights[i]));
    }
    s.push_str("],");

    // Latest live snapshot
    s.push_str(&format!(
        "\"live\":{{\"date\":\"{}\",\"ts1_v1_next_exp\":{:.4},\"traffic_light\":\"{}\",\"f_score\":{:.3},\"p_danger\":{:.4},\"vol20\":{:.5},\"ewma_vol\":{:.5},\"sigma_base\":{:.5},\"z_vol\":{:.3},\"z_corr\":{:.3},\"z_dd\":{:.3},\"z_vix\":{:.3},\"trend200\":\"{}\",\"sb_corr60\":{:.3},\"hedge_broken\":{},\"lambda_stress\":{:.2}}},",
        esc(&rows.last().unwrap().date),
        next_v1_exp,
        latest.regime.label(),
        latest.score,
        latest.p_danger,
        latest.vol20,
        latest.ewma_vol,
        latest.sigma_base,
        latest.z_vol,
        latest.z_corr,
        latest.z_dd,
        latest.z_vix,
        if latest.slope200_down { "DOWN" } else { "UP" },
        latest.sb_corr60,
        latest.hedge_broken,
        lambda_stress
    ));

    // Strategies
    s.push_str("\"strategies\":[");
    for (i, st) in strategies.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"name\":\"{}\",\"net_ret\":{:.5},\"gross_ret\":{:.5},\"ann_vol\":{:.5},\"sharpe\":{:.4},\"sortino\":{:.4},\"calmar\":{:.4},\"max_dd\":{:.5},\"trades\":{},\"turn_yr\":{:.3}}}",
            esc(st.name),
            st.net.ann_ret,
            st.gross.ann_ret,
            st.net.ann_vol,
            st.net.sharpe,
            st.net.sortino,
            st.net.calmar,
            st.net.max_dd,
            st.switches,
            st.turn_per_yr
        ));
    }
    s.push_str("],");

    // Crises
    s.push_str("\"crises\":[");
    for (i, c) in crises.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"name\":\"{}\",\"bh\":{:.5},\"ma\":{:.5},\"vol\":{:.5},\"v1\":{:.5}}}",
            esc(c.name),
            c.bh,
            c.ma,
            c.vol,
            c.v1
        ));
    }
    s.push_str("],");

    // Learned ML weights
    s.push_str(&format!("\"logreg\":{{\"bias\":{:.4},\"weights\":[", ml_b));
    for j in 0..N_FEATS {
        if j > 0 {
            s.push(',');
        }
        s.push_str(&format!("{{\"name\":\"{}\",\"w\":{:.4}}}", FEAT_NAMES[j], ml_w[j]));
    }
    s.push_str("]},");

    // Monte Carlo
    s.push_str(&format!(
        "\"monte_carlo\":{{\"horizon_days\":10,\"paths\":200000,\"gaussian\":{{\"var95\":{:.5},\"var99\":{:.5},\"cvar99\":{:.5},\"sims_per_sec\":{:.0}}},\"bootstrap\":{{\"var95\":{:.5},\"var99\":{:.5},\"cvar99\":{:.5},\"sims_per_sec\":{:.0}}},\"hybrid\":{{\"var95\":{:.5},\"var99\":{:.5},\"cvar99\":{:.5},\"sims_per_sec\":{:.0}}}}},",
        ra.var95, ra.var99, ra.cvar99, ra.sims_per_sec,
        rb.var95, rb.var99, rb.cvar99, rb.sims_per_sec,
        rd.var95, rd.var99, rd.cvar99, rd.sims_per_sec
    ));

    // Worst 1% day asset contribution
    s.push_str("\"tail_contrib\":[");
    for k in 0..N_ASSETS {
        if k > 0 {
            s.push(',');
        }
        s.push_str(&format!("{{\"name\":\"{}\",\"avg_hit\":{:.5}}}", esc(ASSET_NAMES[k]), worst_contrib[k]));
    }
    s.push_str("],");

    // Downsampled curves for Bloomberg terminal charts
    s.push_str("\"curves\":[");
    for (i, pt) in curves.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"d\":\"{}\",\"bh\":{:.4},\"ma\":{:.4},\"v1\":{:.4},\"bh_dd\":{:.4},\"v1_dd\":{:.4},\"exp\":{:.3}}}",
            esc(&pt.date),
            pt.bh_eq,
            pt.ma_eq,
            pt.v1_eq,
            pt.bh_dd,
            pt.v1_dd,
            pt.v1_exp
        ));
    }
    s.push_str("],");

    // Live ledger rows if present
    s.push_str("\"ledger\":[");
    if let Ok(txt) = fs::read_to_string(ledger_path) {
        let mut first = true;
        for line in txt.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 15 {
                continue;
            }
            if !first {
                s.push(',');
            }
            first = false;
            s.push_str(&format!(
                "{{\"date\":\"{}\",\"portfolio\":\"{}\",\"light\":\"{}\",\"next_exp\":{},\"p_danger\":{},\"trend\":\"{}\",\"cvar99_10d\":{}}}",
                esc(cols[1]),
                esc(cols[2]),
                esc(cols[4]),
                cols[5],
                cols[6],
                esc(cols[10]),
                cols[14]
            ));
        }
    }
    s.push_str("]}");
    println!("{s}");
}
