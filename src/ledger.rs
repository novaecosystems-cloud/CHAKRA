use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::data::{MarketRow, N_ASSETS, ReturnDay, dot};
use crate::monte_carlo::RiskSummary;
use crate::regimes::RegimePoint;
use crate::strategies::eval_perf;

pub const MIN_PROMOTION_DAYS: usize = 60;
pub const MIN_SHARPE_MARGIN: f64 = 0.10;

#[derive(Clone, Copy)]
pub struct LiveExposures {
    pub champion_v1: f64,
    pub challenger_volmgr: f64,
    pub challenger_dma200: f64,
}

pub fn append_live_ledger(
    path: &str,
    market_date: &str,
    portfolio_label: &str,
    weights: &[f64; N_ASSETS],
    latest: &RegimePoint,
    exps: LiveExposures,
    rd: RiskSummary,
) {
    let p = Path::new(path);
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("failed to create ledger directory");
    }

    let header = "utc_epoch,market_date,portfolio,weights,traffic_light,ts1_v1_next_exp,p_danger,vol20,sigma_base,vix_z,trend200,sb_corr60,var95_10d,var99_10d,cvar99_10d,volmgr_next_exp,dma200_next_exp";
    let key = format!(",{market_date},{portfolio_label},");
    let existing = fs::read_to_string(p).unwrap_or_default();
    if existing.lines().any(|ln| ln.contains(&key)) {
        println!("  [LEDGER] Already logged {market_date} ({portfolio_label}) in {path} — skipped duplicate.");
        return;
    }

    let needs_header = existing.trim().is_empty();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .unwrap_or_else(|e| panic!("failed to open ledger {path}: {e}"));
    if needs_header {
        writeln!(file, "{header}").expect("failed to write ledger header");
    }
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let w_str = format!(
        "{:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        weights[0], weights[1], weights[2], weights[3], weights[4]
    );
    let row = format!(
        "{epoch},{market_date},{portfolio_label},{w_str},{},{:.3},{:.4},{:.5},{:.5},{:+.3},{},{:+.3},{:.4},{:.4},{:.4},{:.3},{:.3}",
        latest.regime.label(),
        exps.champion_v1,
        latest.p_danger,
        latest.vol20,
        latest.sigma_base,
        latest.z_vix,
        if latest.slope200_down { "DOWN" } else { "UP" },
        latest.sb_corr60,
        rd.var95,
        rd.var99,
        rd.cvar99,
        exps.challenger_volmgr,
        exps.challenger_dma200
    );
    writeln!(file, "{row}").expect("failed to append ledger row");
    println!("  [LEDGER] Logged Champion vs Challenger -> {path}");
    println!("  [RECORD] {row}");
}

fn parse_slash_weights(s: &str) -> Option<[f64; N_ASSETS]> {
    let vals: Vec<f64> = s.split('/').filter_map(|p| p.parse::<f64>().ok()).collect();
    if vals.len() != N_ASSETS {
        return None;
    }
    let mut w = [0.0; N_ASSETS];
    w.copy_from_slice(&vals);
    Some(w)
}

#[derive(Default)]
struct Track {
    eq: f64,
    prev_exp: Option<f64>,
    daily_r: Vec<f64>,
}

impl Track {
    fn new() -> Self {
        Self { eq: 1.0, prev_exp: None, daily_r: Vec::new() }
    }

    fn step(&mut self, r_next: f64, exp: f64, fee_rate: f64) -> f64 {
        let fee = match self.prev_exp {
            Some(pe) => (exp - pe).abs() * fee_rate,
            None => 0.0,
        };
        let net = r_next * exp - fee;
        self.prev_exp = Some(exp);
        self.eq *= 1.0 + net;
        self.daily_r.push(net);
        net
    }
}

struct PortfolioScore {
    scored_days: usize,
    pending_days: usize,
    bh: Track,
    champ: Track,
    volmgr: Track,
    dma200: Track,
    var99_checked: usize,
    var99_breaches: usize,
}

impl PortfolioScore {
    fn new() -> Self {
        Self {
            scored_days: 0,
            pending_days: 0,
            bh: Track::new(),
            champ: Track::new(),
            volmgr: Track::new(),
            dma200: Track::new(),
            var99_checked: 0,
            var99_breaches: 0,
        }
    }
}

/// Safe promotion gate: prevents chasing short-term noise.
/// Only promotes a Challenger if >= 60 real out-of-sample days are scored AND its Net Sharpe
/// beats Champion (`TS1 v1.0`) by at least `+0.10`.
pub fn promotion_verdict(scored_days: usize, champ_sharpe: f64, volmgr_sharpe: f64, dma_sharpe: f64) -> String {
    if scored_days < MIN_PROMOTION_DAYS {
        return format!("HOLD CHAMPION ({scored_days}/{MIN_PROMOTION_DAYS} live days)");
    }
    if volmgr_sharpe >= champ_sharpe + MIN_SHARPE_MARGIN && volmgr_sharpe >= dma_sharpe {
        format!("PROMOTE VolMgr (Sharpe {volmgr_sharpe:.2} > {champ_sharpe:.2})")
    } else if dma_sharpe >= champ_sharpe + MIN_SHARPE_MARGIN {
        format!("PROMOTE 200-DMA (Sharpe {dma_sharpe:.2} > {champ_sharpe:.2})")
    } else {
        format!("KEEP CHAMPION (Sharpe {champ_sharpe:.2})")
    }
}

/// Automatically grades Champion (TS1 v1.0) vs Challengers (VolMgr & 200-DMA) on real future closes.
pub fn score_live_ledger(ledger_path: &str, rows: &[MarketRow], rets: &[ReturnDay], fee_rate: f64) {
    let text = fs::read_to_string(ledger_path)
        .unwrap_or_else(|e| panic!("Failed to read ledger {ledger_path}: {e}"));

    let mut date_to_idx: HashMap<&str, usize> = HashMap::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        date_to_idx.insert(r.date.as_str(), i);
    }

    let mut by_port: HashMap<String, PortfolioScore> = HashMap::new();

    println!("=== Live Champion vs Challenger Grader ({ledger_path}) ===");
    println!("  MarketDate | Portfolio        | Champ / VolM / DMA | Next B&H | Champ Net | 10d VaR99");
    println!("  -----------+------------------+--------------------+----------+-----------+-----------");

    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 15 {
            continue;
        }
        let mdate = cols[1];
        let port = cols[2];
        let Some(weights) = parse_slash_weights(cols[3]) else { continue };
        let Ok(champ_exp) = cols[5].parse::<f64>() else { continue };
        let Ok(var99_10d) = cols[13].parse::<f64>() else { continue };
        // Backward-compatible with 15-col legacy rows: fall back to champ_exp if challenger cols absent.
        let volm_exp = cols.get(15).and_then(|s| s.parse::<f64>().ok()).unwrap_or(champ_exp);
        let dma_exp = cols.get(16).and_then(|s| s.parse::<f64>().ok()).unwrap_or(champ_exp);

        let entry = by_port.entry(port.to_string()).or_insert_with(PortfolioScore::new);

        let Some(&row_idx) = date_to_idx.get(mdate) else {
            println!("  {mdate:<10} | {port:<16} | {:>4.0}% / {:>4.0}% / {:>3.0}% | (date missing)", champ_exp * 100.0, volm_exp * 100.0, dma_exp * 100.0);
            entry.pending_days += 1;
            continue;
        };

        if row_idx >= rets.len() {
            println!(
                "  {mdate:<10} | {port:<16} | {:>4.0}% / {:>4.0}% / {:>3.0}% | PENDING  |  PENDING  | awaiting",
                champ_exp * 100.0,
                volm_exp * 100.0,
                dma_exp * 100.0
            );
            entry.pending_days += 1;
            continue;
        }

        let r_next = dot(&weights, &rets[row_idx].r);
        let _ = entry.bh.step(r_next, 1.0, 0.0);
        let r_champ = entry.champ.step(r_next, champ_exp, fee_rate);
        let _ = entry.volmgr.step(r_next, volm_exp, fee_rate);
        let _ = entry.dma200.step(r_next, dma_exp, fee_rate);
        entry.scored_days += 1;

        let var_note = if row_idx + 10 <= rets.len() {
            let mut cum10 = 1.0;
            for d in &rets[row_idx..(row_idx + 10)] {
                cum10 *= 1.0 + dot(&weights, &d.r);
            }
            let loss10 = 1.0 - cum10;
            entry.var99_checked += 1;
            if loss10 > var99_10d {
                entry.var99_breaches += 1;
                format!("BREACH {:.1}%", loss10 * 100.0)
            } else {
                format!("OK {:+.1}%", (cum10 - 1.0) * 100.0)
            }
        } else {
            "pending".to_string()
        };

        println!(
            "  {mdate:<10} | {port:<16} | {:>4.0}% / {:>4.0}% / {:>3.0}% | {:>+6.2}%  |  {:>+6.2}%  | {var_note}",
            champ_exp * 100.0,
            volm_exp * 100.0,
            dma_exp * 100.0,
            r_next * 100.0,
            r_champ * 100.0
        );
    }

    println!("\n=== Cumulative Champion vs Challenger Verdict (Net of {:.2}% Fees) ===", fee_rate * 100.0);
    let mut keys: Vec<String> = by_port.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let s = &by_port[&k];
        let sh_c = if s.scored_days >= 2 { eval_perf(&s.champ.daily_r).sharpe } else { 0.0 };
        let sh_v = if s.scored_days >= 2 { eval_perf(&s.volmgr.daily_r).sharpe } else { 0.0 };
        let sh_d = if s.scored_days >= 2 { eval_perf(&s.dma200.daily_r).sharpe } else { 0.0 };
        let verdict = promotion_verdict(s.scored_days, sh_c, sh_v, sh_d);
        println!(
            "  {k:<16} | Days={:>3} (Pend={:>2}) | B&H={:>+5.2}% | Champ={:>+5.2}% | VolMgr={:>+5.2}% | DMA={:>+5.2}% | VaR99={}/{} | {verdict}",
            s.scored_days,
            s.pending_days,
            (s.bh.eq - 1.0) * 100.0,
            (s.champ.eq - 1.0) * 100.0,
            (s.volmgr.eq - 1.0) * 100.0,
            (s.dma200.eq - 1.0) * 100.0,
            s.var99_breaches,
            s.var99_checked
        );
    }
}
