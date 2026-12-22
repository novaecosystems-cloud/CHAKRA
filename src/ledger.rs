use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::data::{MarketRow, N_ASSETS, ReturnDay, dot};
use crate::monte_carlo::RiskSummary;
use crate::regimes::RegimePoint;

pub fn append_live_ledger(
    path: &str,
    market_date: &str,
    portfolio_label: &str,
    weights: &[f64; N_ASSETS],
    latest: &RegimePoint,
    next_exp: f64,
    rd: RiskSummary,
) {
    let p = Path::new(path);
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("failed to create ledger directory");
    }

    let header = "utc_epoch,market_date,portfolio,weights,traffic_light,ts1_v1_next_exp,p_danger,vol20,sigma_base,vix_z,trend200,sb_corr60,var95_10d,var99_10d,cvar99_10d";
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
        "{epoch},{market_date},{portfolio_label},{w_str},{},{:.3},{:.4},{:.5},{:.5},{:+.3},{},{:+.3},{:.4},{:.4},{:.4}",
        latest.regime.label(),
        next_exp,
        latest.p_danger,
        latest.vol20,
        latest.sigma_base,
        latest.z_vix,
        if latest.slope200_down { "DOWN" } else { "UP" },
        latest.sb_corr60,
        rd.var95,
        rd.var99,
        rd.cvar99
    );
    writeln!(file, "{row}").expect("failed to append ledger row");
    println!("  [LEDGER] Logged live call -> {path}");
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
struct PortfolioScore {
    scored_days: usize,
    pending_days: usize,
    bh_eq: f64,
    ts1_eq: f64,
    prev_exp: Option<f64>,
    var99_checked: usize,
    var99_breaches: usize,
}

/// Automatically grades every logged forecast in `ledger_path` once real future market closes arrive.
/// Compares realized next-day Buy & Hold vs TS1 v1.0 (net of `fee_rate`) and counts 10-day VaR 99% breaches.
pub fn score_live_ledger(ledger_path: &str, rows: &[MarketRow], rets: &[ReturnDay], fee_rate: f64) {
    let text = fs::read_to_string(ledger_path)
        .unwrap_or_else(|e| panic!("Failed to read ledger {ledger_path}: {e}"));

    // Map market_date -> index in `rows` (so `rets[idx]` is the NEXT trading day's return!).
    let mut date_to_idx: HashMap<&str, usize> = HashMap::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        date_to_idx.insert(r.date.as_str(), i);
    }

    let mut by_port: HashMap<String, PortfolioScore> = HashMap::new();

    println!("=== Live Timestamped Track-Record Grader ({ledger_path}) ===");
    println!("  MarketDate | Portfolio        | NextExp | NextDay B&H | NextDay TS1 | 10d VaR99 Check");
    println!("  -----------+------------------+---------+-------------+-------------+----------------");

    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 15 {
            continue;
        }
        let mdate = cols[1];
        let port = cols[2];
        let Some(weights) = parse_slash_weights(cols[3]) else { continue };
        let Ok(next_exp) = cols[5].parse::<f64>() else { continue };
        let Ok(var99_10d) = cols[13].parse::<f64>() else { continue };

        let entry = by_port.entry(port.to_string()).or_insert(PortfolioScore {
            bh_eq: 1.0,
            ts1_eq: 1.0,
            ..Default::default()
        });

        let Some(&row_idx) = date_to_idx.get(mdate) else {
            println!("  {mdate:<10} | {port:<16} |  {:5.1}% |  (date not in CSV yet)", next_exp * 100.0);
            entry.pending_days += 1;
            continue;
        };

        // Next trading day return is `rets[row_idx]` (from rows[row_idx] -> rows[row_idx + 1]).
        if row_idx >= rets.len() {
            println!(
                "  {mdate:<10} | {port:<16} |  {:5.1}% |   PENDING   |   PENDING   | awaiting close",
                next_exp * 100.0
            );
            entry.pending_days += 1;
            continue;
        }

        let r_next = dot(&weights, &rets[row_idx].r);
        let fee = match entry.prev_exp {
            Some(pe) => (next_exp - pe).abs() * fee_rate,
            None => 0.0,
        };
        let r_ts1 = r_next * next_exp - fee;
        entry.prev_exp = Some(next_exp);
        entry.bh_eq *= 1.0 + r_next;
        entry.ts1_eq *= 1.0 + r_ts1;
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
                format!("BREACH ({:.2}%>{:.2}%)", loss10 * 100.0, var99_10d * 100.0)
            } else {
                format!("OK ({:+.2}%)", (cum10 - 1.0) * 100.0)
            }
        } else {
            "pending (<10d)".to_string()
        };

        println!(
            "  {mdate:<10} | {port:<16} |  {:5.1}% |   {:>+6.2}%   |   {:>+6.2}%   | {var_note}",
            next_exp * 100.0,
            r_next * 100.0,
            r_ts1 * 100.0
        );
    }

    println!("\n=== Cumulative Live Out-of-Sample Summary ===");
    let mut keys: Vec<String> = by_port.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let s = &by_port[&k];
        println!(
            "  {k:<16} | Scored={:>3} Pending={:>2} | Live B&H={:>+6.2}% | Live TS1={:>+6.2}% | 10d VaR99 breaches={}/{}",
            s.scored_days,
            s.pending_days,
            (s.bh_eq - 1.0) * 100.0,
            (s.ts1_eq - 1.0) * 100.0,
            s.var99_breaches,
            s.var99_checked
        );
    }
}
