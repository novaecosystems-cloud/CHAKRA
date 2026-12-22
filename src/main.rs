mod data;
mod json_out;
mod ledger;
mod monte_carlo;
mod regimes;
mod strategies;

use std::env;
use std::thread;

use crate::data::{ASSET_NAMES, N_ASSETS, build_returns, dot, load_market_csv};
use crate::json_out::{CrisisJsonRow, StrategyJsonRow, build_curve_series, print_json_report};
use crate::ledger::{LiveExposures, append_live_ledger, score_live_ledger};
use crate::monte_carlo::{SimModel, simulate_multicore};
use crate::regimes::{Regime, compute_regimes};
use crate::strategies::{
    FEAT_NAMES, N_FEATS, apply_fees, eval_perf, next_dma200_exposure, next_ts1_v1_exposure,
    next_vol_managed_exposure, run_purged_logreg, run_ts1_v1, run_vol_managed, window_max_dd,
};

fn parse_flag_str<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let mut i = 1;
    while i + 1 < args.len() {
        if args[i] == flag {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn parse_weights(args: &[String]) -> [f64; N_ASSETS] {
    let default = [0.35, 0.25, 0.20, 0.15, 0.05];
    if let Some(raw) = parse_flag_str(args, "--weights") {
        let parts: Vec<f64> = raw.split(',').filter_map(|s| s.trim().parse::<f64>().ok()).collect();
        if parts.len() == N_ASSETS {
            let sum: f64 = parts.iter().sum();
            if sum > 0.0 {
                let mut w = [0.0; N_ASSETS];
                for k in 0..N_ASSETS {
                    w[k] = parts[k] / sum;
                }
                return w;
            }
        }
        eprintln!("WARN: invalid --weights (need 5 comma-separated numbers); using default.");
    }
    default
}

fn parse_fee_bps(args: &[String]) -> f64 {
    if let Some(raw) = parse_flag_str(args, "--fee-bps")
        && let Ok(v) = raw.parse::<f64>()
        && v >= 0.0
    {
        return v;
    }
    10.0 // default: 10 bps (0.10%) per dollar traded
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let weights = parse_weights(&args);
    let fee_bps = parse_fee_bps(&args);
    let fee_rate = fee_bps / 10_000.0;
    let rows = load_market_csv("data/market_2000_2026.csv");
    let rets = build_returns(&rows);

    if let Some(ledger_path) = parse_flag_str(&args, "--score-ledger") {
        score_live_ledger(ledger_path, &rows, &rets, fee_rate);
        return;
    }

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let json_mode = args.iter().any(|a| a == "--json");
    let regimes = compute_regimes(&rets, &weights);

    if !json_mode {
        println!("=== TEST SUBJECT 1 — Glass-Box Systemic Risk Engine (Pure Rust, {n_threads} threads) ===");
        println!(
            "Data   : {} trading days ({} -> {}) | Fee: {:.2}% ({:.0} bps) per rebalance",
            rets.len(),
            rows[0].date,
            rows.last().unwrap().date,
            fee_rate * 100.0,
            fee_bps
        );
        print!("Weights: ");
        for i in 0..N_ASSETS {
            print!("{} {:.0}%{}", ASSET_NAMES[i], weights[i] * 100.0, if i + 1 < N_ASSETS { " | " } else { "" });
        }
        println!("\n(*10Y Bond is a transparent duration-7 price proxy from ^TNX yield changes.)");
    }

    // --- Strictly Causal Walk-Forward Judge (every decision on day t uses ONLY <= t-1) ---
    let mut bh_r = Vec::with_capacity(rets.len());
    let mut bh_exp = Vec::with_capacity(rets.len());
    let mut ma_exp_vec = Vec::with_capacity(rets.len());
    let mut ts1_exp_vec = Vec::with_capacity(rets.len());
    let mut eq_bh = 1.0_f64;
    let mut eq_hist = Vec::with_capacity(rets.len() + 1);
    eq_hist.push(1.0);

    let (mut c_calm, mut c_frag, mut c_cris) = (0usize, 0usize, 0usize);
    for t in 0..rets.len() {
        let r_today = dot(&weights, &rets[t].r);
        bh_r.push(r_today);
        bh_exp.push(1.0);

        let ma_exp = if eq_hist.len() > 200 {
            let prev = eq_hist[eq_hist.len() - 1];
            let sma = eq_hist[eq_hist.len() - 200..].iter().sum::<f64>() / 200.0;
            if prev >= sma { 1.0 } else { 0.25 }
        } else {
            1.0
        };
        ma_exp_vec.push(ma_exp);

        let reg = if t == 0 { Regime::Calm } else { regimes[t - 1].regime };
        match reg {
            Regime::Calm => c_calm += 1,
            Regime::Fragile => c_frag += 1,
            Regime::Crisis => c_cris += 1,
        }
        ts1_exp_vec.push(reg.exposure());

        eq_bh *= 1.0 + r_today;
        eq_hist.push(eq_bh);
    }

    let (ml_exp_vec, ml_w, ml_b) = run_purged_logreg(&regimes, &eq_hist);
    let vol_exp_vec = run_vol_managed(&regimes);
    let v1_exp_vec = run_ts1_v1(&regimes);

    let (bh_net, bh_sw, bh_turn) = apply_fees(&bh_r, &bh_exp, fee_rate);
    let (ma_net, ma_sw, ma_turn) = apply_fees(&bh_r, &ma_exp_vec, fee_rate);
    let (ts1_net, ts1_sw, ts1_turn) = apply_fees(&bh_r, &ts1_exp_vec, fee_rate);
    let (ml_net, ml_sw, ml_turn) = apply_fees(&bh_r, &ml_exp_vec, fee_rate);
    let (vol_net, vol_sw, vol_turn) = apply_fees(&bh_r, &vol_exp_vec, fee_rate);
    let (v1_net, v1_sw, v1_turn) = apply_fees(&bh_r, &v1_exp_vec, fee_rate);

    let (ma_gross, _, _) = apply_fees(&bh_r, &ma_exp_vec, 0.0);
    let (ts1_gross, _, _) = apply_fees(&bh_r, &ts1_exp_vec, 0.0);
    let (ml_gross, _, _) = apply_fees(&bh_r, &ml_exp_vec, 0.0);
    let (vol_gross, _, _) = apply_fees(&bh_r, &vol_exp_vec, 0.0);
    let (v1_gross, _, _) = apply_fees(&bh_r, &v1_exp_vec, 0.0);

    let years = (rets.len() as f64) / 252.0;
    let latest = regimes.last().unwrap();
    let latest_date = rows.last().unwrap().date.as_str();
    let next_v1_exp = next_ts1_v1_exposure(latest, *v1_exp_vec.last().unwrap_or(&1.0));
    let next_volm_exp = next_vol_managed_exposure(latest, *vol_exp_vec.last().unwrap_or(&1.0));
    let next_dma_exp = next_dma200_exposure(&eq_hist);
    let lambda_stress = match latest.regime {
        Regime::Calm => 0.15,
        Regime::Fragile => 0.45,
        Regime::Crisis => 0.80,
    };

    let n_sims = 200_000usize;
    let horizon = 10usize;
    let ra = simulate_multicore(SimModel::Gaussian, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);
    let rb = simulate_multicore(SimModel::Bootstrap, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);
    let rd = simulate_multicore(SimModel::Hybrid, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);

    let mut day_idx: Vec<(usize, f64)> = rets.iter().enumerate().map(|(i, d)| (i, dot(&weights, &d.r))).collect();
    day_idx.sort_by(|a, b| a.1.total_cmp(&b.1));
    let tail_n = (rets.len() / 100).max(1);
    let mut contrib = [0.0; N_ASSETS];
    for &(i, _) in &day_idx[..tail_n] {
        for k in 0..N_ASSETS {
            contrib[k] += (weights[k] * rets[i].r[k]) / (tail_n as f64);
        }
    }

    let crisis_defs = [
        ("2000 DotCom", "2000-09-01", "2002-10-31"),
        ("2008 GFC", "2008-01-01", "2009-03-31"),
        ("2011 Euro", "2011-04-01", "2011-12-31"),
        ("2020 COVID", "2020-01-01", "2020-04-30"),
        ("2022 Rate", "2022-01-01", "2022-12-31"),
    ];

    if json_mode {
        let strat_rows = [
            StrategyJsonRow { name: "Buy & Hold", net: eval_perf(&bh_net), gross: eval_perf(&bh_net), switches: bh_sw, turn_per_yr: bh_turn / years },
            StrategyJsonRow { name: "200-DMA Baseline", net: eval_perf(&ma_net), gross: eval_perf(&ma_gross), switches: ma_sw, turn_per_yr: ma_turn / years },
            StrategyJsonRow { name: "TS1-Bayes (Filter)", net: eval_perf(&ts1_net), gross: eval_perf(&ts1_gross), switches: ts1_sw, turn_per_yr: ts1_turn / years },
            StrategyJsonRow { name: "TS1-LogReg (Purged)", net: eval_perf(&ml_net), gross: eval_perf(&ml_gross), switches: ml_sw, turn_per_yr: ml_turn / years },
            StrategyJsonRow { name: "TS1-VolMgr (M&M17)", net: eval_perf(&vol_net), gross: eval_perf(&vol_gross), switches: vol_sw, turn_per_yr: vol_turn / years },
            StrategyJsonRow { name: "TS1 v1.0 (Combined)", net: eval_perf(&v1_net), gross: eval_perf(&v1_gross), switches: v1_sw, turn_per_yr: v1_turn / years },
        ];
        let crisis_rows: Vec<CrisisJsonRow<'_>> = crisis_defs
            .iter()
            .map(|&(name, s, e)| CrisisJsonRow {
                name,
                bh: window_max_dd(&bh_net, &rows, s, e),
                ma: window_max_dd(&ma_net, &rows, s, e),
                vol: window_max_dd(&vol_net, &rows, s, e),
                v1: window_max_dd(&v1_net, &rows, s, e),
            })
            .collect();
        let curves = build_curve_series(&rows, &bh_net, &ma_net, &v1_net, &v1_exp_vec, 15);
        print_json_report(
            &rows,
            &weights,
            fee_bps,
            n_threads,
            &strat_rows,
            &crisis_rows,
            ml_b,
            &ml_w,
            latest,
            next_v1_exp,
            lambda_stress,
            ra,
            rb,
            rd,
            &contrib,
            &curves,
            "ledger/live_calls.csv",
        );
        return;
    }

    let print_row = |name: &str, net: &[f64], _gross: &[f64], sw: usize, turn: f64| {
        let pn = eval_perf(net);
        println!(
            "  {name:<22} | {:5.1}% | {:5.1}% | {:4.2} | {:4.2} | {:4.2} | {:4.1}% | {:>5} | {:>4.1}x",
            pn.ann_ret * 100.0,
            pn.ann_vol * 100.0,
            pn.sharpe,
            pn.sortino,
            pn.calmar,
            pn.max_dd * 100.0,
            sw,
            turn / years
        );
    };

    println!("\n=== Walk-Forward Judge (Zero Lookahead, Net of {:.2}% Fees, 2000-2026) ===", fee_rate * 100.0);
    println!("  Strategy               | NetRet | AnnVol | Shrp | Sort | Calm | MaxDD | Trds  | Turn");
    println!("  -----------------------+--------+--------+------+------+------+-------+-------+------");
    print_row("A) Buy & Hold", &bh_net, &bh_net, bh_sw, bh_turn);
    print_row("B) 200-DMA Baseline", &ma_net, &ma_gross, ma_sw, ma_turn);
    print_row("C) TS1-Bayes (Filter)", &ts1_net, &ts1_gross, ts1_sw, ts1_turn);
    print_row("D) TS1-LogReg (Purged)", &ml_net, &ml_gross, ml_sw, ml_turn);
    print_row("E) TS1-VolMgr (M&M17)", &vol_net, &vol_gross, vol_sw, vol_turn);
    print_row("F) TS1 v1.0 (Combined)", &v1_net, &v1_gross, v1_sw, v1_turn);

    let tot = rets.len() as f64;
    println!(
        "  Bayes regime share     : CALM {:.1}% | FRAGILE {:.1}% | CRISIS {:.1}%",
        c_calm as f64 * 100.0 / tot,
        c_frag as f64 * 100.0 / tot,
        c_cris as f64 * 100.0 / tot
    );
    print!("  LogReg learned weights : bias={:+.2}", ml_b);
    for j in 0..N_FEATS {
        print!(" | {}={:+.2}", FEAT_NAMES[j], ml_w[j]);
    }
    println!();

    println!("\n=== Real Crisis Drawdowns (Net of Fees, Max Peak-to-Trough Hit) ===");
    for (name, s, e) in crisis_defs {
        println!(
            "  {name:<10} | B&H: {:5.1}% | 200-DMA: {:5.1}% | VolMgr: {:5.1}% | TS1 v1.0: {:5.1}%",
            window_max_dd(&bh_net, &rows, s, e) * 100.0,
            window_max_dd(&ma_net, &rows, s, e) * 100.0,
            window_max_dd(&vol_net, &rows, s, e) * 100.0,
            window_max_dd(&v1_net, &rows, s, e) * 100.0,
        );
    }

    println!("\n=== Latest Live Reading ({latest_date}) ===");
    println!(
        "  TS1 v1.0 Next-Session Exposure: {:.0}% | Traffic Light: {} (F = {:.2}, P_danger = {:.1}%, 200d-trend = {}, S&P-Bond corr60 = {:+.2}{})",
        next_v1_exp * 100.0,
        latest.regime.label(),
        latest.score,
        latest.p_danger * 100.0,
        if latest.slope200_down { "DOWN" } else { "UP" },
        latest.sb_corr60,
        if latest.hedge_broken { " HEDGE-BROKEN!" } else { "" },
    );
    println!(
        "  Factors: Vol Z={:+.2} | Corr Z={:+.2} | Drop Z={:+.2} | Panic(VIX) Z={:+.2}",
        latest.z_vol, latest.z_corr, latest.z_dd, latest.z_vix
    );

    println!("\n=== Multi-Core Monte Carlo ({n_sims} paths, {horizon}-day horizon, lambda={lambda_stress:.2}) ===");
    println!("  Model                | VaR 95% | VaR 99% | CVaR 99% | Speed");
    println!("  ---------------------+---------+---------+----------+----------------");
    println!("  A) Gaussian          |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", ra.var95 * 100.0, ra.var99 * 100.0, ra.cvar99 * 100.0, ra.sims_per_sec);
    println!("  B) Block Bootstrap   |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", rb.var95 * 100.0, rb.var99 * 100.0, rb.cvar99 * 100.0, rb.sims_per_sec);
    println!("  D) Hybrid (TS1 Core) |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", rd.var95 * 100.0, rd.var99 * 100.0, rd.cvar99 * 100.0, rd.sims_per_sec);

    print!("\n  Worst 1% day avg hit by asset: ");
    for k in 0..N_ASSETS {
        print!("{} {:+.2}%{}", ASSET_NAMES[k], contrib[k] * 100.0, if k + 1 < N_ASSETS { " | " } else { "" });
    }
    println!();

    if let Some(ledger_path) = parse_flag_str(&args, "--log-live") {
        let label = parse_flag_str(&args, "--label").unwrap_or("custom");
        let exps = LiveExposures {
            champion_v1: next_v1_exp,
            challenger_volmgr: next_volm_exp,
            challenger_dma200: next_dma_exp,
        };
        append_live_ledger(ledger_path, latest_date, label, &weights, latest, exps, rd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monte_carlo::cholesky;
    use crate::regimes::bayes_thermostat;
    use crate::strategies::{fit_l2_logreg, sigmoid};

    #[test]
    fn champion_vs_challenger_verdict_requires_min_days_and_margin() {
        use crate::ledger::promotion_verdict;
        assert!(promotion_verdict(15, 0.50, 1.40, 1.20).starts_with("HOLD CHAMPION"));
        assert!(promotion_verdict(60, 0.90, 0.95, 0.85).starts_with("KEEP CHAMPION"));
        assert!(promotion_verdict(60, 0.80, 0.95, 0.85).starts_with("PROMOTE VolMgr"));
        assert!(promotion_verdict(60, 0.80, 0.85, 0.95).starts_with("PROMOTE 200-DMA"));
    }

    #[test]
    fn hybrid_captures_fatter_tails_than_gaussian_and_bootstrap() {
        let rows = load_market_csv("data/market_2000_2026.csv");
        let rets = build_returns(&rows);
        let weights = [0.35, 0.25, 0.20, 0.15, 0.05];
        let ga = simulate_multicore(SimModel::Gaussian, &rets, &weights, 80_000, 10, 0.15, 4);
        let bs = simulate_multicore(SimModel::Bootstrap, &rets, &weights, 80_000, 10, 0.15, 4);
        let hy = simulate_multicore(SimModel::Hybrid, &rets, &weights, 80_000, 10, 0.15, 4);
        assert!(hy.cvar99 > ga.cvar99 && hy.cvar99 > bs.cvar99);
    }

    #[test]
    fn l2_logreg_separates_synthetic_crash_signal() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..100 {
            if i % 5 == 0 {
                xs.push([2.5, 1.5, 2.0, 2.0, 1.0, 1.0]);
                ys.push(1.0);
            } else {
                xs.push([-0.5, -0.2, 0.0, -0.4, 0.0, 0.0]);
                ys.push(0.0);
            }
        }
        let (w, b) = fit_l2_logreg(&xs, &ys, 0.05);
        let p_crash = sigmoid(b + w[0] * 2.5 + w[1] * 1.5 + w[2] * 2.0 + w[3] * 2.0 + w[4] + w[5]);
        let p_calm = sigmoid(b + w[0] * -0.5 + w[1] * -0.2 + w[3] * -0.4);
        assert!(p_crash > 0.85 && p_calm < 0.15);
    }

    #[test]
    fn bayes_thermostat_deadband_prevents_flicker() {
        let r = bayes_thermostat(Regime::Calm, 0.48);
        assert!(r == Regime::Calm);
        let r = bayes_thermostat(r, 0.55);
        assert!(r == Regime::Fragile);
        assert!(bayes_thermostat(r, 0.40) == Regime::Fragile);
        let r = bayes_thermostat(r, 0.80);
        assert!(r == Regime::Crisis);
        assert!(bayes_thermostat(r, 0.50) == Regime::Crisis);
        let r = bayes_thermostat(r, 0.40);
        assert!(r == Regime::Fragile);
        assert!(bayes_thermostat(r, 0.20) == Regime::Calm);
    }

    #[test]
    fn fee_deduction_tracks_switches_and_turnover() {
        let raw = [0.01, -0.02, 0.01, 0.02];
        let exp = [1.0, 0.5, 0.5, 1.0];
        let (net, sw, turn) = apply_fees(&raw, &exp, 0.001);
        assert_eq!(sw, 2);
        assert!((turn - 1.0).abs() < 1e-12);
        assert!((net[1] - (-0.01 - 0.0005)).abs() < 1e-12);
    }

    #[test]
    fn cholesky_reconstructs_covariance() {
        let m = [
            [4.0, 2.0, 0.0, 0.0, 0.0],
            [2.0, 5.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 3.0, 0.5, 0.0],
            [0.0, 0.0, 0.5, 2.0, 0.2],
            [0.0, 0.0, 0.0, 0.2, 1.5],
        ];
        let l = cholesky(&m);
        for i in 0..N_ASSETS {
            for j in 0..N_ASSETS {
                let mut sum = 0.0;
                for k in 0..N_ASSETS {
                    sum += l[i][k] * l[j][k];
                }
                assert!((sum - m[i][j]).abs() < 1e-9);
            }
        }
    }
}
