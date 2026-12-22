use crate::data::{MarketRow, mean_std};
use crate::regimes::{Regime, RegimePoint, bayes_thermostat};

pub const N_FEATS: usize = 6;
pub const FEAT_NAMES: [&str; N_FEATS] = ["VolZ", "CorrZ", "DropZ", "VixZ", "Trend200", "HedgeBrk"];

#[derive(Clone, Copy)]
pub struct Perf {
    pub ann_ret: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub calmar: f64,
    pub max_dd: f64,
}

pub fn eval_perf(daily_r: &[f64]) -> Perf {
    let mut eq = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    let mut down_sq = 0.0_f64;
    for &r in daily_r {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = (peak - eq) / peak;
        if dd > max_dd {
            max_dd = dd;
        }
        if r < 0.0 {
            down_sq += r * r;
        }
    }
    let n = daily_r.len().max(1) as f64;
    let years = n / 252.0;
    let ann_ret = eq.powf(1.0 / years.max(0.01)) - 1.0;
    let (m, sd) = mean_std(daily_r);
    let ann_vol = sd * (252.0_f64).sqrt();
    let down_dev = (down_sq / n).sqrt() * (252.0_f64).sqrt();
    let sharpe = if ann_vol > 1e-9 { (m * 252.0) / ann_vol } else { 0.0 };
    let sortino = if down_dev > 1e-9 { (m * 252.0) / down_dev } else { 0.0 };
    let calmar = if max_dd > 1e-9 { ann_ret / max_dd } else { 0.0 };
    Perf { ann_ret, ann_vol, sharpe, sortino, calmar, max_dd }
}

pub fn window_max_dd(daily_r: &[f64], rows: &[MarketRow], start_date: &str, end_date: &str) -> f64 {
    let mut eq = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    for (i, &r) in daily_r.iter().enumerate() {
        let d = rows[i + 1].date.as_str();
        if d >= start_date && d <= end_date {
            eq *= 1.0 + r;
            if eq > peak {
                peak = eq;
            }
            let dd = (peak - eq) / peak;
            if dd > max_dd {
                max_dd = dd;
            }
        }
    }
    max_dd
}

pub fn apply_fees(raw_r: &[f64], exposures: &[f64], fee_rate: f64) -> (Vec<f64>, usize, f64) {
    let mut net = Vec::with_capacity(raw_r.len());
    let mut prev = 1.0_f64;
    let mut switches = 0usize;
    let mut total_turn = 0.0_f64;
    for (&r, &exp) in raw_r.iter().zip(exposures.iter()) {
        let delta = (exp - prev).abs();
        if delta > 1e-9 {
            switches += 1;
            total_turn += delta;
        }
        net.push(r * exp - delta * fee_rate);
        prev = exp;
    }
    (net, switches, total_turn)
}

pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

fn extract_features(pt: &RegimePoint) -> [f64; N_FEATS] {
    [
        pt.z_vol,
        pt.z_corr,
        pt.z_dd,
        pt.z_vix,
        if pt.slope200_down { 1.0 } else { 0.0 },
        if pt.hedge_broken { 1.0 } else { 0.0 },
    ]
}

/// Pure-Rust balanced L2-regularized Logistic Regression (zero external crates).
pub fn fit_l2_logreg(xs: &[[f64; N_FEATS]], ys: &[f64], l2: f64) -> ([f64; N_FEATS], f64) {
    let mut w = [0.0; N_FEATS];
    let mut b = 0.0_f64;
    if xs.is_empty() {
        return (w, b);
    }
    let n = xs.len() as f64;
    let pos = ys.iter().filter(|&&y| y > 0.5).count() as f64;
    let neg = (n - pos).max(1.0);
    if pos < 5.0 {
        return (w, b);
    }
    let w_pos = n / (2.0 * pos);
    let w_neg = n / (2.0 * neg);
    let lr = 0.15;

    for _ in 0..100 {
        let mut gw = [0.0; N_FEATS];
        let mut gb = 0.0;
        for (x, &y) in xs.iter().zip(ys.iter()) {
            let mut z = b;
            for j in 0..N_FEATS {
                z += w[j] * x[j];
            }
            let p = sigmoid(z);
            let sw = if y > 0.5 { w_pos } else { w_neg };
            let err = sw * (p - y);
            gb += err;
            for j in 0..N_FEATS {
                gw[j] += err * x[j];
            }
        }
        b -= lr * (gb / n);
        for j in 0..N_FEATS {
            w[j] -= lr * (gw[j] / n + l2 * w[j]);
        }
    }
    (w, b)
}

/// Purged walk-forward L2 Logistic Regression (López de Prado 20-day label purge).
pub fn run_purged_logreg(regimes: &[RegimePoint], eq_hist: &[f64]) -> (Vec<f64>, [f64; N_FEATS], f64) {
    const HORIZON: usize = 20;
    let n = regimes.len();
    let feats: Vec<[f64; N_FEATS]> = regimes.iter().map(extract_features).collect();

    let mut labels = vec![0.0; n];
    let sqrt_h = (HORIZON as f64).sqrt();
    for k in 0..n {
        if k + HORIZON >= eq_hist.len() {
            continue;
        }
        let eq_start = eq_hist[k + 1];
        let mut min_fwd = eq_start;
        for &val in &eq_hist[(k + 2)..=(k + 1 + HORIZON).min(eq_hist.len() - 1)] {
            if val < min_fwd {
                min_fwd = val;
            }
        }
        let fwd_dd = (min_fwd / eq_start.max(1e-9)) - 1.0;
        if fwd_dd < -1.75 * sqrt_h * regimes[k].sigma_base {
            labels[k] = 1.0;
        }
    }

    let mut exp_vec = Vec::with_capacity(n);
    let mut w = [0.0; N_FEATS];
    let mut b = 0.0;
    let mut trained = false;
    let mut active_reg = Regime::Calm;

    for t in 0..n {
        if t < 252 {
            exp_vec.push(1.0);
            continue;
        }
        if !trained || (t - 252).is_multiple_of(63) {
            let max_k = t.saturating_sub(HORIZON + 1);
            if max_k > 60 {
                let (nw, nb) = fit_l2_logreg(&feats[20..=max_k], &labels[20..=max_k], 0.05);
                w = nw;
                b = nb;
                trained = true;
            }
        }
        let x = &feats[t - 1];
        let mut z = b;
        for j in 0..N_FEATS {
            z += w[j] * x[j];
        }
        active_reg = bayes_thermostat(active_reg, sigmoid(z));
        exp_vec.push(active_reg.exposure());
    }
    (exp_vec, w, b)
}

pub fn next_vol_managed_exposure(latest: &RegimePoint, prev_exp: f64) -> f64 {
    let target = (latest.sigma_base / latest.ewma_vol.max(1e-4)).clamp(0.20, 1.0);
    if (target - prev_exp).abs() >= 0.15 {
        target
    } else {
        prev_exp
    }
}

pub fn next_dma200_exposure(eq_hist: &[f64]) -> f64 {
    if eq_hist.len() >= 200 {
        let last = *eq_hist.last().unwrap();
        let sma = eq_hist[(eq_hist.len() - 200)..].iter().sum::<f64>() / 200.0;
        if last >= sma { 1.0 } else { 0.25 }
    } else {
        1.0
    }
}

/// Moreira & Muir (2017) Volatility-Managed sizing (no leverage, 15% deadband).
pub fn run_vol_managed(regimes: &[RegimePoint]) -> Vec<f64> {
    let mut out = Vec::with_capacity(regimes.len());
    let mut cur_exp = 1.0_f64;
    for t in 0..regimes.len() {
        if t < 25 {
            out.push(1.0);
            continue;
        }
        cur_exp = next_vol_managed_exposure(&regimes[t - 1], cur_exp);
        out.push(cur_exp);
    }
    out
}

pub fn next_ts1_v1_exposure(latest: &RegimePoint, prev_exp: f64) -> f64 {
    // RiskMetrics EWMA inverse-vol sizing + continuous Trend200 & VIX panic brakes + 15% fee deadband.
    let base_exp = (latest.sigma_base / latest.ewma_vol.max(1e-4)).clamp(0.20, 1.0);
    let trend_brake = if latest.slope200_down { 0.65 } else { 1.0 };
    let vix_brake = if latest.z_vix > 1.0 {
        1.0 / (1.0 + 0.35 * (latest.z_vix - 1.0))
    } else {
        1.0
    };
    let target = (base_exp * trend_brake * vix_brake).clamp(0.20, 1.0);
    if (target - prev_exp).abs() >= 0.15 {
        target
    } else {
        prev_exp
    }
}

/// Test Subject 1 v1.0: Moreira-Muir VolMgr + continuous Trend200 & VIX Brake.
pub fn run_ts1_v1(regimes: &[RegimePoint]) -> Vec<f64> {
    let mut out = Vec::with_capacity(regimes.len());
    let mut cur_exp = 1.0_f64;
    for t in 0..regimes.len() {
        if t < 25 {
            out.push(1.0);
            continue;
        }
        cur_exp = next_ts1_v1_exposure(&regimes[t - 1], cur_exp);
        out.push(cur_exp);
    }
    out
}
