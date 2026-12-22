use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const N_ASSETS: usize = 5; // [sp500, nifty50, bond10y_proxy, gold, dxy]
const ASSET_NAMES: [&str; N_ASSETS] = ["S&P 500", "Nifty 50", "10Y Bond*", "Gold", "USD (DXY)"];

#[derive(Clone)]
struct MarketRow {
    date: String,
    sp500: f64,
    nifty50: f64,
    vix: f64,
    us10y: f64,
    gold: f64,
    dxy: f64,
}

#[derive(Clone, Copy)]
struct ReturnDay {
    r: [f64; N_ASSETS],
    vix: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Regime {
    Calm,
    Fragile,
    Crisis,
}

impl Regime {
    fn label(self) -> &'static str {
        match self {
            Regime::Calm => "CALM",
            Regime::Fragile => "FRAGILE",
            Regime::Crisis => "CRISIS",
        }
    }

    fn exposure(self) -> f64 {
        match self {
            Regime::Calm => 1.0,
            Regime::Fragile => 0.50,
            Regime::Crisis => 0.20,
        }
    }
}

/// Deterministic, fast xorshift64* RNG (zero external crates).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f64 {
        // Strictly in (0, 1) to avoid ln(0).
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Chi-square(df) via sum of squared normals (exact for integer df).
    fn chi2(&mut self, df: usize) -> f64 {
        let mut s = 0.0;
        for _ in 0..df {
            let z = self.normal();
            s += z * z;
        }
        s.max(1e-9)
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn load_market_csv(path: &str) -> Vec<MarketRow> {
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

fn build_returns(rows: &[MarketRow]) -> Vec<ReturnDay> {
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

fn dot(w: &[f64; N_ASSETS], r: &[f64; N_ASSETS]) -> f64 {
    let mut s = 0.0;
    for i in 0..N_ASSETS {
        s += w[i] * r[i];
    }
    s
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    if n < 2.0 {
        return (vals.first().copied().unwrap_or(0.0), 1e-9);
    }
    let m = vals.iter().sum::<f64>() / n;
    let v = vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    (m, v.sqrt().max(1e-9))
}

fn zscore_against_past(value: f64, past: &[f64]) -> f64 {
    if past.len() < 20 {
        return 0.0;
    }
    let (m, sd) = mean_std(past);
    ((value - m) / sd).clamp(-4.0, 5.0)
}

fn avg_pairwise_corr(rets: &[ReturnDay], end_inclusive: usize, window: usize) -> f64 {
    let start = end_inclusive + 1 - window;
    let mut means = [0.0; N_ASSETS];
    let mut stds = [0.0; N_ASSETS];
    let n = window as f64;

    for row in &rets[start..=end_inclusive] {
        for i in 0..N_ASSETS {
            means[i] += row.r[i] / n;
        }
    }
    for row in &rets[start..=end_inclusive] {
        for i in 0..N_ASSETS {
            let d = row.r[i] - means[i];
            stds[i] += d * d;
        }
    }
    for s in &mut stds {
        *s = (*s / (n - 1.0)).sqrt().max(1e-9);
    }

    // Average ABSOLUTE cross-asset correlation (panic makes diversified assets move in lockstep).
    let mut sum_abs = 0.0;
    let mut pairs = 0.0;
    for i in 0..N_ASSETS {
        for j in (i + 1)..N_ASSETS {
            let mut cov = 0.0;
            for row in &rets[start..=end_inclusive] {
                cov += (row.r[i] - means[i]) * (row.r[j] - means[j]);
            }
            cov /= n - 1.0;
            let rho = (cov / (stds[i] * stds[j])).clamp(-1.0, 1.0);
            sum_abs += rho.abs();
            pairs += 1.0;
        }
    }
    sum_abs / pairs
}

fn stock_bond_corr_and_break(rets: &[ReturnDay], end_inclusive: usize, window: usize) -> (f64, bool) {
    if end_inclusive + 1 < window {
        return (0.0, false);
    }
    let start = end_inclusive + 1 - window;
    let slice = &rets[start..=end_inclusive];
    let n = window as f64;
    let mut m_sp = 0.0;
    let mut m_bd = 0.0;
    let mut cum_sp = 1.0;
    let mut cum_bd = 1.0;
    for day in slice {
        m_sp += day.r[0] / n;
        m_bd += day.r[2] / n;
        cum_sp *= 1.0 + day.r[0];
        cum_bd *= 1.0 + day.r[2];
    }
    let (mut cov, mut v_sp, mut v_bd) = (0.0, 0.0, 0.0);
    for day in slice {
        let ds = day.r[0] - m_sp;
        let db = day.r[2] - m_bd;
        cov += ds * db;
        v_sp += ds * ds;
        v_bd += db * db;
    }
    let denom = (v_sp * v_bd).sqrt().max(1e-12);
    let rho = (cov / denom).clamp(-1.0, 1.0);
    // Hedge is broken ONLY when stocks & bonds move together (rho > 0.15) AND both are falling!
    let broken = rho > 0.15 && cum_sp < 1.0 && cum_bd < 1.0;
    (rho, broken)
}

struct RegimePoint {
    score: f64,
    z_vol: f64,
    z_corr: f64,
    z_dd: f64,
    z_vix: f64,
    vol20: f64,
    sigma_base: f64,
    p_danger: f64,
    slope200_down: bool,
    sb_corr60: f64,
    hedge_broken: bool,
    regime: Regime,
}

/// Smooth Bayes-Only Schmitt-Trigger Thermostat (Hysteresis):
/// Uses wide upper/lower probability bands on smooth `p_danger` instead of a rigid N-day lock.
/// - Kills 1-day raw-score flicker trades AND avoids trapping the portfolio in cash during bounces.
fn bayes_thermostat(active: Regime, p_danger: f64) -> Regime {
    match active {
        Regime::Calm => {
            if p_danger >= 0.75 {
                Regime::Crisis
            } else if p_danger >= 0.50 {
                Regime::Fragile
            } else {
                Regime::Calm
            }
        }
        Regime::Fragile => {
            if p_danger >= 0.75 {
                Regime::Crisis
            } else if p_danger <= 0.25 {
                Regime::Calm
            } else {
                Regime::Fragile
            }
        }
        Regime::Crisis => {
            if p_danger <= 0.25 {
                Regime::Calm
            } else if p_danger <= 0.45 {
                Regime::Fragile
            } else {
                Regime::Crisis
            }
        }
    }
}

/// Strictly causal (zero-lookahead) 4-check equally-weighted Fragility Detector.
fn compute_regimes(rets: &[ReturnDay], weights: &[f64; N_ASSETS]) -> Vec<RegimePoint> {
    let n = rets.len();
    let mut port_r = Vec::with_capacity(n);
    let mut eq_idx = Vec::with_capacity(n + 1);
    eq_idx.push(1.0);
    for day in rets {
        let pr = dot(weights, &day.r);
        port_r.push(pr);
        eq_idx.push(eq_idx.last().copied().unwrap() * (1.0 + pr));
    }

    let mut vol_hist = Vec::with_capacity(n);
    let mut corr_hist = Vec::with_capacity(n);
    let mut dd_hist = Vec::with_capacity(n);
    let mut vix_hist = Vec::with_capacity(n);
    let mut sma200_hist = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n);

    // JEE Bayes' Theorem (2-State Hamilton Filter): P(Danger | data up to t).
    // Sticky transition matrix prevents the "boiling frog" reset during slow 2008/2022 crashes.
    let mut p_danger = 0.05_f64;
    let stay_danger = 0.97_f64; // P(Danger_t | Danger_{t-1})
    let calm_to_danger = 0.02_f64; // P(Danger_t | Calm_{t-1})
    let mut active_regime = Regime::Calm;

    for t in 0..n {
        // Strictly causal 200-day simple moving average of portfolio equity through day t.
        let eq_len = t + 2; // eq_idx[0..=t+1]
        let sma200 = if eq_len >= 200 {
            eq_idx[(eq_len - 200)..eq_len].iter().sum::<f64>() / 200.0
        } else {
            eq_idx[..eq_len].iter().sum::<f64>() / (eq_len as f64)
        };
        // 200-day trend slope: is today's 200-DMA lower than 20 trading days ago (and price below it)?
        let slope200_down = if sma200_hist.len() >= 20 && t >= 200 {
            let prev_sma = sma200_hist[sma200_hist.len() - 20];
            sma200 < prev_sma || eq_idx[t + 1] < sma200
        } else {
            false
        };
        sma200_hist.push(sma200);

        if t < 20 {
            vix_hist.push(rets[t].vix);
            out.push(RegimePoint {
                score: 0.0,
                z_vol: 0.0,
                z_corr: 0.0,
                z_dd: 0.0,
                z_vix: 0.0,
                vol20: 0.01,
                sigma_base: 0.01,
                p_danger,
                slope200_down,
                sb_corr60: 0.0,
                hedge_broken: false,
                regime: Regime::Calm,
            });
            continue;
        }

        // 1. Nervousness: 20-day realized portfolio volatility.
        let (_, vol20) = mean_std(&port_r[(t + 1 - 20)..=t]);
        // 2. Everything falling together: 20-day avg |pairwise correlation|.
        let corr20 = avg_pairwise_corr(rets, t, 20);
        // 3. Speed of the drop: current drawdown depth from rolling 63-day peak.
        let peak_start = (t + 1).saturating_sub(63);
        let mut peak = 0.0_f64;
        for &val in &eq_idx[peak_start..=(t + 1)] {
            if val > peak {
                peak = val;
            }
        }
        let dd_mag = ((peak - eq_idx[t + 1]) / peak.max(1e-9)).max(0.0);
        // 4. Crowd panic: current VIX level.
        let vix_now = rets[t].vix;

        // Score strictly against PAST window (up to 252 days BEFORE t).
        fn look(hist: &[f64]) -> &[f64] {
            let start = hist.len().saturating_sub(252);
            &hist[start..]
        }

        let z_vol = zscore_against_past(vol20, look(&vol_hist));
        let z_corr = zscore_against_past(corr20, look(&corr_hist));
        let z_dd = zscore_against_past(dd_mag, look(&dd_hist));
        let z_vix = zscore_against_past(vix_now, look(&vix_hist));

        // Equal weights (Phase 1 locked decision).
        let score = 0.25 * (z_vol + z_corr + z_dd + z_vix);

        // --- Step 1 (Law of Total Probability): Sticky Prior ---
        let prior_d = stay_danger * p_danger + calm_to_danger * (1.0 - p_danger);
        let prior_c = 1.0 - prior_d;

        // --- Step 2 (Bayes' Theorem): Scale-free daily shock + 200d trend + hedge-break ---
        // Scale Calm vs Danger volatility from THIS portfolio's own past MEDIAN daily vol
        // (strictly causal, zero hardcoded 0.6%/1.6% magic numbers).
        let sigma_base = if vol_hist.len() >= 20 {
            let mut sorted = vol_hist.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            sorted[sorted.len() / 2].max(1e-4)
        } else {
            vol20.max(1e-4)
        };
        let sigma_calm = 0.85 * sigma_base;
        let sigma_danger = 2.10 * sigma_base;
        let mu_calm = 0.05 * sigma_base;
        let mu_danger = -0.15 * sigma_base;

        let r_t = port_r[t];
        let gauss_pdf = |x: f64, mu: f64, sigma: f64| -> f64 {
            let z = (x - mu) / sigma;
            (-0.5 * z * z).exp() / (sigma * std::f64::consts::TAU.sqrt())
        };
        let (trend_lik_d, trend_lik_c) = if t < 200 {
            (1.0, 1.0)
        } else if slope200_down {
            (0.58, 0.42)
        } else {
            (0.42, 0.58)
        };
        let (sb_corr60, hedge_broken) = stock_bond_corr_and_break(rets, t, 60);
        let (hedge_lik_d, hedge_lik_c) = if hedge_broken {
            (0.65, 0.35)
        } else {
            (1.0, 1.0)
        };
        let lik_calm = gauss_pdf(r_t, mu_calm, sigma_calm) * trend_lik_c * hedge_lik_c;
        let lik_danger = gauss_pdf(r_t, mu_danger, sigma_danger) * trend_lik_d * hedge_lik_d;
        let num = lik_danger * prior_d;
        let den = (num + lik_calm * prior_c).max(1e-30);
        p_danger = (num / den).clamp(0.001, 0.999);

        // Drive the traffic light purely from smooth Bayes P(Danger) with wide band hysteresis.
        active_regime = bayes_thermostat(active_regime, p_danger);
        let regime = active_regime;

        vol_hist.push(vol20);
        corr_hist.push(corr20);
        dd_hist.push(dd_mag);
        vix_hist.push(vix_now);

        out.push(RegimePoint {
            score,
            z_vol,
            z_corr,
            z_dd,
            z_vix,
            vol20,
            sigma_base,
            p_danger,
            slope200_down,
            sb_corr60,
            hedge_broken,
            regime,
        });
    }
    out
}

#[derive(Clone, Copy)]
struct Perf {
    ann_ret: f64,
    ann_vol: f64,
    sharpe: f64,
    max_dd: f64,
}

fn eval_perf(daily_r: &[f64]) -> Perf {
    let mut eq = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    for &r in daily_r {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = (peak - eq) / peak;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    let years = (daily_r.len() as f64) / 252.0;
    let ann_ret = eq.powf(1.0 / years.max(0.01)) - 1.0;
    let (m, sd) = mean_std(daily_r);
    let ann_vol = sd * (252.0_f64).sqrt();
    let sharpe = if ann_vol > 1e-9 { (m * 252.0) / ann_vol } else { 0.0 };
    Perf {
        ann_ret,
        ann_vol,
        sharpe,
        max_dd,
    }
}

fn window_max_dd(daily_r: &[f64], rows: &[MarketRow], start_date: &str, end_date: &str) -> f64 {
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

fn mean_and_cov(rets: &[ReturnDay]) -> ([f64; N_ASSETS], [[f64; N_ASSETS]; N_ASSETS]) {
    let n = rets.len() as f64;
    let mut mu = [0.0; N_ASSETS];
    let mut cov = [[0.0; N_ASSETS]; N_ASSETS];
    for day in rets {
        for i in 0..N_ASSETS {
            mu[i] += day.r[i] / n;
        }
    }
    for day in rets {
        for i in 0..N_ASSETS {
            for j in 0..N_ASSETS {
                cov[i][j] += (day.r[i] - mu[i]) * (day.r[j] - mu[j]);
            }
        }
    }
    for row in &mut cov {
        for x in row {
            *x /= (n - 1.0).max(1.0);
        }
    }
    (mu, cov)
}

fn cholesky(a: &[[f64; N_ASSETS]; N_ASSETS]) -> [[f64; N_ASSETS]; N_ASSETS] {
    let mut l = [[0.0; N_ASSETS]; N_ASSETS];
    for i in 0..N_ASSETS {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = sum.max(1e-12).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    l
}

/// Force correlation toward 1.0 (diversification dies during stress), preserving asset vols.
fn stress_cov(base: &[[f64; N_ASSETS]; N_ASSETS], lambda: f64) -> [[f64; N_ASSETS]; N_ASSETS] {
    let mut out = [[0.0; N_ASSETS]; N_ASSETS];
    let mut vol = [0.0; N_ASSETS];
    for i in 0..N_ASSETS {
        vol[i] = base[i][i].max(1e-12).sqrt();
    }
    for i in 0..N_ASSETS {
        for j in 0..N_ASSETS {
            if i == j {
                out[i][j] = base[i][j];
            } else {
                let rho = (base[i][j] / (vol[i] * vol[j])).clamp(-1.0, 1.0);
                // Panic blend toward +1.0 for risky/correlated shock.
                let rho_stress = (1.0 - lambda) * rho + lambda * 0.90;
                out[i][j] = rho_stress * vol[i] * vol[j];
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum SimModel {
    Gaussian,
    Bootstrap,
    Hybrid,
}

#[derive(Clone, Copy)]
struct RiskSummary {
    var95: f64,
    var99: f64,
    cvar99: f64,
    sims_per_sec: f64,
}

fn simulate_multicore(
    model: SimModel,
    rets: &[ReturnDay],
    weights: &[f64; N_ASSETS],
    n_sims: usize,
    horizon: usize,
    lambda_stress: f64,
    n_threads: usize,
) -> RiskSummary {
    let (mu, cov) = mean_and_cov(rets);
    let l_gauss = cholesky(&cov);
    let l_stress = cholesky(&stress_cov(&cov, lambda_stress));

    let chunk = n_sims.div_ceil(n_threads);
    let start = Instant::now();
    let mut losses = Vec::with_capacity(n_sims);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let count = chunk.min(n_sims.saturating_sub(tid * chunk));
            if count == 0 {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut rng = Rng::new(0xA11A_D11E_u64 ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut local = Vec::with_capacity(count);
                let block_len = 5usize;
                let max_start = rets.len().saturating_sub(horizon + block_len);

                for _ in 0..count {
                    let mut cum = 1.0_f64;
                    match model {
                        SimModel::Gaussian => {
                            for _ in 0..horizon {
                                let mut z = [0.0; N_ASSETS];
                                for zi in &mut z {
                                    *zi = rng.normal();
                                }
                                let mut day_r = mu;
                                for i in 0..N_ASSETS {
                                    for j in 0..=i {
                                        day_r[i] += l_gauss[i][j] * z[j];
                                    }
                                }
                                cum *= 1.0 + dot(weights, &day_r);
                            }
                        }
                        SimModel::Bootstrap => {
                            let mut d = 0usize;
                            while d < horizon {
                                let pos = rng.index(max_start.max(1));
                                for k in 0..block_len {
                                    if d >= horizon {
                                        break;
                                    }
                                    cum *= 1.0 + dot(weights, &rets[pos + k].r);
                                    d += 1;
                                }
                            }
                        }
                        SimModel::Hybrid => {
                            // True mixture distribution (NOT linear averaging, which cancels real crashes):
                            // With probability (1 - lambda_stress), keep the FULL real historical day.
                            // With probability lambda_stress, switch to a FULL stressed Student-t shock day.
                            let mut d = 0usize;
                            while d < horizon {
                                let pos = rng.index(max_start.max(1));
                                for k in 0..block_len {
                                    if d >= horizon {
                                        break;
                                    }
                                    if rng.uniform() < lambda_stress {
                                        let scale = (4.0 / rng.chi2(4)).sqrt().min(4.5);
                                        let mut z = [0.0; N_ASSETS];
                                        for zi in &mut z {
                                            *zi = rng.normal() * scale;
                                        }
                                        let mut tail_r = mu;
                                        for i in 0..N_ASSETS {
                                            for j in 0..=i {
                                                tail_r[i] += l_stress[i][j] * z[j];
                                            }
                                        }
                                        cum *= 1.0 + dot(weights, &tail_r);
                                    } else {
                                        cum *= 1.0 + dot(weights, &rets[pos + k].r);
                                    }
                                    d += 1;
                                }
                            }
                        }
                    }
                    // Loss is positive when portfolio drops.
                    local.push(1.0 - cum);
                }
                local
            }));
        }
        for h in handles {
            losses.extend(h.join().expect("worker thread panicked"));
        }
    });

    let elapsed = start.elapsed().as_secs_f64().max(1e-9);
    losses.sort_by(|a, b| a.total_cmp(b));
    let n = losses.len();
    let idx95 = ((n - 1) as f64 * 0.95).round() as usize;
    let idx99 = ((n - 1) as f64 * 0.99).round() as usize;
    let tail = &losses[idx99..];
    let cvar99 = tail.iter().sum::<f64>() / (tail.len().max(1) as f64);

    RiskSummary {
        var95: losses[idx95],
        var99: losses[idx99],
        cvar99,
        sims_per_sec: (n as f64) / elapsed,
    }
}

fn parse_weights(args: &[String]) -> [f64; N_ASSETS] {
    let default = [0.35, 0.25, 0.20, 0.15, 0.05];
    let mut i = 1;
    while i + 1 < args.len() {
        if args[i] == "--weights" {
            let parts: Vec<f64> = args[i + 1]
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .collect();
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
        i += 1;
    }
    default
}

const N_FEATS: usize = 6;
const FEAT_NAMES: [&str; N_FEATS] = ["VolZ", "CorrZ", "DropZ", "VixZ", "Trend200", "HedgeBrk"];

fn sigmoid(z: f64) -> f64 {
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
fn fit_l2_logreg(xs: &[[f64; N_FEATS]], ys: &[f64], l2: f64) -> ([f64; N_FEATS], f64) {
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

/// Strictly purged walk-forward L2 Logistic Regression (López de Prado 20-day purge).
/// Predicts exposure for day t using ONLY data up to t-1 and labels whose 20-day outcome
/// finished on or before t-1 (ZERO lookahead leakage).
fn run_purged_logreg(regimes: &[RegimePoint], eq_hist: &[f64]) -> (Vec<f64>, [f64; N_FEATS], f64) {
    const HORIZON: usize = 20;
    let n = regimes.len();
    let feats: Vec<[f64; N_FEATS]> = regimes.iter().map(extract_features).collect();

    // Precompute 20-day forward crash labels for each day k (ONLY read once k + HORIZON <= t - 1!).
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
        let thresh = -1.75 * sqrt_h * regimes[k].sigma_base;
        if fwd_dd < thresh {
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
        // Quarterly refit (every 63 trading days), strictly purging the last HORIZON days!
        if !trained || (t - 252).is_multiple_of(63) {
            let max_k = t.saturating_sub(HORIZON + 1); // k + HORIZON <= t - 1 strictly!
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
        let p_crash = sigmoid(z);
        active_reg = bayes_thermostat(active_reg, p_crash);
        exp_vec.push(active_reg.exposure());
    }
    (exp_vec, w, b)
}

/// Moreira & Muir (2017) Volatility-Managed sizing (no leverage, 15% deadband to cut fees).
fn run_vol_managed(regimes: &[RegimePoint]) -> Vec<f64> {
    let mut out = Vec::with_capacity(regimes.len());
    let mut cur_exp = 1.0_f64;
    for t in 0..regimes.len() {
        if t < 25 {
            out.push(1.0);
            continue;
        }
        let prev = &regimes[t - 1];
        let target = (prev.sigma_base / prev.vol20.max(1e-4)).clamp(0.20, 1.0);
        if (target - cur_exp).abs() >= 0.15 {
            cur_exp = target;
        }
        out.push(cur_exp);
    }
    out
}

/// Test Subject 1 v1.0: Moreira-Muir VolMgr + continuous Trend200 & VIX Brake.
/// Uses ONLY the 3 real signals independently validated by purged walk-forward ML
/// (Vol, VIX, Trend200), with a 15% turnover deadband to crush broker fees.
fn run_ts1_v1(regimes: &[RegimePoint]) -> Vec<f64> {
    let mut out = Vec::with_capacity(regimes.len());
    let mut cur_exp = 1.0_f64;
    for t in 0..regimes.len() {
        if t < 25 {
            out.push(1.0);
            continue;
        }
        let prev = &regimes[t - 1];
        let base_exp = (prev.sigma_base / prev.vol20.max(1e-4)).clamp(0.20, 1.0);
        let trend_brake = if prev.slope200_down { 0.65 } else { 1.0 };
        let vix_brake = if prev.z_vix > 1.0 {
            1.0 / (1.0 + 0.35 * (prev.z_vix - 1.0))
        } else {
            1.0
        };
        let target = (base_exp * trend_brake * vix_brake).clamp(0.20, 1.0);
        if (target - cur_exp).abs() >= 0.15 {
            cur_exp = target;
        }
        out.push(cur_exp);
    }
    out
}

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

fn next_ts1_v1_exposure(latest: &RegimePoint, prev_exp: f64) -> f64 {
    let base_exp = (latest.sigma_base / latest.vol20.max(1e-4)).clamp(0.20, 1.0);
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

fn append_live_ledger(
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

fn parse_fee_bps(args: &[String]) -> f64 {
    let mut i = 1;
    while i + 1 < args.len() {
        if args[i] == "--fee-bps"
            && let Ok(v) = args[i + 1].parse::<f64>()
            && v >= 0.0
        {
            return v;
        }
        i += 1;
    }
    10.0 // default: 10 bps (0.10%) per dollar traded (fees + slippage)
}

fn apply_fees(raw_r: &[f64], exposures: &[f64], fee_rate: f64) -> (Vec<f64>, usize, f64) {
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let weights = parse_weights(&args);
    let fee_bps = parse_fee_bps(&args);
    let fee_rate = fee_bps / 10_000.0;
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let rows = load_market_csv("data/market_2005_2026.csv");
    let rets = build_returns(&rows);
    let regimes = compute_regimes(&rets, &weights);

    println!("=== TEST SUBJECT 1 — Glass-Box Systemic Risk Engine (Pure Rust, {n_threads} threads) ===");
    println!("Data   : {} trading days ({} -> {}) | Fee: {:.2}% ({:.0} bps) per rebalance", rets.len(), rows[0].date, rows.last().unwrap().date, fee_rate * 100.0, fee_bps);
    print!("Weights: ");
    for i in 0..N_ASSETS {
        print!("{} {:.0}%{}", ASSET_NAMES[i], weights[i] * 100.0, if i + 1 < N_ASSETS { " | " } else { "" });
    }
    println!("\n(*10Y Bond is a transparent duration-7 price proxy from ^TNX yield changes.)");

    // --- Walk-Forward Strategy Comparison (Strictly Zero Lookahead, decisions use t-1!) ---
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

        // Baseline B: simple 200-DMA using ONLY data through t-1.
        let ma_exp = if eq_hist.len() > 200 {
            let prev = eq_hist[eq_hist.len() - 1];
            let slice = &eq_hist[eq_hist.len() - 200..];
            let sma = slice.iter().sum::<f64>() / 200.0;
            if prev >= sma { 1.0 } else { 0.25 }
        } else {
            1.0
        };
        ma_exp_vec.push(ma_exp);

        // Test Subject 1: regime detected strictly through t-1.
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

    let p_bh = eval_perf(&bh_net);
    let p_ma = eval_perf(&ma_net);
    let p_ts1 = eval_perf(&ts1_net);
    let p_ml = eval_perf(&ml_net);
    let p_vol = eval_perf(&vol_net);
    let p_v1 = eval_perf(&v1_net);
    let p_ma_g = eval_perf(&ma_gross);
    let p_ts1_g = eval_perf(&ts1_gross);
    let p_ml_g = eval_perf(&ml_gross);
    let p_vol_g = eval_perf(&vol_gross);
    let p_v1_g = eval_perf(&v1_gross);
    let years = (rets.len() as f64) / 252.0;

    println!("\n=== Walk-Forward Judge (Zero Lookahead, Net of {:.2}% Fees, 2007-2026) ===", fee_rate * 100.0);
    println!("  Strategy               | NetRet | Gross  | AnnVol | Sharpe | MaxDD | Trades | Turn/yr");
    println!("  -----------------------+--------+--------+--------+--------+-------+--------+--------");
    println!("  A) Buy & Hold          | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_bh.ann_ret * 100.0, p_bh.ann_ret * 100.0, p_bh.ann_vol * 100.0, p_bh.sharpe, p_bh.max_dd * 100.0, bh_sw, bh_turn / years);
    println!("  B) 200-DMA Baseline    | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_ma.ann_ret * 100.0, p_ma_g.ann_ret * 100.0, p_ma.ann_vol * 100.0, p_ma.sharpe, p_ma.max_dd * 100.0, ma_sw, ma_turn / years);
    println!("  C) TS1-Bayes (Filter)  | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_ts1.ann_ret * 100.0, p_ts1_g.ann_ret * 100.0, p_ts1.ann_vol * 100.0, p_ts1.sharpe, p_ts1.max_dd * 100.0, ts1_sw, ts1_turn / years);
    println!("  D) TS1-LogReg (Purged) | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_ml.ann_ret * 100.0, p_ml_g.ann_ret * 100.0, p_ml.ann_vol * 100.0, p_ml.sharpe, p_ml.max_dd * 100.0, ml_sw, ml_turn / years);
    println!("  E) TS1-VolMgr (M&M17)  | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_vol.ann_ret * 100.0, p_vol_g.ann_ret * 100.0, p_vol.ann_vol * 100.0, p_vol.sharpe, p_vol.max_dd * 100.0, vol_sw, vol_turn / years);
    println!("  F) TS1 v1.0 (Combined) | {:5.1}% | {:5.1}% | {:5.1}% |  {:4.2}  | {:4.1}% | {:>6} | {:>5.1}x", p_v1.ann_ret * 100.0, p_v1_g.ann_ret * 100.0, p_v1.ann_vol * 100.0, p_v1.sharpe, p_v1.max_dd * 100.0, v1_sw, v1_turn / years);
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
    let crises = [
        ("2008 GFC", "2008-01-01", "2009-03-31"),
        ("2011 Euro", "2011-04-01", "2011-12-31"),
        ("2020 COVID", "2020-01-01", "2020-04-30"),
        ("2022 Rate", "2022-01-01", "2022-12-31"),
    ];
    for (name, s, e) in crises {
        println!(
            "  {name:<10} | B&H: {:5.1}% | 200-DMA: {:5.1}% | VolMgr: {:5.1}% | TS1 v1.0: {:5.1}%",
            window_max_dd(&bh_net, &rows, s, e) * 100.0,
            window_max_dd(&ma_net, &rows, s, e) * 100.0,
            window_max_dd(&vol_net, &rows, s, e) * 100.0,
            window_max_dd(&v1_net, &rows, s, e) * 100.0,
        );
    }

    // Latest live reading
    let latest = regimes.last().unwrap();
    let lambda_stress = match latest.regime {
        Regime::Calm => 0.15,
        Regime::Fragile => 0.45,
        Regime::Crisis => 0.80,
    };
    let latest_date = rows.last().unwrap().date.as_str();
    let next_v1_exp = next_ts1_v1_exposure(latest, *v1_exp_vec.last().unwrap_or(&1.0));
    println!(
        "\n=== Latest Live Reading ({latest_date}) ==="
    );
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
        latest.z_vol,
        latest.z_corr,
        latest.z_dd,
        latest.z_vix
    );

    // Multi-core Monte Carlo Comparison: A (Gaussian) vs B (Bootstrap) vs D (Hybrid)
    let n_sims = 200_000usize;
    let horizon = 10usize;
    println!("\n=== Multi-Core Monte Carlo ({n_sims} paths, {horizon}-day horizon, lambda={lambda_stress:.2}) ===");
    let ra = simulate_multicore(SimModel::Gaussian, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);
    let rb = simulate_multicore(SimModel::Bootstrap, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);
    let rd = simulate_multicore(SimModel::Hybrid, &rets, &weights, n_sims, horizon, lambda_stress, n_threads);

    println!("  Model                | VaR 95% | VaR 99% | CVaR 99% | Speed");
    println!("  ---------------------+---------+---------+----------+----------------");
    println!("  A) Gaussian          |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", ra.var95 * 100.0, ra.var99 * 100.0, ra.cvar99 * 100.0, ra.sims_per_sec);
    println!("  B) Block Bootstrap   |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", rb.var95 * 100.0, rb.var99 * 100.0, rb.cvar99 * 100.0, rb.sims_per_sec);
    println!("  D) Hybrid (TS1 Core) |  {:5.2}% |  {:5.2}% |   {:5.2}% | {:>9.0} sims/s", rd.var95 * 100.0, rd.var99 * 100.0, rd.cvar99 * 100.0, rd.sims_per_sec);

    // Weakest-link asset contribution (historical worst 1% days)
    let mut day_idx: Vec<(usize, f64)> = rets.iter().enumerate().map(|(i, d)| (i, dot(&weights, &d.r))).collect();
    day_idx.sort_by(|a, b| a.1.total_cmp(&b.1));
    let tail_n = (rets.len() / 100).max(1);
    let mut contrib = [0.0; N_ASSETS];
    for &(i, _) in &day_idx[..tail_n] {
        for k in 0..N_ASSETS {
            contrib[k] += (weights[k] * rets[i].r[k]) / (tail_n as f64);
        }
    }
    print!("\n  Worst 1% day avg hit by asset: ");
    for k in 0..N_ASSETS {
        print!("{} {:+.2}%{}", ASSET_NAMES[k], contrib[k] * 100.0, if k + 1 < N_ASSETS { " | " } else { "" });
    }
    println!();

    if let Some(ledger_path) = parse_flag_str(&args, "--log-live") {
        let label = parse_flag_str(&args, "--label").unwrap_or("custom");
        append_live_ledger(ledger_path, latest_date, label, &weights, latest, next_v1_exp, rd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_captures_fatter_tails_than_gaussian_and_bootstrap() {
        let rows = load_market_csv("data/market_2005_2026.csv");
        let rets = build_returns(&rows);
        let weights = [0.35, 0.25, 0.20, 0.15, 0.05];
        let ga = simulate_multicore(SimModel::Gaussian, &rets, &weights, 80_000, 10, 0.15, 4);
        let bs = simulate_multicore(SimModel::Bootstrap, &rets, &weights, 80_000, 10, 0.15, 4);
        let hy = simulate_multicore(SimModel::Hybrid, &rets, &weights, 80_000, 10, 0.15, 4);
        assert!(
            hy.cvar99 > ga.cvar99 && hy.cvar99 > bs.cvar99,
            "Hybrid CVaR99 {:.4} must exceed Gaussian {:.4} and Bootstrap {:.4}",
            hy.cvar99,
            ga.cvar99,
            bs.cvar99
        );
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
        assert!(p_crash > 0.85 && p_calm < 0.15, "p_crash={p_crash:.3}, p_calm={p_calm:.3}");
    }

    #[test]
    fn bayes_thermostat_deadband_prevents_flicker() {
        // Stays Calm until P_danger >= 0.50.
        let r = bayes_thermostat(Regime::Calm, 0.48);
        assert!(r == Regime::Calm);
        // Enters Fragile at 0.55 and stays Fragile in deadband (0.25..0.75).
        let r = bayes_thermostat(r, 0.55);
        assert!(r == Regime::Fragile);
        assert!(bayes_thermostat(r, 0.40) == Regime::Fragile);
        // Enters Crisis at 0.80, stays Crisis at 0.50, exits to Fragile at 0.40, Calm at 0.20.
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
