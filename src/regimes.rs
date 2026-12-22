use crate::data::{N_ASSETS, ReturnDay, dot, mean_std};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    Calm,
    Fragile,
    Crisis,
}

impl Regime {
    pub fn label(self) -> &'static str {
        match self {
            Regime::Calm => "CALM",
            Regime::Fragile => "FRAGILE",
            Regime::Crisis => "CRISIS",
        }
    }

    pub fn exposure(self) -> f64 {
        match self {
            Regime::Calm => 1.0,
            Regime::Fragile => 0.50,
            Regime::Crisis => 0.20,
        }
    }
}

pub struct RegimePoint {
    pub score: f64,
    pub z_vol: f64,
    pub z_corr: f64,
    pub z_dd: f64,
    pub z_vix: f64,
    pub vol20: f64,
    pub ewma_vol: f64,
    pub sigma_base: f64,
    pub p_danger: f64,
    pub slope200_down: bool,
    pub sb_corr60: f64,
    pub hedge_broken: bool,
    pub regime: Regime,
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
    let (mut m_sp, mut m_bd) = (0.0, 0.0);
    let (mut cum_sp, mut cum_bd) = (1.0, 1.0);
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
    let rho = (cov / (v_sp * v_bd).sqrt().max(1e-12)).clamp(-1.0, 1.0);
    let broken = rho > 0.15 && cum_sp < 1.0 && cum_bd < 1.0;
    (rho, broken)
}

/// Smooth Bayes-only Schmitt-trigger thermostat (wide probability deadband kills flicker).
pub fn bayes_thermostat(active: Regime, p_danger: f64) -> Regime {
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

/// Strictly causal (zero-lookahead) Fragility + Scale-Free JEE Bayes Regime Detector.
pub fn compute_regimes(rets: &[ReturnDay], weights: &[f64; N_ASSETS]) -> Vec<RegimePoint> {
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

    let mut p_danger = 0.05_f64;
    let stay_danger = 0.97_f64;
    let calm_to_danger = 0.02_f64;
    let mut active_regime = Regime::Calm;
    // J.P. Morgan RiskMetrics EWMA variance (lambda = 0.94): fast on crash day 1, smooth decay, no 20d ghost cliff.
    let mut ewma_var = 0.0001_f64;
    let mut ewma_hist = Vec::with_capacity(n);

    for t in 0..n {
        if t == 0 {
            ewma_var = (port_r[0] * port_r[0]).max(1e-6);
        } else {
            ewma_var = 0.94 * ewma_var + 0.06 * (port_r[t] * port_r[t]);
        }
        let ewma_vol = ewma_var.sqrt().max(1e-4);

        let eq_len = t + 2;
        let sma200 = if eq_len >= 200 {
            eq_idx[(eq_len - 200)..eq_len].iter().sum::<f64>() / 200.0
        } else {
            eq_idx[..eq_len].iter().sum::<f64>() / (eq_len as f64)
        };
        let slope200_down = if sma200_hist.len() >= 20 && t >= 200 {
            let prev_sma = sma200_hist[sma200_hist.len() - 20];
            sma200 < prev_sma || eq_idx[t + 1] < sma200
        } else {
            false
        };
        sma200_hist.push(sma200);

        if t < 20 {
            vix_hist.push(rets[t].vix);
            ewma_hist.push(ewma_vol);
            out.push(RegimePoint {
                score: 0.0,
                z_vol: 0.0,
                z_corr: 0.0,
                z_dd: 0.0,
                z_vix: 0.0,
                vol20: ewma_vol,
                ewma_vol,
                sigma_base: ewma_vol,
                p_danger,
                slope200_down,
                sb_corr60: 0.0,
                hedge_broken: false,
                regime: Regime::Calm,
            });
            continue;
        }

        let (_, vol20) = mean_std(&port_r[(t + 1 - 20)..=t]);
        let corr20 = avg_pairwise_corr(rets, t, 20);
        let peak_start = (t + 1).saturating_sub(63);
        let mut peak = 0.0_f64;
        for &val in &eq_idx[peak_start..=(t + 1)] {
            if val > peak {
                peak = val;
            }
        }
        let dd_mag = ((peak - eq_idx[t + 1]) / peak.max(1e-9)).max(0.0);
        let vix_now = rets[t].vix;

        fn look(hist: &[f64]) -> &[f64] {
            let start = hist.len().saturating_sub(252);
            &hist[start..]
        }

        let z_vol = zscore_against_past(vol20, look(&vol_hist));
        let z_corr = zscore_against_past(corr20, look(&corr_hist));
        let z_dd = zscore_against_past(dd_mag, look(&dd_hist));
        let z_vix = zscore_against_past(vix_now, look(&vix_hist));
        let score = 0.25 * (z_vol + z_corr + z_dd + z_vix);

        // Law of Total Probability (sticky prior).
        let prior_d = stay_danger * p_danger + calm_to_danger * (1.0 - p_danger);
        let prior_c = 1.0 - prior_d;

        // Scale-free Calm/Danger likelihoods anchored to this portfolio's past median EWMA vol.
        let sigma_base = if ewma_hist.len() >= 20 {
            let mut sorted = ewma_hist.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            sorted[sorted.len() / 2].max(1e-4)
        } else {
            ewma_vol
        };
        let sigma_calm = 0.85 * sigma_base;
        let sigma_danger = 2.10 * sigma_base;
        let mu_calm = 0.05 * sigma_base;
        let mu_danger = -0.15 * sigma_base;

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
        let (hedge_lik_d, hedge_lik_c) = if hedge_broken { (0.65, 0.35) } else { (1.0, 1.0) };

        let lik_calm = gauss_pdf(port_r[t], mu_calm, sigma_calm) * trend_lik_c * hedge_lik_c;
        let lik_danger = gauss_pdf(port_r[t], mu_danger, sigma_danger) * trend_lik_d * hedge_lik_d;
        let num = lik_danger * prior_d;
        let den = (num + lik_calm * prior_c).max(1e-30);
        p_danger = (num / den).clamp(0.001, 0.999);

        active_regime = bayes_thermostat(active_regime, p_danger);

        vol_hist.push(vol20);
        ewma_hist.push(ewma_vol);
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
            ewma_vol,
            sigma_base,
            p_danger,
            slope200_down,
            sb_corr60,
            hedge_broken,
            regime: active_regime,
        });
    }
    out
}
