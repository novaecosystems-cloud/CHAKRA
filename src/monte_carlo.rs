use std::thread;
use std::time::Instant;

use crate::data::{N_ASSETS, ReturnDay, dot};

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
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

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

pub fn cholesky(a: &[[f64; N_ASSETS]; N_ASSETS]) -> [[f64; N_ASSETS]; N_ASSETS] {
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
                let rho_stress = (1.0 - lambda) * rho + lambda * 0.90;
                out[i][j] = rho_stress * vol[i] * vol[j];
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum SimModel {
    Gaussian,
    Bootstrap,
    Hybrid,
}

#[derive(Clone, Copy)]
pub struct RiskSummary {
    pub var95: f64,
    pub var99: f64,
    pub cvar99: f64,
    pub sims_per_sec: f64,
}

pub fn simulate_multicore(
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
                            // True Huber epsilon-contamination mixture (NOT linear averaging).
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
