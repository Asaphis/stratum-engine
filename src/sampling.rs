//! Decoder-side sampling shared by every architecture. Greedy decoding
//! (pure argmax) makes reasoning-tuned models fall into immediate repetition
//! loops; llama.cpp ships temperature 0.8 by default for the same reason.

/// Temperature / top-p sampling knobs plus the per-request RNG state.
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    rng: u64,
}

impl Sampling {
    /// Knobs from the environment, with llama.cpp-style defaults:
    /// `STRATUM_TEMP`, `STRATUM_TOP_P`, `STRATUM_REPEAT_PENALTY`.
    pub fn from_env() -> Self {
        let env_f32 = |key: &str, default: f32| -> f32 {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(default)
        };
        Self {
            temp: env_f32("STRATUM_TEMP", 0.6).max(0.01),
            top_p: env_f32("STRATUM_TOP_P", 0.95).clamp(0.01, 1.0),
            repeat_penalty: env_f32("STRATUM_REPEAT_PENALTY", 1.1).max(1.0),
            rng: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos() as u64 | 1)
                .unwrap_or(0x9E3779B97F4A7C15),
        }
    }

    fn next_rand(&mut self) -> f32 {
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let r = self.rng.wrapping_mul(0x2545F4914F6CDD1D);
        (r >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Pick the next token: repetition penalty over the recent window,
    /// temperature, nucleus (top-p) filtering, then one draw.
    pub fn sample(&mut self, logits: &[f32], recent: &[usize]) -> usize {
        let mut l = logits.to_vec();
        let window: std::collections::HashSet<usize> =
            recent.iter().rev().take(64).copied().collect();
        for (i, v) in l.iter_mut().enumerate() {
            if window.contains(&i) {
                *v = if *v > 0.0 {
                    *v / self.repeat_penalty
                } else {
                    *v * self.repeat_penalty
                };
            }
        }
        let max = l.iter().cloned().fold(f32::MIN, f32::max);
        let mut probs: Vec<f32> = l.iter().map(|v| ((v - max) / self.temp).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cum = 0f32;
        let mut cutoff = order.len();
        for (k, &i) in order.iter().enumerate() {
            cum += probs[i];
            if cum >= self.top_p {
                cutoff = k + 1;
                break;
            }
        }
        let total: f32 = order[..cutoff].iter().map(|&i| probs[i]).sum();
        let r = self.next_rand() * total;
        let mut acc = 0f32;
        for &i in &order[..cutoff] {
            acc += probs[i];
            if r <= acc {
                return i;
            }
        }
        order[cutoff - 1]
    }
}

/// Enable environment-configured sampling unless the caller pinned greedy
/// decoding with `STRATUM_GREEDY=1`. Shared by the CLI and server paths.
pub fn enable_default_sampling(slot: &mut Option<Sampling>) {
    if slot.is_none() && std::env::var_os("STRATUM_GREEDY").is_none() {
        *slot = Some(Sampling::from_env());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_prefers_the_largest_logit_at_low_temperature() {
        let mut s = Sampling {
            temp: 0.01,
            top_p: 0.95,
            repeat_penalty: 1.0,
            rng: 0x9E3779B97F4A7C15,
        };
        let logits = [0.0, 5.0, 1.0, -3.0];
        for _ in 0..32 {
            assert_eq!(s.sample(&logits, &[]), 1);
        }
    }

    #[test]
    fn repetition_penalty_suppresses_a_recent_token() {
        let mut s = Sampling {
            temp: 0.01,
            top_p: 0.95,
            repeat_penalty: 100.0,
            rng: 0x9E3779B97F4A7C15,
        };
        let logits = [5.0, 4.9];
        assert_eq!(s.sample(&logits, &[0]), 1);
    }
}
