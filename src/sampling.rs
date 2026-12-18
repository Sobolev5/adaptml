use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct Sampling {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub seed: u32,
    pub repetition_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 1.0,
            seed: 0,
            repetition_penalty: 1.0,
        }
    }
}

impl Sampling {
    pub fn validate(&self) -> Result<()> {
        ensure!((0.0..=5.0).contains(&self.temperature) && self.top_k <= 1000
            && (0.01..=1.0).contains(&self.top_p) && (1.0..=3.0).contains(&self.repetition_penalty),
            "Проверьте temperature (0–5), top-k (0–1000), top-p (0.01–1) и repetition penalty (1–3)");
        Ok(())
    }
}

pub struct Sampler {
    options: Sampling,
    random: u64,
    seen: BTreeSet<usize>,
}

impl Sampler {
    pub fn new(options: Sampling, prompt: &[u32]) -> Result<Self> {
        options.validate()?;
        let seed = options.seed.into();
        let seen = if options.repetition_penalty == 1.0 {
            BTreeSet::new()
        } else {
            prompt.iter().map(|&id| id as usize).collect()
        };
        Ok(Self {
            options,
            random: seed,
            seen,
        })
    }

    pub fn record(&mut self, id: u32) {
        if self.options.repetition_penalty != 1.0 {
            self.seen.insert(id as usize);
        }
    }

    pub fn next(&mut self, logits: &[f32]) -> Result<(u32, Option<f64>)> {
        ensure!(
            !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
            "Некорректные логиты"
        );
        let p = self.options.repetition_penalty;
        let values = logits.iter().copied().enumerate().map(|(i, v)| {
            let adjusted = if self.seen.contains(&i) {
                if v < 0.0 {
                    v * p
                } else {
                    v / p
                }
            } else {
                v
            };
            (i, adjusted as f64)
        });
        let descending =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.options.temperature == 0.0 {
            return Ok((
                values.min_by(descending).expect("logits nonempty").0 as u32,
                None,
            ));
        }

        let mut candidates: Vec<_> = values.collect();
        if self.options.top_k > 0 && self.options.top_k < candidates.len() {
            candidates.select_nth_unstable_by(self.options.top_k, descending);
            candidates.truncate(self.options.top_k);
        }
        candidates.sort_unstable_by(descending);
        let max = candidates[0].1;
        let mut mass = 0.0;
        for (_, value) in &mut candidates {
            *value = ((*value - max) / self.options.temperature).exp();
            mass += *value;
        }
        let target = mass * self.options.top_p;
        let mut retained = 0.0;
        let count = candidates
            .iter()
            .take_while(|(_, weight)| {
                if retained >= target {
                    return false;
                }
                retained += weight;
                true
            })
            .count();
        let coin = self.uniform() * retained;
        let chosen = candidates[..count]
            .iter()
            .scan(0.0, |sum, &item| {
                *sum += item.1;
                Some((*sum, item))
            })
            .find(|(sum, _)| *sum > coin)
            .map(|(_, item)| item)
            .unwrap_or(candidates[0]);
        Ok((chosen.0 as u32, Some(chosen.1 / retained)))
    }

    fn uniform(&mut self) -> f64 {
        // SplitMix64 for repeatable seeded experiments across application launches.
        self.random = self.random.wrapping_add(0x9E3779B97F4A7C15);
        let mut bits = self.random;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((bits ^ (bits >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_sampling_and_repetition_tie_breaks() -> Result<()> {
        let options = Sampling {
            temperature: 1.0,
            top_p: 0.99,
            top_k: 2,
            seed: 99,
            ..Default::default()
        };
        let mut a = Sampler::new(options.clone(), &[])?;
        let mut b = Sampler::new(options, &[])?;
        for _ in 0..64 {
            let draw = a.next(&[1., 0.8, 0.7])?;
            assert_eq!(draw, b.next(&[1., 0.8, 0.7])?);
            assert!(draw.0 < 2);
        }
        let mut greedy = Sampler::new(
            Sampling {
                repetition_penalty: 2.0,
                ..Default::default()
            },
            &[0],
        )?;
        assert_eq!(greedy.next(&[4., 3., 3.])?.0, 1);
        Ok(())
    }
}
