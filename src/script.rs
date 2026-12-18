use crate::engine::{Engine, Run, Settings, BUILTINS};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub prompt: String,
    pub target_id: u32,
    pub layers: Vec<usize>,
    pub mode: Mode,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mode {
    Steering {
        concept: String,
        strengths: Vec<f32>,
    },
    Ablation {
        coordinates: Vec<usize>,
    },
    Patch {
        position: usize,
        strengths: Vec<f32>,
    },
}

#[derive(Serialize)]
pub struct Measurement {
    pub layer: usize,
    pub strength: f32,
    pub target_id: u32,
    pub target_logit: f32,
    pub target_probability: f32,
    pub chosen_id: u32,
    pub elapsed_ms: u64,
}

#[derive(Serialize)]
pub struct Report {
    pub rows: Vec<Measurement>,
    pub planned: usize,
    pub cancelled: bool,
}

impl Plan {
    pub fn parse(json: &str) -> Result<Self> {
        ensure!(json.len() <= 65536, "Размер сценария превышает 64 КБ");
        Ok(serde_json::from_str(json)?)
    }

    pub fn validate_target(&self, vocab: usize, layers: usize) -> Result<()> {
        ensure!(!self.prompt.trim().is_empty(), "Enter a prompt.");
        ensure!(
            (self.target_id as usize) < vocab,
            "Target token ID is outside the model vocabulary."
        );
        ensure!(
            !self.layers.is_empty() && self.layers.iter().all(|l| *l < layers),
            "Selected layer is outside the model."
        );
        Ok(())
    }

    pub fn execute(
        &self,
        engine: &mut Engine,
        donor: Option<&Run>,
        cancel: &AtomicBool,
        progress: impl Fn(usize, usize),
    ) -> Result<Report> {
        let config = &engine.model.config;
        self.validate_target(config.vocab_size, config.num_hidden_layers)?;
        let strengths = match &self.mode {
            Mode::Steering { concept, strengths } => {
                ensure!(
                    BUILTINS.iter().any(|&(name, _, _)| name == concept),
                    "Для сценария выберите встроенный контрастный концепт"
                );
                ensure!(
                    strengths.iter().all(|x| (-5.0..=5.0).contains(x)),
                    "Вес steering должен лежать в диапазоне от −5 до +5"
                );
                strengths.as_slice()
            }
            Mode::Ablation { coordinates } => {
                ensure!(
                    !coordinates.is_empty() && coordinates.iter().all(|&i| i < config.hidden_size),
                    "Проверьте координаты ablation"
                );
                &[0.0]
            }
            Mode::Patch { strengths, .. } => {
                ensure!(
                    strengths.iter().all(|x| (0.0..=1.0).contains(x)),
                    "Вес patch должен лежать в диапазоне 0–1"
                );
                strengths.as_slice()
            }
        };
        let planned = self.layers.len().saturating_mul(strengths.len());
        ensure!(
            (1..=24).contains(&planned),
            "Сценарий должен содержать от 1 до 24 измерений"
        );
        let mut rows = Vec::new();
        'job: for &layer in &self.layers {
            for &strength in strengths {
                if cancel.load(Ordering::Relaxed) {
                    break 'job;
                }
                let mut settings = Settings {
                    layer,
                    max_tokens: 1,
                    inspect_prompt: false,
                    observe_token: Some(self.target_id),
                    ..Settings::default()
                };
                match &self.mode {
                    Mode::Steering { concept, .. } => {
                        settings.concept = concept.clone();
                        settings.strength = strength;
                    }
                    Mode::Ablation { coordinates } => settings.muted = coordinates.clone(),
                    Mode::Patch { position, .. } => {
                        let donor = donor.context("Сначала выполните baseline A для patch")?;
                        let patch = Engine::patch_from(donor, layer, *position, strength)?;
                        settings.max_tokens = patch.prefix.len() + 1;
                        settings.forced = patch.prefix.clone();
                        settings.patch = Some(patch);
                    }
                }
                let run = match engine.generate(&self.prompt, settings, cancel, |_| {}) {
                    Ok(run) => run,
                    Err(_) if cancel.load(Ordering::Relaxed) => break 'job,
                    Err(error) => {
                        return Err(error.context(format!("Слой {layer}, вес {strength}")))
                    }
                };
                if cancel.load(Ordering::Relaxed) {
                    break 'job;
                }
                let step = run
                    .steps
                    .last()
                    .context("Измерение не дошло до выбора токена")?;
                let choice = step
                    .choices
                    .iter()
                    .find(|c| c.id == self.target_id)
                    .context("Не найден выбранный токен измерения")?;
                rows.push(Measurement {
                    layer,
                    strength,
                    target_id: self.target_id,
                    target_logit: choice.logit,
                    target_probability: choice.probability,
                    chosen_id: step.id,
                    elapsed_ms: run.elapsed_ms,
                });
                progress(rows.len(), planned);
            }
        }
        Ok(Report {
            rows,
            planned,
            cancelled: cancel.load(Ordering::Relaxed),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> Plan {
        Plan {
            prompt: "hello".into(),
            target_id: 9,
            layers: vec![0, 1],
            mode: Mode::Ablation {
                coordinates: vec![0],
            },
        }
    }
    #[test]
    fn target_boundaries() {
        let mut p = plan();
        assert!(p.validate_target(10, 2).is_ok());
        p.target_id = 10;
        assert!(p.validate_target(10, 2).is_err());
        p.target_id = 0;
        p.layers = vec![2];
        assert!(p.validate_target(10, 2).is_err());
        p.layers.clear();
        assert!(p.validate_target(10, 2).is_err());
        p.layers = vec![0];
        p.prompt = "  ".into();
        assert!(p.validate_target(10, 2).is_err());
    }
    #[test]
    fn parser_rejects_unknown_fields_and_negative_ids() {
        assert!(Plan::parse(r#"{"prompt":"x","target_id":-1,"layers":[0],"mode":{"op":"ablation","coordinates":[0]}}"#).is_err());
        assert!(Plan::parse(r#"{"prompt":"x","target_id":1,"layers":[0],"mode":{"op":"ablation","coordinates":[0]},"execute":"anything"}"#).is_err());
    }
}
