use crate::{
    engine::Engine,
    knowledge::{self, Knowledge, Split},
};
use anyhow::{ensure, Context, Result};
use safetensors::{
    tensor::{serialize, Dtype, TensorView},
    SafeTensors,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Debug)]
pub struct Adapter {
    pub modules: Vec<ModuleAdapter>,
    pub hidden: usize,
    pub vocab: usize,
    pub rank: usize,
    pub alpha: f32,
    pub weights: String,
    pub tokenizer: String,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub report: TrainingReport,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModuleAdapter {
    pub name: String,
    pub input: usize,
    pub output: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingMode {
    #[default]
    Standard,
    Extended,
    Quick,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantization {
    #[default]
    None,
    Nf4,
}
mod multilayer;

#[cfg(test)]
mod matrix_tests {
    use super::*;
    #[test]
    fn configs_default_to_lora_and_reject_unknown_modes() {
        let current: TrainConfig = serde_json::from_str(r#"{"epochs":2,"rank":4}"#).unwrap();
        assert_eq!(current.mode, TrainingMode::Standard);
        assert_eq!(current.quantization, Quantization::None);
        let qlora: TrainConfig = serde_json::from_str(r#"{"quantization":"nf4"}"#).unwrap();
        assert_eq!(qlora.quantization, Quantization::Nf4);
        assert!(serde_json::from_str::<TrainConfig>(r#"{"mode":"unknown"}"#).is_err());
        assert!(serde_json::from_str::<TrainConfig>(r#"{"quantization":"unknown"}"#).is_err());
    }
    #[test]
    fn matrix_pages_match_saved_tensors_and_reject_invalid_ranges() {
        let adapter = Adapter {
            modules: vec![],
            hidden: 40,
            vocab: 3,
            rank: 2,
            alpha: 2.,
            weights: "a".repeat(64),
            tokenizer: "b".repeat(64),
            a: (0..80).map(|i| i as f32 / 10.).collect(),
            b: vec![1., 2., 3., 4., 5., 6.],
            report: TrainingReport::default(),
        };
        let restored = Adapter::from_bytes(&adapter.bytes().unwrap()).unwrap();
        let page = restored.matrix_page("a", 64).unwrap();
        assert_eq!(page["shape"], serde_json::json!([2, 40]));
        assert_eq!(page["data"].as_array().unwrap().len(), 16);
        assert_eq!(page["data"], serde_json::json!(adapter.a[64..]));
        assert_eq!(
            restored.matrix_page("b", 0).unwrap()["data"],
            serde_json::json!([1., 2., 3., 4., 5., 6.])
        );
        assert!(restored.matrix_page("a", 80).is_err());
        assert!(restored.matrix_page("b", usize::MAX).is_err());
        assert!(restored.matrix_page("base", 0).is_err());
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrainingReport {
    #[serde(default)]
    pub mode: TrainingMode,
    #[serde(default)]
    pub quantization: Quantization,
    #[serde(default)]
    pub quantized_modules: usize,
    #[serde(default)]
    pub quantization_block_size: Option<usize>,
    #[serde(default)]
    pub targets: Vec<String>,
    pub train_rows: usize,
    pub validation_rows: usize,
    pub train_tokens: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub validation_before: Option<f64>,
    pub validation_after: Option<f64>,
    pub epochs: Vec<Epoch>,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Epoch {
    pub index: usize,
    pub loss: f64,
    pub gradient_norm: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainConfig {
    pub mode: TrainingMode,
    pub quantization: Quantization,
    pub epochs: usize,
    pub rank: usize,
    pub learning_rate: f32,
    pub seed: u64,
}
impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            mode: TrainingMode::Standard,
            quantization: Quantization::None,
            epochs: 2,
            rank: 4,
            learning_rate: 0.0003,
            seed: 42,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Descriptor {
    #[serde(default)]
    modules: Vec<(String, usize, usize)>,
    version: u32,
    hidden: usize,
    vocab: usize,
    rank: usize,
    alpha: f32,
    weights: String,
    tokenizer: String,
    report: TrainingReport,
}

impl Adapter {
    /// Bounded, read-only view into the actual row-major LoRA tensors.
    pub fn matrix_page(&self, matrix: &str, offset: usize) -> Result<serde_json::Value> {
        self.validate()?;
        let (values, shape) = match matrix {
            "a" => (&self.a, [self.rank, self.hidden]),
            "b" => (&self.b, [self.vocab, self.rank]),
            _ => {
                let (name, side) = matrix.rsplit_once(':').context("Unknown adapter matrix")?;
                let m = self
                    .modules
                    .iter()
                    .find(|m| m.name == name)
                    .context("Unknown adapter module")?;
                match side {
                    "a" => (&m.a, [self.rank, m.input]),
                    "b" => (&m.b, [m.output, self.rank]),
                    _ => anyhow::bail!("Unknown matrix side"),
                }
            }
        };
        ensure!(offset < values.len(), "Matrix offset out of range");
        let end = offset.saturating_add(64).min(values.len());
        Ok(
            serde_json::json!({"matrix":matrix,"shape":shape,"dtype":"F32","offset":offset,"total":values.len(),"data":&values[offset..end],"fingerprint":fingerprint(self)?,"scale":self.alpha/self.rank as f32}),
        )
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=16).contains(&self.rank)
                && (1..=4096).contains(&self.hidden)
                && (1..=300_000).contains(&self.vocab)
                && self.a.len() == self.hidden * self.rank
                && self.b.len() == self.vocab * self.rank
                && self.alpha.is_finite()
                && self.alpha > 0.0
                && self.alpha <= 64.0
                && self.a.iter().chain(&self.b).all(|x| x.is_finite()),
            "Несовместимый LoRA-адаптер"
        );
        ensure!(
            self.weights.len() == 64 && self.tokenizer.len() == 64,
            "Некорректная идентичность адаптера"
        );
        ensure!(self.modules.len() <= 1024, "Too many LoRA modules");
        let mut names = std::collections::HashSet::new();
        for m in &self.modules {
            let parts: Vec<_> = m.name.split('.').collect();
            ensure!(
                parts.len() == 5
                    && parts[0] == "model"
                    && parts[1] == "layers"
                    && parts[2].parse::<usize>().is_ok()
                    && matches!(
                        (parts[3], parts[4]),
                        ("self_attn", "q_proj" | "k_proj" | "v_proj" | "o_proj")
                            | ("mlp", "gate_proj" | "up_proj" | "down_proj")
                    ),
                "Unsupported LoRA target"
            );
            ensure!(
                names.insert(&m.name)
                    && (1..=32768).contains(&m.input)
                    && (1..=32768).contains(&m.output)
                    && m.a.len() == self.rank * m.input
                    && m.b.len() == m.output * self.rank
                    && m.a.iter().chain(&m.b).all(|v| v.is_finite()),
                "Invalid LoRA module"
            );
        }
        Ok(())
    }
    pub fn matrix_names(&self) -> Vec<(String, String)> {
        if self.modules.is_empty() {
            vec![
                ("a".into(), "lm_head.lora_A".into()),
                ("b".into(), "lm_head.lora_B".into()),
            ]
        } else {
            self.modules
                .iter()
                .flat_map(|m| {
                    ["a", "b"].map(|side| {
                        (
                            format!("{}:{side}", m.name),
                            format!("{}.lora_{}", m.name, side.to_uppercase()),
                        )
                    })
                })
                .collect()
        }
    }
    pub fn target(&self) -> &str {
        if self.modules.is_empty() {
            "lm_head"
        } else if self.modules.iter().any(|m| m.name.contains(".mlp.")) {
            "attention + MLP"
        } else {
            "attention"
        }
    }
    pub fn bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let a: Vec<_> = self.a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b: Vec<_> = self.b.iter().flat_map(|x| x.to_le_bytes()).collect();
        let descriptor = Descriptor {
            version: if self.modules.is_empty() { 1 } else { 2 },
            modules: self
                .modules
                .iter()
                .map(|m| (m.name.clone(), m.input, m.output))
                .collect(),
            hidden: self.hidden,
            vocab: self.vocab,
            rank: self.rank,
            alpha: self.alpha,
            weights: self.weights.clone(),
            tokenizer: self.tokenizer.clone(),
            report: self.report.clone(),
        };
        let meta = HashMap::from([(
            "adaptml.lm_head_lora".to_owned(),
            serde_json::to_string(&descriptor)?,
        )]);
        let mut buffers = vec![
            ("lm_head.lora_A".to_owned(), vec![self.rank, self.hidden], a),
            ("lm_head.lora_B".to_owned(), vec![self.vocab, self.rank], b),
        ];
        for m in &self.modules {
            for (suffix, shape, values) in [
                ("lora_A", vec![self.rank, m.input], &m.a),
                ("lora_B", vec![m.output, self.rank], &m.b),
            ] {
                buffers.push((
                    format!("{}.{suffix}", m.name),
                    shape,
                    values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ));
            }
        }
        let views = buffers
            .iter()
            .map(|(name, shape, data)| {
                Ok((
                    name.as_str(),
                    TensorView::new(Dtype::F32, shape.clone(), data)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(serialize(views, &Some(meta))?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= 128 * 1024 * 1024, "Адаптер превышает 128 МБ");
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let d: Descriptor = serde_json::from_str(
            header
                .metadata()
                .as_ref()
                .and_then(|m| m.get("adaptml.lm_head_lora"))
                .context("Ожидается LoRA-адаптер AdaptML")?,
        )?;
        ensure!(
            matches!(d.version, 1 | 2),
            "Неподдерживаемая версия адаптера"
        );
        let tensors = SafeTensors::deserialize(bytes)?;
        let read = |name: &str, shape: [usize; 2]| -> Result<Vec<f32>> {
            let v = tensors.tensor(name)?;
            ensure!(
                v.dtype() == Dtype::F32 && v.shape() == shape,
                "Некорректная геометрия {name}"
            );
            Ok(v.data()
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                .collect())
        };
        let modules = d
            .modules
            .iter()
            .map(|(name, input, output)| {
                Ok(ModuleAdapter {
                    name: name.clone(),
                    input: *input,
                    output: *output,
                    a: read(&format!("{name}.lora_A"), [d.rank, *input])?,
                    b: read(&format!("{name}.lora_B"), [*output, d.rank])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let adapter = Self {
            modules,
            hidden: d.hidden,
            vocab: d.vocab,
            rank: d.rank,
            alpha: d.alpha,
            weights: d.weights,
            tokenizer: d.tokenizer,
            a: read("lm_head.lora_A", [d.rank, d.hidden])?,
            b: read("lm_head.lora_B", [d.vocab, d.rank])?,
            report: d.report,
        };
        adapter.validate()?;
        Ok(adapter)
    }
}

pub struct Example {
    pub x: Vec<f32>,
    pub frozen_logits: Vec<f32>,
    pub token: usize,
}

pub fn train(
    engine: &mut Engine,
    project: &Knowledge,
    config: TrainConfig,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
) -> Result<Adapter> {
    train_with_prompt(engine, project, config, cancel, progress, |question| {
        question.to_owned()
    })
}

pub(crate) fn train_with_prompt(
    engine: &mut Engine,
    project: &Knowledge,
    mut config: TrainConfig,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
    render_prompt: impl Fn(&str) -> String,
) -> Result<Adapter> {
    progress("Checking training data", 0, 0);
    ensure!(
        (1..=12).contains(&config.epochs)
            && (1..=8).contains(&config.rank)
            && (0.0001..=0.15).contains(&config.learning_rate),
        "Проверьте ранг, число эпох и learning rate"
    );
    let data = project
        .dataset
        .as_ref()
        .context("Добавьте датасет перед обучением")?;
    data.validate()?;
    let train: Vec<_> = data
        .rows
        .iter()
        .filter(|r| r.split == Split::Train)
        .collect();
    let val: Vec<_> = data
        .rows
        .iter()
        .filter(|r| r.split == Split::Validation)
        .collect();
    ensure!(
        !train.is_empty() && train.len() + val.len() <= 48,
        "Для локального обучения нужно от 1 до 48 train/validation примеров"
    );
    // Older serialized configs used Quick for output-head training. New training
    // always uses the same multilayer Python implementation for LoRA and QLoRA.
    if config.mode == TrainingMode::Quick {
        config.mode = TrainingMode::Standard;
    }
    multilayer::train(engine, project, config, cancel, progress, render_prompt)
}

pub fn manual_config() -> TrainConfig {
    TrainConfig {
        epochs: 5,
        rank: 4,
        learning_rate: 0.0025,
        ..TrainConfig::default()
    }
}

pub fn fingerprint(adapter: &Adapter) -> Result<String> {
    adapter.validate()?;
    // Training diagnostics are not part of inference identity.
    let mut bytes = serde_json::to_vec(&(
        "adaptml-lm-head-v2",
        adapter.hidden,
        adapter.vocab,
        adapter.rank,
        adapter.alpha.to_bits(),
        &adapter.weights,
        &adapter.tokenizer,
    ))?;
    for value in adapter.a.iter().chain(&adapter.b) {
        bytes.extend(value.to_le_bytes());
    }
    if !adapter.modules.is_empty() {
        bytes.extend(serde_json::to_vec(&adapter.modules)?);
    }
    Ok(knowledge::digest(&bytes))
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    fn adapter() -> Adapter {
        Adapter {
            modules: vec![],
            hidden: 2,
            vocab: 3,
            rank: 1,
            alpha: 1.0,
            weights: "a".repeat(64),
            tokenizer: "b".repeat(64),
            a: vec![0.1, 0.2],
            b: vec![0.0; 3],
            report: TrainingReport::default(),
        }
    }
    #[test]
    fn identity_covers_all_inference_inputs() {
        let a = adapter();
        let original = fingerprint(&a).unwrap();
        for change in 0..5 {
            let mut changed = a.clone();
            match change {
                0 => changed.a[0] += 0.01,
                1 => changed.b[0] += 0.01,
                2 => changed.alpha = 2.0,
                3 => changed.weights = "c".repeat(64),
                _ => changed.tokenizer = "d".repeat(64),
            }
            assert_ne!(original, fingerprint(&changed).unwrap());
        }
    }
    #[test]
    fn malformed_adapters_fail_before_serialization() {
        let mut a = adapter();
        a.a.pop();
        assert!(a.bytes().is_err());
        let mut a = adapter();
        a.b[0] = f32::NAN;
        assert!(fingerprint(&a).is_err());
        let mut a = adapter();
        a.alpha = 0.0;
        assert!(a.validate().is_err());
        assert!(Adapter::from_bytes(b"not safetensors").is_err());
        let bytes = adapter().bytes().unwrap();
        assert!(Adapter::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }
    #[test]
    fn fingerprint_tracks_inference_not_report() {
        let mut a = Adapter {
            modules: vec![],
            hidden: 2,
            vocab: 3,
            rank: 1,
            alpha: 1.0,
            weights: "a".repeat(64),
            tokenizer: "b".repeat(64),
            a: vec![0.1, 0.2],
            b: vec![0.0; 3],
            report: TrainingReport::default(),
        };
        let original = fingerprint(&a).unwrap();
        a.report.initial_loss = 3.4409011385135346;
        let restored = Adapter::from_bytes(&a.bytes().unwrap()).unwrap();
        assert_eq!(original, fingerprint(&restored).unwrap());
        a.b[0] = 0.1;
        assert_ne!(original, fingerprint(&a).unwrap());
    }
}
