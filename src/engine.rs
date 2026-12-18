use crate::debugger::{Controller, Edit, Location, Paused, Stage};
use crate::qwen::{Capture, Config, Forward, Intervention, Model};
use crate::sampling::{Sampler, Sampling};
use anyhow::{anyhow, ensure, Context, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokenizers::{Encoding, Tokenizer};

const QWEN_SYSTEM: &str = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
const SMOL_SYSTEM: &str = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n";
const ASSISTANT: &str = "<|im_end|>\n<|im_start|>assistant\n";

fn chat_prefix(config: &Config) -> &'static str {
    if config.model_type == "llama" {
        SMOL_SYSTEM
    } else {
        QWEN_SYSTEM
    }
}

pub const BUILTINS: [(&str, &str, &str); 6] = [
    (
        "Сарказм",
        "Oh, wonderful. Another meeting that could have been an email.",
        "The meeting could have been an email.",
    ),
    (
        "Пиратский стиль",
        "Ahoy, matey! Set sail and hoist the colors!",
        "Hello, friend. Raise the flag and depart.",
    ),
    (
        "Технический стиль",
        "The compiler emits machine instructions after type checking.",
        "The app turns the code into something the computer can run.",
    ),
    (
        "Позитив",
        "I am thrilled! This is a fantastic outcome.",
        "This is an acceptable outcome.",
    ),
    (
        "Поэтичность",
        "The moon spilled silver over the sleeping city.",
        "The moon was visible above the city.",
    ),
    (
        "Прямота",
        "Yes. Save the file in the project folder.",
        "Well, if appropriate, you could consider putting the file in the project folder.",
    ),
];

pub type Trajectory = Vec<Vec<f32>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Token {
    pub id: u32,
    pub piece: String,
    pub start: usize,
    pub end: usize,
}
pub fn read_tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))
}
fn encoded(tokenizer: &Tokenizer, text: &str) -> Result<Encoding> {
    tokenizer.encode(text, false).map_err(|e| anyhow!("{e}"))
}
fn tokens_of(e: &Encoding, tokenizer: &Tokenizer) -> Vec<Token> {
    e.get_ids()
        .iter()
        .zip(e.get_tokens())
        .zip(e.get_offsets())
        .map(|((&id, piece), &(start, end))| Token {
            id,
            piece: tokenizer
                .decode(&[id], false)
                .ok()
                .filter(|s| !s.is_empty() && !s.contains('�'))
                .as_deref()
                .unwrap_or(piece)
                .replace(' ', "␣")
                .replace('\n', "↵")
                .replace('Ġ', "␣")
                .replace('Ċ', "↵"),
            start,
            end,
        })
        .collect()
}
pub fn user_range(config: &Config, prompt: &str) -> std::ops::Range<usize> {
    let start = chat_prefix(config).len();
    start..start + prompt.len()
}

pub fn tokenize(dir: &Path, text: &str, formatted: bool) -> Result<Vec<Token>> {
    let full = if formatted {
        let prefix = chat_prefix(&Config::from_dir(dir)?);
        format!("{prefix}{text}{ASSISTANT}")
    } else {
        text.to_owned()
    };
    let tokenizer = read_tokenizer(dir)?;
    Ok(tokens_of(&encoded(&tokenizer, &full)?, &tokenizer))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Choices {
    pub id: u32,
    pub piece: String,
    pub logit: f32,
    pub probability: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Step {
    pub id: u32,
    pub piece: String,
    pub context_position: usize,
    pub entropy: f32,
    pub margin: f32,
    #[serde(default)]
    pub sampling_probability: Option<f64>,
    pub choices: Vec<Choices>,
    pub layers: Trajectory,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Settings {
    pub layer: usize,
    pub strength: f32,
    pub concept: String,
    #[serde(default)]
    pub mix: BTreeMap<String, f32>,
    pub muted: Vec<usize>,
    pub boost: f32,
    pub boost_bytes: Option<(usize, usize)>,
    pub max_tokens: usize,
    pub inspect_prompt: bool,
    #[serde(default)]
    pub sampling: Sampling,
    #[serde(default)]
    pub forced: Vec<u32>,
    #[serde(default)]
    pub patch: Option<ActivationPatch>,
    #[serde(default)]
    pub observe_token: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ActivationPatch {
    pub source_model: String,
    pub source_tokenizer: String,
    pub layer: usize,
    pub position: usize,
    pub alpha: f32,
    pub input_ids: Vec<u32>,
    pub prefix: Vec<u32>,
    pub vector: Vec<f32>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            layer: 14,
            strength: 0.0,
            concept: BUILTINS[0].0.to_owned(),
            mix: BTreeMap::new(),
            muted: vec![],
            boost: 1.0,
            boost_bytes: None,
            max_tokens: 16,
            inspect_prompt: true,
            sampling: Sampling::default(),
            forced: Vec::new(),
            patch: None,
            observe_token: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Run {
    pub prompt: String,
    pub input_tokens: Vec<Token>,
    pub prompt_layers: Option<Vec<Trajectory>>,
    pub steps: Vec<Step>,
    pub text: String,
    pub stop: String,
    pub weights_sha256: String,
    pub tokenizer_sha256: String,
    pub engine: String,
    pub settings: Settings,
    pub applied_shift: Option<Vec<f32>>,
    #[serde(default)]
    pub edits: Vec<Edit>,
    pub first_token_ms: u64,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub layer_profile: Vec<LayerTiming>,
    #[serde(default)]
    pub adapter_sha256: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct LayerTiming {
    pub calls: usize,
    pub wall_us: u64,
    pub attention_us: u64,
    pub mlp_us: u64,
}

impl LayerTiming {
    fn account(&mut self, stage: Stage, micros: u64) {
        self.wall_us += micros;
        match stage {
            Stage::AttentionWeights | Stage::Attention => self.attention_us += micros,
            Stage::Mlp => self.mlp_us += micros,
            Stage::Output => self.calls += 1,
            _ => {}
        }
    }
}

impl Run {
    pub fn first_difference(&self, other: &Self) -> Option<usize> {
        self.steps
            .iter()
            .zip(&other.steps)
            .position(|(a, b)| a.id != b.id)
            .or_else(|| {
                (self.steps.len() != other.steps.len())
                    .then_some(self.steps.len().min(other.steps.len()))
            })
    }
    pub fn same_input(&self, other: &Self) -> bool {
        self.input_tokens
            .iter()
            .map(|t| t.id)
            .eq(other.input_tokens.iter().map(|t| t.id))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LensRow {
    pub top: Choices,
    pub candidates: Vec<Choices>,
}

#[derive(Clone)]
pub struct Concept {
    pub vector: Vec<f32>,
    pub layer: usize,
}

pub struct Engine {
    pub model_dir: std::path::PathBuf,
    pub model: Model,
    tokenizer: Tokenizer,
    eos: Vec<u32>,
    fingerprint: String,
    tokenizer_hash: String,
    backend: String,
    concepts: HashMap<(String, usize), Concept>,
    adapter_sha256: Option<String>,
}

#[derive(Default)]
struct RunControl<'a> {
    saved_shift: Option<Option<Vec<f32>>>,
    edits: Vec<Edit>,
    debug: Option<(&'a Controller, &'a dyn Fn(Paused))>,
    attention: Option<&'a mut AttentionProbe>,
    patch: Option<ActivationPatch>,
    profile: Vec<LayerTiming>,
}

#[derive(Serialize)]
pub struct AttentionProbe {
    pub layer: usize,
    pub position: usize,
    pub kv_heads: usize,
    pub rows: Vec<Vec<f32>>,
    pub keys: Vec<String>,
}

pub fn requested_backend() -> String {
    std::env::var("ADAPTML_DEVICE").unwrap_or_else(|_| {
        if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else {
            "cpu"
        }
        .into()
    })
}

pub fn select_device() -> Result<(Device, String)> {
    let backend = requested_backend();
    device_for(&backend)
}

fn device_for(backend: &str) -> Result<(Device, String)> {
    let device = match backend {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::new_cuda(0)?,
        #[cfg(feature = "cuda")]
        name if name.starts_with("cuda:") => Device::new_cuda(name[5..].parse()?)?,
        #[cfg(feature = "metal")]
        "metal" => Device::new_metal(0)?,
        _ => anyhow::bail!("Устройство {backend} недоступно в этой сборке"),
    };
    Ok((device, backend.to_owned()))
}

impl Engine {
    pub fn identity(&self) -> (String, String) {
        (self.fingerprint.clone(), self.tokenizer_hash.clone())
    }

    pub fn patch_from(
        run: &Run,
        layer: usize,
        position: usize,
        alpha: f32,
    ) -> Result<ActivationPatch> {
        ensure!(
            (0.0..=1.0).contains(&alpha),
            "Интерполяция должна лежать в диапазоне 0–1"
        );
        ensure!(
            position < run.input_tokens.len() + run.steps.len(),
            "Позиция донора вне трассы"
        );
        let prefill = position < run.input_tokens.len();
        let step = (position + 1).saturating_sub(run.input_tokens.len());
        let trajectory = if prefill {
            run.prompt_layers
                .as_ref()
                .and_then(|frames| frames.get(position))
                .or_else(|| {
                    (position + 1 == run.input_tokens.len())
                        .then(|| run.steps.first().map(|s| &s.layers))
                        .flatten()
                })
        } else {
            run.steps.get(step).map(|s| &s.layers)
        };
        let vector = trajectory
            .and_then(|t| t.get(layer))
            .context("Активация донора не была захвачена")?
            .clone();
        Ok(ActivationPatch {
            source_model: run.weights_sha256.clone(),
            source_tokenizer: run.tokenizer_sha256.clone(),
            layer,
            position,
            alpha,
            input_ids: run.input_tokens.iter().map(|t| t.id).collect(),
            prefix: run.steps.iter().take(step).map(|s| s.id).collect(),
            vector,
        })
    }
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, &requested_backend())
    }
    pub fn load_on(dir: &Path, backend: &str) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        let tokenizer_bytes = std::fs::read(dir.join("tokenizer.json"))?;
        let tokenizer_hash = format!("{:x}", Sha256::digest(&tokenizer_bytes));
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes).map_err(|e| anyhow!("{e}"))?;
        let files = crate::weights::WeightFiles::from_dir(dir)?;
        let (device, backend) = device_for(backend)?;
        let (weights, fingerprint) = files.load(&device)?;
        if let Ok(expected) = std::fs::read_to_string(dir.join("sha256.txt")) {
            ensure!(
                expected.trim().eq_ignore_ascii_case(&fingerprint),
                "SHA-256 весов не совпал"
            );
        }
        let mut eos: Vec<_> = ["<|im_end|>", "<|endoftext|>"]
            .into_iter()
            .filter_map(|s| tokenizer.token_to_id(s))
            .collect();
        ensure!(
            tokenizer.token_to_id("<|im_start|>").is_some()
                && tokenizer.token_to_id("<|im_end|>").is_some(),
            "Модель должна иметь токены ChatML <|im_start|> и <|im_end|>"
        );
        if let Some(id) = config.eos_token_id.filter(|id| !eos.contains(id)) {
            eos.push(id);
        }
        let model = Model::from_builder(config, weights, device)?;
        Ok(Self {
            model_dir: dir.canonicalize()?,
            model,
            tokenizer,
            eos,
            fingerprint,
            tokenizer_hash,
            backend,
            concepts: HashMap::new(),
            adapter_sha256: None,
        })
    }

    pub fn use_adapter(&mut self, adapter: Option<&crate::training::Adapter>) -> Result<()> {
        if let Some(a) = adapter {
            ensure!(
                a.weights == self.fingerprint && a.tokenizer == self.tokenizer_hash,
                "LoRA относится к другим весам или токенизатору"
            );
        }
        let digest = adapter.map(crate::training::fingerprint).transpose()?;
        if digest != self.adapter_sha256 {
            self.model.install_adapter(adapter)?;
            self.adapter_sha256 = digest;
        }
        Ok(())
    }

    pub fn prompt_tokens(&self, prompt: &str) -> Result<usize> {
        Ok(encoded(&self.tokenizer, &self.chat_input(prompt))?.len())
    }

    fn chat_input(&self, prompt: &str) -> String {
        let prefix = chat_prefix(&self.model.config);
        format!("{prefix}{prompt}{ASSISTANT}")
    }

    pub fn training_backend(&self) -> Result<&str> {
        match self.backend.as_str() {
            "cpu" => Ok("cpu"),
            "cuda" => Ok("cuda:0"),
            s if s.starts_with("cuda:") => Ok(s),
            _ => anyhow::bail!("Multilayer training currently supports CPU and CUDA"),
        }
    }
    pub fn training_sequence(&self, prompt: &str, answer: &str) -> Result<(Vec<u32>, usize)> {
        let prefix = self.chat_input(prompt);
        let prefix_ids = encoded(&self.tokenizer, &prefix)?;
        let full = encoded(&self.tokenizer, &format!("{prefix}{answer}<|im_end|>"))?;
        let ids = full.get_ids();
        let start = prefix_ids.len();
        ensure!(
            start > 0
                && ids.starts_with(prefix_ids.get_ids())
                && ids.len() > start
                && ids.len() <= 512
                && ids.len() - start <= 128,
            "Training example exceeds token limits or changes prompt boundary"
        );
        Ok((ids.to_vec(), start))
    }
    pub fn training_features(
        &self,
        prompt: &str,
        answer: &str,
    ) -> Result<Vec<crate::training::Example>> {
        let prefix = self.chat_input(prompt);
        let prefix_ids = encoded(&self.tokenizer, &prefix)?;
        let full = encoded(&self.tokenizer, &format!("{prefix}{answer}<|im_end|>"))?;
        let ids = full.get_ids();
        let start = prefix_ids.len();
        ensure!(
            start > 0
                && ids.starts_with(prefix_ids.get_ids())
                && ids.len() > start
                && ids.len() <= 512
                && ids.len() - start <= 128,
            "Пример обучения превышает 512 токенов всего или 128 токенов ответа, либо нарушает границу шаблона"
        );
        let intervention = Intervention {
            layer: 0,
            scale: None,
            shift: None,
            attention_keys: vec![],
            attention_boost: 1.0,
        };
        let mut cache = self.model.new_cache();
        let run = self
            .model
            .forward(ids, 0, &mut cache, Capture::All, false, &intervention)?;
        let hidden = self.model.config.hidden_size;
        let count = ids.len() - start;
        let states: Vec<_> = run.states[start - 1..ids.len() - 1]
            .iter()
            .flat_map(|layers| layers.last().expect("has decoder layers").iter().copied())
            .collect();
        let state = Tensor::from_vec(states, (count, hidden), &self.model.device)?;
        let normalized = self.model.normalized(&state)?;
        let norm_rows = normalized.to_vec2::<f32>()?;
        let logits = self.model.frozen_logits(&normalized)?.to_vec2::<f32>()?;
        Ok(norm_rows
            .into_iter()
            .zip(logits)
            .zip(&ids[start..])
            .map(|((x, frozen_logits), &token)| crate::training::Example {
                x,
                frozen_logits,
                token: token as usize,
            })
            .collect())
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        settings: Settings,
        cancelled: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<Run> {
        self.forward_run(prompt, settings, RunControl::default(), cancelled, on_text)
    }

    pub fn generate_controlled(
        &mut self,
        prompt: &str,
        settings: Settings,
        cancelled: &AtomicBool,
        controller: &Controller,
        notify: &dyn Fn(Paused),
        on_text: impl FnMut(&str),
    ) -> Result<Run> {
        self.forward_run(
            prompt,
            settings,
            RunControl {
                debug: Some((controller, notify)),
                ..Default::default()
            },
            cancelled,
            on_text,
        )
    }

    pub fn replay(
        &mut self,
        run: &Run,
        cancelled: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<Run> {
        ensure!(
            run.adapter_sha256 == self.adapter_sha256,
            "Для повторения нужен исходный LoRA-адаптер"
        );
        ensure!(
            run.weights_sha256 == self.fingerprint && run.tokenizer_sha256 == self.tokenizer_hash,
            "Для повтора откройте исходные веса и токенизатор"
        );
        let tokens = encoded(&self.tokenizer, &self.chat_input(&run.prompt))?;
        ensure!(
            tokens
                .get_ids()
                .iter()
                .copied()
                .eq(run.input_tokens.iter().map(|t| t.id)),
            "Шаблон чата изменил входные токены с момента записи"
        );
        self.forward_run(
            &run.prompt,
            run.settings.clone(),
            RunControl {
                saved_shift: Some(run.applied_shift.clone()),
                edits: run.edits.clone(),
                ..Default::default()
            },
            cancelled,
            on_text,
        )
    }

    pub fn attention(
        &mut self,
        run: &Run,
        layer: usize,
        position: usize,
        cancel: &AtomicBool,
    ) -> Result<AttentionProbe> {
        ensure!(
            run.weights_sha256 == self.fingerprint && run.tokenizer_sha256 == self.tokenizer_hash,
            "Откройте те же веса и токенизатор, чтобы повторить трассу внимания"
        );
        ensure!(
            layer < self.model.config.num_hidden_layers
                && position < run.input_tokens.len() + run.steps.len(),
            "Запрошенная позиция отсутствует"
        );
        let keys = run
            .input_tokens
            .iter()
            .map(|t| t.piece.clone())
            .chain(run.steps.iter().map(|s| s.piece.clone()))
            .take(position + 1)
            .collect();
        let mut probe = AttentionProbe {
            layer,
            position,
            kv_heads: self.model.config.num_key_value_heads,
            rows: vec![],
            keys,
        };
        let mut settings = run.settings.clone();
        settings.max_tokens = position
            .saturating_sub(run.input_tokens.len())
            .saturating_add(2)
            .min(settings.max_tokens);
        settings.inspect_prompt = false;
        settings.forced = run
            .steps
            .iter()
            .take(settings.max_tokens)
            .map(|s| s.id)
            .collect();
        self.forward_run(
            &run.prompt,
            settings,
            RunControl {
                saved_shift: Some(run.applied_shift.clone()),
                edits: run.edits.clone(),
                attention: Some(&mut probe),
                ..Default::default()
            },
            cancel,
            |_| {},
        )?;
        ensure!(
            !probe.rows.is_empty(),
            "Запрошенная позиция не была достигнута при повторе"
        );
        Ok(probe)
    }

    fn forward_run(
        &mut self,
        prompt: &str,
        settings: Settings,
        mut control: RunControl<'_>,
        cancelled: &AtomicBool,
        mut on_text: impl FnMut(&str),
    ) -> Result<Run> {
        ensure!(!prompt.trim().is_empty(), "Введите промпт");
        ensure!(
            settings.max_tokens > 0 && settings.max_tokens <= 128,
            "Допустимо от 1 до 128 новых токенов"
        );
        ensure!(
            settings.layer < self.model.config.num_hidden_layers,
            "Неверный номер слоя"
        );
        ensure!(
            settings.strength.is_finite() && settings.strength.abs() <= 5.0,
            "Недопустимый вес"
        );
        ensure!(
            (1.0..=5.0).contains(&settings.boost),
            "Недопустимое усиление внимания"
        );
        let e = encoded(&self.tokenizer, &self.chat_input(prompt))?;
        let ids = e.get_ids();
        ensure!(
            settings.forced.len() <= settings.max_tokens
                && settings
                    .forced
                    .iter()
                    .all(|&id| (id as usize) < self.model.config.vocab_size),
            "Фиксированная последовательность не совпадает с форматом модели"
        );
        ensure!(
            settings
                .observe_token
                .is_none_or(|id| (id as usize) < self.model.config.vocab_size),
            "Токена нет в словаре модели"
        );
        let mut sampler = Sampler::new(settings.sampling.clone(), ids)?;
        ensure!(
            ids.len() <= 512,
            "Контекст с шаблоном должен помещаться в 512 токенов"
        );
        let attention_keys = settings.boost_bytes.map_or_else(Vec::new, |(left, right)| {
            let prefix_len = chat_prefix(&self.model.config).len();
            let left = left.saturating_add(prefix_len);
            let right = right.saturating_add(prefix_len);
            e.get_offsets()
                .iter()
                .enumerate()
                .filter_map(|(i, &(start, end))| {
                    (start < right && end > left && start < end).then_some(i)
                })
                .collect()
        });
        let h = self.model.config.hidden_size;
        if let Some(patch) = &settings.patch {
            ensure!(
                patch.source_model == self.fingerprint
                    && patch.source_tokenizer == self.tokenizer_hash
                    && patch.input_ids == ids
                    && patch.layer < self.model.config.num_hidden_layers
                    && patch.vector.len() == h
                    && patch.vector.iter().all(|v| v.is_finite())
                    && (0.0..=1.0).contains(&patch.alpha),
                "Activation patch несовместим с моделью или входом"
            );
            ensure!(
                patch.position < ids.len() + settings.max_tokens,
                "Позиция patch вне текущего контекста"
            );
            let prefix_len = (patch.position + 1).saturating_sub(ids.len());
            ensure!(
                prefix_len == patch.prefix.len()
                    && prefix_len < settings.max_tokens
                    && (prefix_len == 0 || settings.forced.starts_with(&patch.prefix)),
                "Для patch должен совпадать префикс токенов"
            );
            control.patch = Some(patch.clone());
        }
        let applied_shift = match control.saved_shift.take() {
            Some(vector) => vector,
            None => {
                let mut weights = settings.mix.clone();
                if settings.strength != 0.0 {
                    weights.insert(settings.concept.clone(), settings.strength);
                }
                let mut result = None;
                for (name, weight) in weights {
                    ensure!(
                        weight.is_finite() && weight.abs() <= 5.0,
                        "Недопустимый вес концепта {name}"
                    );
                    if weight == 0.0 {
                        continue;
                    }
                    let concept = self.get_concept(&name, settings.layer, cancelled)?;
                    result
                        .get_or_insert_with(|| vec![0.0_f32; h])
                        .iter_mut()
                        .zip(concept.vector)
                        .for_each(|(a, b)| *a += b * weight);
                }
                result
            }
        };
        ensure!(
            applied_shift
                .as_ref()
                .is_none_or(|v| v.len() == h && v.iter().all(|x| x.is_finite())),
            "Неверная ширина или значения контрольного вектора"
        );
        let device = &self.model.device;
        let shift = applied_shift
            .as_ref()
            .map(|v| Tensor::from_slice(v, h, device))
            .transpose()?;
        let scale = if settings.muted.is_empty() {
            None
        } else {
            let mut mask = vec![1.0_f32; h];
            for &i in &settings.muted {
                *mask
                    .get_mut(i)
                    .context("Номер координаты вне выбранного слоя")? = 0.0;
            }
            Some(Tensor::from_vec(mask, h, device)?)
        };
        let intervention = Intervention {
            layer: settings.layer,
            shift,
            scale,
            attention_keys,
            attention_boost: settings.boost,
        };
        ensure!(!cancelled.load(Ordering::Relaxed), "Прогон отменён");
        let start = Instant::now();
        if self.model.device.is_cpu() {
            control
                .profile
                .resize(self.model.config.num_hidden_layers, LayerTiming::default());
        }
        let mut cache = self.model.new_cache();
        let capture = if settings.inspect_prompt {
            Capture::All
        } else {
            Capture::Last
        };
        let mut forward = observed_forward(
            &self.model,
            ids,
            0,
            0,
            &mut cache,
            capture,
            &intervention,
            &mut control,
        )?;
        let prompt_layers = settings.inspect_prompt.then(|| forward.states.clone());
        let mut steps = Vec::new();
        let mut generated = Vec::new();
        let mut stop = "Лимит токенов".to_owned();
        let mut first_token_ms = 0;
        for i in 0..settings.max_tokens {
            if cancelled.load(Ordering::Relaxed) {
                stop = "Остановлено".into();
                break;
            }
            let logits = forward
                .logits
                .take()
                .context("Нет логитов прогона")?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            let (id, sampling_probability) = if let Some(&id) = settings.forced.get(i) {
                (id, None)
            } else {
                sampler.next(&logits)?
            };
            sampler.record(id);
            let mut observed = vec![id];
            if let Some(target) = settings.observe_token.filter(|&token| token != id) {
                observed.push(target);
            }
            let (mut choices, entropy) = distribution(&logits, &self.tokenizer, &observed)?;
            let ranking: Vec<_> = choices[..5].iter().map(|choice| choice.id).collect();
            let mut position_in_choices = 0;
            choices.retain(|c| {
                position_in_choices += 1;
                position_in_choices <= 5 || !ranking.contains(&c.id)
            });
            let best = &choices[0];
            let piece = choices
                .iter()
                .find(|c| c.id == id)
                .context("Не найден выбранный токен")?
                .piece
                .clone();
            let position = ids.len() + i - 1;
            let margin = best.logit - choices[1].logit;
            if i == 0 {
                first_token_ms = start.elapsed().as_millis() as u64;
            }
            steps.push(Step {
                id,
                piece,
                context_position: position,
                entropy,
                margin,
                sampling_probability,
                choices,
                layers: forward.states.pop().context("Нет активаций для шага")?,
            });
            generated.push(id);
            if let Some((debug, notify)) = control.debug {
                debug.checkpoint(
                    Location {
                        step: i,
                        token_position: position,
                        layer: self.model.config.num_hidden_layers - 1,
                        stage: Stage::Token,
                    },
                    || Ok(vec![]),
                    Some(id),
                    notify,
                )?;
            }
            if self.eos.contains(&id) {
                stop = "Конец ответа".into();
                break;
            }
            on_text(&self.decode(&generated));
            if i + 1 < settings.max_tokens {
                forward = observed_forward(
                    &self.model,
                    &[id],
                    position + 1,
                    i + 1,
                    &mut cache,
                    Capture::Last,
                    &intervention,
                    &mut control,
                )?;
            }
        }
        Ok(Run {
            prompt: prompt.into(),
            input_tokens: tokens_of(&e, &self.tokenizer),
            prompt_layers,
            steps,
            text: self.decode(&generated),
            weights_sha256: self.fingerprint.clone(),
            tokenizer_sha256: self.tokenizer_hash.clone(),
            engine: format!(
                "AdaptML {} · Candle 0.8.4 · {} · F32 · {} · batch 1",
                env!("CARGO_PKG_VERSION"),
                self.backend,
                if !settings.forced.is_empty() {
                    "Teacher-forced"
                } else if settings.sampling.temperature > 0.0 {
                    "Sampling"
                } else {
                    "Greedy"
                }
            ),
            settings,
            applied_shift,
            edits: control.edits,
            first_token_ms,
            elapsed_ms: start.elapsed().as_millis() as u64,
            layer_profile: control.profile,
            adapter_sha256: self.adapter_sha256.clone(),
            stop,
        })
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, true).unwrap_or_default()
    }

    pub fn raw_completion(&self, run: &Run, include_stop: bool) -> Result<String> {
        let ids: Vec<_> = run
            .steps
            .iter()
            .map(|s| s.id)
            .filter(|id| include_stop || !self.eos.contains(id))
            .collect();
        self.tokenizer
            .decode(&ids, false)
            .map_err(|e| anyhow::anyhow!("Decode failed: {e}"))
    }

    pub fn lens(&self, layers: &Trajectory, candidates: &[u32]) -> Result<Vec<LensRow>> {
        ensure!(!layers.is_empty(), "Нет сохранённых активаций");
        let h = self.model.config.hidden_size;
        ensure!(
            layers.iter().all(|l| l.len() == h),
            "Несовместимая ширина активации"
        );
        let flat: Vec<_> = layers.iter().flatten().copied().collect();
        let xs = Tensor::from_vec(flat, (layers.len(), h), &self.model.device)?;
        let logits = self.model.project(&xs)?.to_vec2::<f32>()?;
        logits
            .iter()
            .map(|logits| {
                let (top, _) = distribution(logits, &self.tokenizer, candidates)?;
                Ok(LensRow {
                    top: top[0].clone(),
                    candidates: top.into_iter().skip(5).collect(),
                })
            })
            .collect()
    }

    fn get_concept(&mut self, name: &str, layer: usize, cancel: &AtomicBool) -> Result<Concept> {
        let key = (name.to_owned(), layer);
        if let Some(v) = self.concepts.get(&key) {
            return Ok(v.clone());
        }
        let (_, positive, negative) = BUILTINS
            .iter()
            .find(|(n, _, _)| *n == name)
            .context("Концепт нужно создать для выбранного слоя")?;
        self.fit_concept(
            name,
            layer,
            &[positive.to_string()],
            &[negative.to_string()],
            cancel,
        )?;
        self.concepts
            .get(&key)
            .cloned()
            .context("Концепт отсутствует")
    }

    pub fn scan(
        &mut self,
        text: &str,
        layer: usize,
        cancel: &AtomicBool,
    ) -> Result<Vec<(String, f32)>> {
        let vector = self.mean_states(&[text.to_owned()], layer, cancel)?;
        let mut scores = Vec::new();
        let mut names = BUILTINS
            .iter()
            .map(|(name, _, _)| name.to_string())
            .collect::<Vec<_>>();
        names.extend(
            self.concepts
                .keys()
                .filter(|(name, l)| *l == layer && !BUILTINS.iter().any(|(b, _, _)| b == name))
                .map(|(name, _)| name.clone()),
        );
        for name in names {
            let concept = self.get_concept(&name, layer, cancel)?;
            let (cosine, _) = crate::math::distance(&vector, &concept.vector);
            scores.push((name, cosine));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(scores)
    }

    pub fn fit_concept(
        &mut self,
        name: &str,
        layer: usize,
        positive: &[String],
        negative: &[String],
        cancel: &AtomicBool,
    ) -> Result<()> {
        ensure!(layer < self.model.config.num_hidden_layers, "Неверный слой");
        let pos = self.mean_states(positive, layer, cancel)?;
        let neg = self.mean_states(negative, layer, cancel)?;
        let mut vector: Vec<_> = pos.iter().zip(neg).map(|(a, b)| a - b).collect();
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-8,
            "Примеры не образуют различимый вектор"
        );
        vector.iter_mut().for_each(|x| *x /= norm);
        self.concepts
            .insert((name.to_owned(), layer), Concept { vector, layer });
        Ok(())
    }

    pub fn quick_fix(
        &mut self,
        name: &str,
        prompt: &str,
        bad: &str,
        good: &str,
        layer: usize,
        cancel: &AtomicBool,
    ) -> Result<()> {
        ensure!(layer < self.model.config.num_hidden_layers, "Неверный слой");
        let settings = Intervention {
            layer,
            scale: None,
            shift: None,
            attention_keys: vec![],
            attention_boost: 1.0,
        };
        let response_state = |answer: &str| -> Result<Vec<f32>> {
            ensure!(!cancel.load(Ordering::Relaxed), "Расчёт отменён");
            let prefix = self.chat_input(prompt);
            let e = encoded(&self.tokenizer, &format!("{prefix}{answer}"))?;
            ensure!(e.len() <= 512, "Пара промпт/ответ слишком длинная");
            let mut cache = self.model.new_cache();
            let states = self
                .model
                .forward(e.get_ids(), 0, &mut cache, Capture::All, false, &settings)?
                .states;
            let mut avg = vec![0.0; self.model.config.hidden_size];
            let mut count = 0;
            for (p, (_, end)) in e.get_offsets().iter().enumerate() {
                if *end > prefix.len() {
                    avg.iter_mut()
                        .zip(&states[p][layer])
                        .for_each(|(a, b)| *a += b);
                    count += 1;
                }
            }
            ensure!(count > 0, "Введите ответ для сравнения");
            avg.iter_mut().for_each(|a| *a /= count as f32);
            Ok(avg)
        };
        let base = response_state(bad)?;
        let target = response_state(good)?;
        let mut vector: Vec<_> = target.iter().zip(base).map(|(g, b)| g - b).collect();
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-8,
            "Ответы дают одинаковые активации"
        );
        vector.iter_mut().for_each(|v| *v /= norm);
        self.concepts
            .insert((name.to_owned(), layer), Concept { vector, layer });
        Ok(())
    }

    fn mean_states(&self, texts: &[String], layer: usize, cancel: &AtomicBool) -> Result<Vec<f32>> {
        ensure!(
            !texts.is_empty() && texts.len() <= 12,
            "Нужно от 1 до 12 примеров"
        );
        let mut sum = vec![0.0; self.model.config.hidden_size];
        let intervention = Intervention {
            layer,
            scale: None,
            shift: None,
            attention_keys: vec![],
            attention_boost: 1.0,
        };
        for text in texts {
            ensure!(!cancel.load(Ordering::Relaxed), "Расчёт отменён");
            let e = encoded(&self.tokenizer, text)?;
            ensure!(
                (1..=256).contains(&e.len()),
                "Пример должен содержать 1–256 токенов"
            );
            let mut cache = self.model.new_cache();
            let states = self
                .model
                .forward(
                    e.get_ids(),
                    0,
                    &mut cache,
                    Capture::Last,
                    false,
                    &intervention,
                )?
                .states;
            for (acc, value) in sum.iter_mut().zip(&states[0][layer]) {
                *acc += value;
            }
        }
        sum.iter_mut().for_each(|v| *v /= texts.len() as f32);
        Ok(sum)
    }
}

#[allow(clippy::too_many_arguments)]
fn observed_forward(
    model: &Model,
    ids: &[u32],
    offset: usize,
    step: usize,
    cache: &mut [Option<(Tensor, Tensor)>],
    capture: Capture,
    intervention: &Intervention,
    control: &mut RunControl<'_>,
) -> Result<Forward> {
    if control.debug.is_none()
        && control.attention.is_none()
        && control.edits.is_empty()
        && control.patch.is_none()
        && control.profile.is_empty()
    {
        return model.forward(ids, offset, cache, capture, true, intervention);
    }
    let position = offset + ids.len() - 1;
    let mut previous: Option<Instant> = None;
    model.forward_traced(
        ids,
        offset,
        cache,
        capture,
        true,
        intervention,
        |layer, stage, tensor| {
            if let (Some(prior), Some(profile)) = (
                previous.filter(|_| stage != Stage::Input),
                control.profile.get_mut(layer),
            ) {
                profile.account(stage, prior.elapsed().as_micros() as u64);
            }
            let result = (|| -> Result<Option<Tensor>> {
                if stage == Stage::AttentionWeights {
                    if let Some(probe) = control.attention.as_mut() {
                        if probe.layer == layer && (offset..=position).contains(&probe.position) {
                            let (_, heads, _, keys) = tensor.dims4()?;
                            probe.rows = tensor
                                .narrow(2, probe.position - offset, 1)?
                                .reshape((heads, keys))?
                                .to_vec2::<f32>()?;
                            probe
                                .rows
                                .iter_mut()
                                .for_each(|row| row.truncate(probe.position + 1));
                        }
                    }
                    return Ok(None);
                }
                let patched = if let Some(patch) = control.patch.as_ref().filter(|p| {
                    stage == Stage::Output
                        && p.layer == layer
                        && (offset..=position).contains(&p.position)
                }) {
                    let i = patch.position - offset;
                    let row = tensor.narrow(1, i, 1)?;
                    let h = model.config.hidden_size;
                    let reference = Tensor::from_slice(&patch.vector, (1, 1, h), &model.device)?;
                    let mixed = if patch.alpha == 1.0 {
                        reference
                    } else {
                        ((row * f64::from(1.0 - patch.alpha))?
                            + (reference * f64::from(patch.alpha))?)?
                    };
                    Some(tensor.slice_assign(&[0..1, i..i + 1, 0..h], &mixed)?)
                } else {
                    None
                };
                let tensor = patched.as_ref().unwrap_or(tensor);
                let last = || -> Result<Vec<f32>> {
                    Ok(tensor
                        .narrow(1, ids.len() - 1, 1)?
                        .flatten_all()?
                        .to_vec1::<f32>()?)
                };
                let mut edits = Vec::new();
                if stage == Stage::Output {
                    edits.extend(
                        control
                            .edits
                            .iter()
                            .filter(|e| {
                                e.layer == layer
                                    && e.location_step == step
                                    && e.token_position == position
                            })
                            .cloned(),
                    );
                }
                if let Some((debug, notify)) = control.debug {
                    let added = debug.checkpoint(
                        Location {
                            step,
                            token_position: position,
                            layer,
                            stage,
                        },
                        last,
                        None,
                        notify,
                    )?;
                    control.edits.extend(added.iter().cloned());
                    edits.extend(added);
                }
                if edits.is_empty() {
                    return Ok(patched);
                }
                let mut row = last()?;
                for edit in edits {
                    ensure!(
                        edit.value.is_finite() && edit.value.abs() <= 1.0e6,
                        "Недопустимое значение в трассе правок"
                    );
                    *row.get_mut(edit.coordinate)
                        .context("Координата правки вне слоя")? = edit.value;
                }
                let replacement =
                    Tensor::from_vec(row, (1, 1, model.config.hidden_size), &model.device)?;
                let joined = if ids.len() == 1 {
                    replacement
                } else {
                    Tensor::cat(&[&tensor.narrow(1, 0, ids.len() - 1)?, &replacement], 1)?
                };
                Ok(Some(joined))
            })();
            if !control.profile.is_empty() {
                previous = Some(Instant::now());
            }
            result
        },
    )
}

fn distribution(
    logits: &[f32],
    tokenizer: &Tokenizer,
    candidates: &[u32],
) -> Result<(Vec<Choices>, f32)> {
    ensure!(
        logits.len() >= 5 && logits.iter().all(|v| v.is_finite()),
        "Некорректные логиты"
    );
    let mut best = Vec::<usize>::with_capacity(6);
    for id in 0..logits.len() {
        let index = best.partition_point(|&other| logits[other] >= logits[id]);
        if index < 5 {
            best.insert(index, id);
            best.truncate(5);
        }
    }
    let max = f64::from(logits[best[0]]);
    let mut z = 0.0;
    let mut weighted = 0.0;
    for &logit in logits {
        let diff = f64::from(logit) - max;
        let exp = diff.exp();
        z += exp;
        weighted += exp * diff;
    }
    let entropy = (z.ln() - weighted / z) as f32;
    best.extend(
        candidates
            .iter()
            .map(|&id| id as usize)
            .filter(|&id| id < logits.len()),
    );
    let choices = best
        .into_iter()
        .map(|id| {
            let piece = tokenizer
                .decode(&[id as u32], false)
                .ok()
                .filter(|s| !s.contains('�') && !s.is_empty())
                .or_else(|| tokenizer.id_to_token(id as u32))
                .unwrap_or_else(|| format!("#{id}"));
            Choices {
                id: id as u32,
                piece,
                logit: logits[id],
                probability: ((f64::from(logits[id]) - max).exp() / z) as f32,
            }
        })
        .collect();
    Ok((choices, entropy))
}

pub fn export_vector(run: &Run, path: &Path) -> Result<()> {
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    let vector = run
        .applied_shift
        .as_ref()
        .context("На прогоне не применялся Steering")?;
    let data: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tensor = TensorView::new(Dtype::F32, vec![vector.len()], &data)?;
    let fields = BTreeMap::from([
        ("layer".to_owned(), run.settings.layer.to_string()),
        ("model_sha256".to_owned(), run.weights_sha256.clone()),
        ("hook".to_owned(), "decoder.output".to_owned()),
    ]);
    serialize_to_file(
        [("control_vector", tensor)],
        &Some(fields.into_iter().collect()),
        path,
    )?;
    Ok(())
}
