use crate::debugger::Stage;
use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    rope_interleaved: bool,
    rope_scaling: Option<serde_json::Value>,
    head_dim: Option<usize>,
    pub eos_token_id: Option<u32>,
}

impl Config {
    pub fn from_dir(path: &Path) -> Result<Self> {
        let cfg: Self = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        ensure!(
            matches!(cfg.model_type.as_str(), "qwen2" | "llama")
                && cfg.hidden_act == "silu"
                && !cfg.use_sliding_window
                && !cfg.mlp_bias
                && !cfg.rope_interleaved
                && cfg.rope_scaling.is_none()
                && (cfg.model_type != "llama" || !cfg.attention_bias),
            "Поддерживаются Qwen2/Qwen2.5 и совместимый Llama ChatML с SiLU и полным вниманием"
        );
        ensure!(
            cfg.num_hidden_layers > 0
                && cfg.hidden_size > 0
                && cfg.num_key_value_heads > 0
                && cfg.num_attention_heads > 0
                && cfg.hidden_size % cfg.num_attention_heads == 0
                && cfg.num_attention_heads % cfg.num_key_value_heads == 0
                && (cfg.hidden_size / cfg.num_attention_heads) % 2 == 0
                && cfg
                    .head_dim
                    .is_none_or(|d| d == cfg.hidden_size / cfg.num_attention_heads),
            "Некорректная геометрия модели"
        );
        Ok(cfg)
    }
}

pub struct Intervention {
    pub layer: usize,
    pub scale: Option<Tensor>,
    pub shift: Option<Tensor>,
    pub attention_keys: Vec<usize>,
    pub attention_boost: f32,
}

pub enum Capture {
    None,
    All,
    Last,
}

pub struct Forward {
    pub states: Vec<Vec<Vec<f32>>>,
    pub logits: Option<Tensor>,
}

#[derive(Clone)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

#[derive(Clone)]
struct Layer {
    attn: Attention,
    pre: RmsNorm,
    post: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(config: &Config, v: VarBuilder<'_>) -> candle_core::Result<Self> {
        let h = config.hidden_size;
        let kv = config.num_key_value_heads * h / config.num_attention_heads;
        let m = config.intermediate_size;
        let a = v.pp("self_attn");
        let p = v.pp("mlp");
        let qkv = if config.model_type == "qwen2" {
            candle_nn::linear
        } else {
            candle_nn::linear_no_bias
        };
        Ok(Self {
            attn: Attention {
                q: qkv(h, h, a.pp("q_proj"))?,
                k: qkv(h, kv, a.pp("k_proj"))?,
                v: qkv(h, kv, a.pp("v_proj"))?,
                o: candle_nn::linear_no_bias(h, h, a.pp("o_proj"))?,
            },
            pre: candle_nn::rms_norm(h, config.rms_norm_eps, v.pp("input_layernorm"))?,
            post: candle_nn::rms_norm(h, config.rms_norm_eps, v.pp("post_attention_layernorm"))?,
            gate: candle_nn::linear_no_bias(h, m, p.pp("gate_proj"))?,
            up: candle_nn::linear_no_bias(h, m, p.pp("up_proj"))?,
            down: candle_nn::linear_no_bias(m, h, p.pp("down_proj"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cache: &mut Option<(Tensor, Tensor)>,
        ctx: &AttentionContext<'_>,
        observe: &mut impl FnMut(Stage, &Tensor) -> Result<Option<Tensor>>,
    ) -> Result<Tensor> {
        let a = self.pre.forward(x)?;
        observe(Stage::InputNorm, &a)?;
        let q = ctx.split(self.attn.q.forward(&a)?, ctx.config.num_attention_heads)?;
        let k = ctx.split(self.attn.k.forward(&a)?, ctx.config.num_key_value_heads)?;
        let v = ctx.split(self.attn.v.forward(&a)?, ctx.config.num_key_value_heads)?;
        let q = candle_nn::rotary_emb::rope(&q, ctx.cos, ctx.sin)?;
        let k = candle_nn::rotary_emb::rope(&k, ctx.cos, ctx.sin)?;
        let (k, v) = match cache.as_ref() {
            Some((prior_k, prior_v)) => (
                Tensor::cat(&[prior_k, &k], 2)?,
                Tensor::cat(&[prior_v, &v], 2)?,
            ),
            None => (k, v),
        };
        let keys = ctx.expand_kv(&k)?;
        let values = ctx.expand_kv(&v)?;
        *cache = Some((k, v));

        let mut scores = (q.matmul(&keys.transpose(2, 3)?)? / (ctx.head_dim as f64).sqrt())?;
        if let Some(mask) = ctx.mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probabilities = candle_nn::ops::softmax_last_dim(&scores)?;
        observe(Stage::AttentionWeights, &probabilities)?;
        let mixed = probabilities.matmul(&values)?;
        let mixed = mixed
            .transpose(1, 2)?
            .reshape((1, ctx.len, ctx.config.hidden_size))?;
        let attention = self.attn.o.forward(&mixed)?;
        observe(Stage::Attention, &attention)?;
        let residual = (x + attention)?;
        observe(Stage::Residual, &residual)?;
        let h = self.post.forward(&residual)?;
        observe(Stage::PostNorm, &h)?;
        let gated = (candle_nn::ops::silu(&self.gate.forward(&h)?)? * self.up.forward(&h)?)?;
        let mlp = self.down.forward(&gated)?;
        observe(Stage::Mlp, &mlp)?;
        Ok((residual + mlp)?)
    }
}

struct AttentionContext<'a> {
    config: &'a Config,
    len: usize,
    head_dim: usize,
    cos: &'a Tensor,
    sin: &'a Tensor,
    mask: Option<&'a Tensor>,
}

impl AttentionContext<'_> {
    fn split(&self, x: Tensor, heads: usize) -> candle_core::Result<Tensor> {
        x.reshape((1, self.len, heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn expand_kv(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (_, kv, len, head) = x.dims4()?;
        let heads = self.config.num_attention_heads;
        x.unsqueeze(2)?
            .broadcast_as((1, kv, heads / kv, len, head))?
            .contiguous()?
            .reshape((1, heads, len, head))
    }
}

pub struct Model {
    pub config: Config,
    embedding: Embedding,
    layers: Vec<Layer>,
    base_layers: Vec<Layer>,
    final_norm: RmsNorm,
    head: Linear,
    sin: Tensor,
    cos: Tensor,
    pub device: Device,
    adapter: Option<(Tensor, Tensor, f64)>,
}

impl Model {
    pub fn load(config: Config, weights: Vec<u8>, device: Device) -> Result<Self> {
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &device)?;
        Self::from_builder(config, vb, device)
    }

    pub fn from_builder(config: Config, vb: VarBuilder<'_>, device: Device) -> Result<Self> {
        let m = vb.pp("model");
        let embedding =
            candle_nn::embedding(config.vocab_size, config.hidden_size, m.pp("embed_tokens"))?;
        let head = if vb.contains_tensor("lm_head.weight") {
            candle_nn::linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?
        } else {
            Linear::new(embedding.embeddings().clone(), None)
        };
        let layers: Vec<Layer> = (0..config.num_hidden_layers)
            .map(|i| Layer::load(&config, m.pp("layers").pp(i)))
            .collect::<candle_core::Result<_>>()?;
        let final_norm =
            candle_nn::rms_norm(config.hidden_size, config.rms_norm_eps, m.pp("norm"))?;
        let head_dim = config.hidden_size / config.num_attention_heads;
        let half = head_dim / 2;
        let context = config.max_position_embeddings.min(4096);
        let mut angles = Vec::with_capacity(context * half);
        for pos in 0..context {
            for i in 0..half {
                angles.push(
                    pos as f32
                        * (1.0 / config.rope_theta.powf((2 * i) as f64 / head_dim as f64)) as f32,
                );
            }
        }
        let angles = Tensor::from_vec(angles, (context, half), &device)?;
        Ok(Self {
            config,
            embedding,
            base_layers: layers.clone(),
            layers,
            final_norm,
            head,
            sin: angles.sin()?,
            cos: angles.cos()?,
            device,
            adapter: None,
        })
    }

    pub fn new_cache(&self) -> Vec<Option<(Tensor, Tensor)>> {
        vec![None; self.layers.len()]
    }

    pub fn project(&self, state: &Tensor) -> Result<Tensor> {
        let state = self.normalized(state)?;
        let base = self.frozen_logits(&state)?;
        if let Some((a, b, scale)) = &self.adapter {
            Ok((base + (state.matmul(a)?.matmul(b)? * *scale)?)?)
        } else {
            Ok(base)
        }
    }

    pub fn normalized(&self, state: &Tensor) -> Result<Tensor> {
        Ok(self.final_norm.forward(state)?)
    }

    pub fn frozen_logits(&self, state: &Tensor) -> Result<Tensor> {
        Ok(self.head.forward(state)?)
    }

    pub fn merged_head(&self, adapter: &crate::training::Adapter) -> Result<Tensor> {
        adapter.validate()?;
        ensure!(
            adapter.hidden == self.config.hidden_size && adapter.vocab == self.config.vocab_size,
            "Размеры адаптера не совпадают с выходной матрицей"
        );
        let a = Tensor::from_slice(&adapter.a, (adapter.rank, adapter.hidden), &Device::Cpu)?;
        let b = Tensor::from_slice(&adapter.b, (adapter.vocab, adapter.rank), &Device::Cpu)?;
        let delta = (b.matmul(&a)? * (f64::from(adapter.alpha) / adapter.rank as f64))?;
        Ok((self.head.weight().to_device(&Device::Cpu)? + delta)?)
    }

    fn module<'a>(layers: &'a mut [Layer], name: &str) -> Result<&'a mut Linear> {
        let parts: Vec<_> = name.split('.').collect();
        ensure!(parts.len() == 5, "Invalid module name");
        let layer = layers
            .get_mut(parts[2].parse::<usize>()?)
            .context("Layer out of range")?;
        Ok(match (parts[3], parts[4]) {
            ("self_attn", "q_proj") => &mut layer.attn.q,
            ("self_attn", "k_proj") => &mut layer.attn.k,
            ("self_attn", "v_proj") => &mut layer.attn.v,
            ("self_attn", "o_proj") => &mut layer.attn.o,
            ("mlp", "gate_proj") => &mut layer.gate,
            ("mlp", "up_proj") => &mut layer.up,
            ("mlp", "down_proj") => &mut layer.down,
            _ => bail!("Unknown module"),
        })
    }
    pub fn merged_module(
        &self,
        adapter: &crate::training::Adapter,
        m: &crate::training::ModuleAdapter,
    ) -> Result<Tensor> {
        let mut base = self.base_layers.clone();
        let linear = Self::module(&mut base, &m.name)?;
        ensure!(
            linear.weight().dims() == [m.output, m.input],
            "LoRA dimensions mismatch"
        );
        let a = Tensor::from_slice(&m.a, (adapter.rank, m.input), &Device::Cpu)?;
        let b = Tensor::from_slice(&m.b, (m.output, adapter.rank), &Device::Cpu)?;
        Ok((linear.weight().to_device(&Device::Cpu)?
            + (b.matmul(&a)? * (adapter.alpha as f64 / adapter.rank as f64))?)?)
    }
    pub fn install_adapter(&mut self, adapter: Option<&crate::training::Adapter>) -> Result<()> {
        let mut layers = self.base_layers.clone();
        if let Some(a) = adapter {
            a.validate()?;
            for m in &a.modules {
                let linear = Self::module(&mut layers, &m.name)?;
                ensure!(
                    linear.weight().dims() == [m.output, m.input],
                    "LoRA dimensions mismatch"
                );
                let down = Tensor::from_slice(&m.a, (a.rank, m.input), &self.device)?;
                let up = Tensor::from_slice(&m.b, (m.output, a.rank), &self.device)?;
                let weight =
                    (linear.weight() + (up.matmul(&down)? * (a.alpha as f64 / a.rank as f64))?)?;
                *linear = Linear::new(weight, linear.bias().cloned());
            }
        }
        self.adapter = if let Some(a) = adapter {
            a.validate()?;
            ensure!(
                a.hidden == self.config.hidden_size && a.vocab == self.config.vocab_size,
                "Размеры LoRA не совпадают с моделью"
            );
            let down = Tensor::from_slice(&a.a, (a.rank, a.hidden), &self.device)?
                .t()?
                .contiguous()?;
            let up = Tensor::from_slice(&a.b, (a.vocab, a.rank), &self.device)?
                .t()?
                .contiguous()?;
            Some((down, up, f64::from(a.alpha) / a.rank as f64))
        } else {
            None
        };
        self.layers = layers;
        Ok(())
    }

    pub fn forward(
        &self,
        ids: &[u32],
        offset: usize,
        cache: &mut [Option<(Tensor, Tensor)>],
        capture: Capture,
        want_logits: bool,
        intervention: &Intervention,
    ) -> Result<Forward> {
        self.forward_traced(
            ids,
            offset,
            cache,
            capture,
            want_logits,
            intervention,
            |_, _, _| Ok(None),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_traced(
        &self,
        ids: &[u32],
        offset: usize,
        cache: &mut [Option<(Tensor, Tensor)>],
        capture: Capture,
        want_logits: bool,
        intervention: &Intervention,
        mut observe: impl FnMut(usize, Stage, &Tensor) -> Result<Option<Tensor>>,
    ) -> Result<Forward> {
        let len = ids.len();
        if len == 0 || offset + len > self.sin.dim(0)? {
            bail!("Вход пуст или превосходит размер контекста");
        }
        ensure!(
            cache.len() == self.layers.len(),
            "Размер KV-кеша не совпадает с архитектурой"
        );
        let cos = self.cos.narrow(0, offset, len)?;
        let sin = self.sin.narrow(0, offset, len)?;
        let mask = self.mask(len, offset, intervention)?;
        let mut x = self
            .embedding
            .forward(&Tensor::from_slice(ids, (1, len), &self.device)?)?;
        let mut states = match capture {
            Capture::None => Vec::new(),
            Capture::Last => vec![Vec::with_capacity(self.layers.len())],
            Capture::All => vec![Vec::with_capacity(self.layers.len()); len],
        };
        let mut ctx = AttentionContext {
            config: &self.config,
            len,
            head_dim: self.config.hidden_size / self.config.num_attention_heads,
            cos: &cos,
            sin: &sin,
            mask: None,
        };
        let causal =
            if !intervention.attention_keys.is_empty() && intervention.attention_boost != 1.0 {
                self.mask(
                    len,
                    offset,
                    &Intervention {
                        attention_keys: vec![],
                        attention_boost: 1.0,
                        layer: 0,
                        scale: None,
                        shift: None,
                    },
                )?
            } else {
                mask.clone()
            };

        for (i, (layer, cache)) in self.layers.iter().zip(cache).enumerate() {
            ctx.mask = if i == intervention.layer {
                mask.as_ref()
            } else {
                causal.as_ref()
            };
            observe(i, Stage::Input, &x)?;
            x = layer
                .forward(&x, cache, &ctx, &mut |stage, tensor| {
                    observe(i, stage, tensor)
                })
                .with_context(|| format!("Слой {i}"))?;
            if i == intervention.layer {
                if let Some(shift) = intervention.shift.as_ref() {
                    x = x.broadcast_add(shift)?;
                }
                if let Some(scale) = intervention.scale.as_ref() {
                    x = x.broadcast_mul(scale)?;
                }
            }
            if let Some(replacement) = observe(i, Stage::Output, &x)? {
                x = replacement;
            }
            if !states.is_empty() {
                let frame = if matches!(capture, Capture::Last) {
                    x.narrow(1, len - 1, 1)?
                } else {
                    x.clone()
                };
                for (out, row) in states.iter_mut().zip(frame.squeeze(0)?.to_vec2::<f32>()?) {
                    out.push(row);
                }
            }
        }
        let logits = if want_logits {
            Some(
                self.project(
                    &x.narrow(1, len - 1, 1)?
                        .reshape((1, self.config.hidden_size))?,
                )?,
            )
        } else {
            None
        };
        Ok(Forward { states, logits })
    }

    fn mask(&self, len: usize, offset: usize, edit: &Intervention) -> Result<Option<Tensor>> {
        let boosted = edit.attention_boost != 1.0 && !edit.attention_keys.is_empty();
        if len == 1 && !boosted {
            return Ok(None);
        }
        let keys = offset + len;
        let mut values = Vec::with_capacity(len * keys);
        let amount = edit.attention_boost.ln();
        for row in 0..len {
            for key in 0..keys {
                values.push(if key > offset + row {
                    f32::NEG_INFINITY
                } else if boosted && edit.attention_keys.contains(&key) {
                    amount
                } else {
                    0.0
                });
            }
        }
        Ok(Some(
            Tensor::from_vec(values, (1, 1, len, keys), &self.device).map_err(|e| anyhow!(e))?,
        ))
    }
}

#[cfg(test)]
mod lora_tests {
    use super::*;
    #[test]
    fn multilayer_install_is_reversible_and_invalid_shapes_are_atomic() -> Result<()> {
        let config: Config = serde_json::from_value(
            serde_json::json!({"model_type":"qwen2","vocab_size":16,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":32,"rms_norm_eps":0.000001,"rope_theta":10000.,"hidden_act":"silu"}),
        )?;
        let mut model = Model::from_builder(
            config,
            VarBuilder::zeros(DType::F32, &Device::Cpu),
            Device::Cpu,
        )?;
        let module = crate::training::ModuleAdapter {
            name: "model.layers.1.self_attn.q_proj".into(),
            input: 8,
            output: 8,
            a: vec![1.; 8],
            b: vec![2.; 8],
        };
        let mut adapter = crate::training::Adapter {
            modules: vec![module],
            hidden: 8,
            vocab: 16,
            rank: 1,
            alpha: 1.,
            weights: "a".repeat(64),
            tokenizer: "b".repeat(64),
            a: vec![0.; 8],
            b: vec![0.; 16],
            report: Default::default(),
        };
        let restored = crate::training::Adapter::from_bytes(&adapter.bytes()?)?;
        assert_eq!(
            crate::training::fingerprint(&adapter)?,
            crate::training::fingerprint(&restored)?
        );
        assert_eq!(
            restored.matrix_page("model.layers.1.self_attn.q_proj:b", 0)?["shape"],
            serde_json::json!([8, 1])
        );
        model.install_adapter(Some(&adapter))?;
        assert_eq!(
            model.layers[1]
                .attn
                .q
                .weight()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![2.; 64]
        );
        assert_eq!(
            model.base_layers[1]
                .attn
                .q
                .weight()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![0.; 64]
        );
        let identity = crate::training::fingerprint(&adapter)?;
        adapter.modules[0].b[0] += 1.;
        assert_ne!(identity, crate::training::fingerprint(&adapter)?);
        adapter.modules[0].input = 7;
        adapter.modules[0].a.pop();
        assert!(model.install_adapter(Some(&adapter)).is_err());
        assert_eq!(
            model.layers[1]
                .attn
                .q
                .weight()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![2.; 64]
        );
        model.install_adapter(None)?;
        assert_eq!(
            model.layers[1]
                .attn
                .q
                .weight()
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![0.; 64]
        );
        Ok(())
    }
}
