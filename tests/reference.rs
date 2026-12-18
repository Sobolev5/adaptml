use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use adaptml::qwen::{Capture, Config, Intervention, Model};
use std::path::PathBuf;

#[test]
#[ignore = "requires bundled Qwen weights"]
fn matches_unmodified_candle_for_prefill_and_cached_decode() -> Result<()> {
    let dir = std::env::var_os("ADAPTML_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/Qwen2.5-0.5B-Instruct")
        });
    let bytes = std::fs::read(dir.join("config.json"))?;
    let weights = dir.join("model.safetensors");
    let prompt = [151644_u32, 8948, 198, 9707, 11, 1879, 0, 151645, 198];
    let continuation = [9707_u32, 11];
    let reference = {
        use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
        let cfg: Config = serde_json::from_slice(&bytes)?;
        let mut model = ModelForCausalLM::new(
            &cfg,
            VarBuilder::from_buffered_safetensors(
                std::fs::read(&weights)?,
                DType::F32,
                &Device::Cpu,
            )?,
        )?;
        [
            model
                .forward(
                    &Tensor::from_slice(&prompt, (1, prompt.len()), &Device::Cpu)?,
                    0,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?,
            model
                .forward(
                    &Tensor::from_slice(&continuation, (1, continuation.len()), &Device::Cpu)?,
                    prompt.len(),
                )?
                .flatten_all()?
                .to_vec1::<f32>()?,
        ]
    };
    let config = Config::from_dir(&dir)?;
    let model = Model::load(config, std::fs::read(weights)?, Device::Cpu)?;
    let mut cache = model.new_cache();
    let edit = Intervention {
        layer: 14,
        scale: None,
        shift: None,
        attention_keys: vec![],
        attention_boost: 1.0,
    };
    for (i, (ids, offset)) in [
        (prompt.as_slice(), 0),
        (continuation.as_slice(), prompt.len()),
    ]
    .into_iter()
    .enumerate()
    {
        let actual = model
            .forward(ids, offset, &mut cache, Capture::All, true, &edit)?
            .logits
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        let delta = actual
            .iter()
            .zip(&reference[i])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("case {i}: maximum logit delta = {delta}");
        ensure!(
            actual.len() == reference[i].len() && delta < 0.0005,
            "logits diverge by {delta}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires bundled SmolLM2 135M weights"]
fn smollm2_matches_candle_llama() -> Result<()> {
    use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/SmolLM2-135M-Instruct");
    let device = Device::Cpu;
    let cfg: LlamaConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = cfg.into_config(false);
    let weights = std::fs::read(dir.join("model.safetensors"))?;
    let builder = VarBuilder::from_buffered_safetensors(weights.clone(), DType::F32, &device)?;
    let reference = Llama::load(builder, &cfg)?;
    let actual = Model::load(Config::from_dir(&dir)?, weights, device.clone())?;
    let mut reference_cache = Cache::new(true, DType::F32, &cfg, &device)?;
    let mut actual_cache = actual.new_cache();
    let intervention = Intervention {
        layer: 14,
        scale: None,
        shift: None,
        attention_keys: vec![],
        attention_boost: 1.0,
    };
    let prefix = [1_u32, 45, 99, 123, 3321, 2];
    let next = [222_u32, 476];
    // Candle's Llama reference builds its mask for the new sequence only.
    // Use single-token cached decode, the path used by generation.
    for (ids, offset) in [
        (prefix.as_slice(), 0),
        (&next[..1], prefix.len()),
        (&next[1..], prefix.len() + 1),
    ] {
        let expected = reference
            .forward(
                &Tensor::from_slice(ids, (1, ids.len()), &device)?,
                offset,
                &mut reference_cache,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let computed = actual
            .forward(
                ids,
                offset,
                &mut actual_cache,
                Capture::Last,
                true,
                &intervention,
            )?
            .logits
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        let error = expected
            .iter()
            .zip(&computed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("SmolLM2 offset {offset}: maximum logit delta = {error}");
        ensure!(
            expected.len() == computed.len() && error < 0.0005,
            "SmolLM2 logits diverged by {error}"
        );
    }
    let mut full = prefix.to_vec();
    full.extend(next);
    let mut full_cache = Cache::new(false, DType::F32, &cfg, &device)?;
    let expected = reference
        .forward(
            &Tensor::from_vec(full.clone(), (1, full.len()), &device)?,
            0,
            &mut full_cache,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut chunk_cache = actual.new_cache();
    actual.forward(
        &prefix,
        0,
        &mut chunk_cache,
        Capture::None,
        false,
        &intervention,
    )?;
    let computed = actual
        .forward(
            &next,
            prefix.len(),
            &mut chunk_cache,
            Capture::None,
            true,
            &intervention,
        )?
        .logits
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    let error = expected
        .iter()
        .zip(&computed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("SmolLM2 cached chunk: maximum logit delta = {error}");
    ensure!(
        expected.len() == computed.len() && error < 0.0005,
        "SmolLM2 logits diverged by {error}"
    );
    Ok(())
}
