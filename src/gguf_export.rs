use crate::{engine::Engine, knowledge::Knowledge, training};
use anyhow::{ensure, Context, Result};
use candle_core::{
    quantized::{
        gguf_file::{self, Content, Value},
        GgmlDType, QTensor,
    },
    Device,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

struct Template {
    weights: &'static str,
    tokenizer: &'static str,
    file: &'static str,
    sha256: &'static str,
    architecture: &'static str,
    name: &'static str,
}

const TEMPLATES: [Template; 2] = [
    Template {
        weights: "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
        tokenizer: "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        file: "SmolLM2-135M-Instruct-F16.gguf",
        sha256: "5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30",
        architecture: "llama",
        name: "SmolLM2 135M Instruct",
    },
    Template {
        weights: "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        tokenizer: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        file: "Qwen2.5-0.5B-Instruct-f16.gguf",
        sha256: "f1ad9d1174ce6ab47b584d522634c47e411b75bffdffd9a4e106e21e882392e5",
        architecture: "qwen2",
        name: "Qwen2.5 0.5B Instruct",
    },
];

fn template(weights: &str, tokenizer: &str) -> Option<&'static Template> {
    TEMPLATES
        .iter()
        .find(|t| t.weights == weights && t.tokenizer == tokenizer)
}

fn template_path(t: &Template, directory: &Path) -> Option<std::path::PathBuf> {
    let mut candidates = vec![directory.join("gguf").join(t.file)];
    // Search only the application's model library, never arbitrary GGUF files.
    for item in crate::model_runtime::local_models() {
        if let Some(path) = item["path"].as_str() {
            candidates.push(Path::new(path).join("gguf").join(t.file));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn available(weights: &str, tokenizer: &str, directory: &Path) -> bool {
    template(weights, tokenizer).is_some_and(|t| template_path(t, directory).is_some())
}

fn active(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Экспорт GGUF отменён");
    Ok(())
}

pub fn export(
    engine: &Engine,
    project: &Knowledge,
    directory: &Path,
    output: &Path,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
) -> Result<()> {
    let identity = project.check_model(engine)?;
    let adapter = project
        .adapter
        .as_ref()
        .context("Сначала обучите или импортируйте LoRA")?;
    ensure!(
        adapter.weights == identity.weights && adapter.tokenizer == identity.tokenizer,
        "Адаптер относится к другой модели"
    );
    let t = template(&identity.weights, &identity.tokenizer)
        .context("Экспорт GGUF поддерживает поставляемые SmolLM2 135M и Qwen2.5 0.5B")?;
    ensure!(
        engine.model.config.model_type == t.architecture,
        "Конфигурация модели изменена"
    );
    ensure!(
        output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
        "Укажите файл с расширением .gguf"
    );
    let source =
        template_path(t, directory).context("No compatible GGUF template in the model library")?;
    let mut file = BufReader::new(
        File::open(&source).with_context(|| format!("Нужен шаблон {}", source.display()))?,
    );
    ensure!(
        !output.exists() || source.canonicalize()? != output.canonicalize()?,
        "Выберите имя, отличное от базового GGUF"
    );
    let size = file.get_ref().metadata()?.len();
    ensure!(size <= 1_500_000_000, "Базовый GGUF слишком велик");
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut digest = Sha256::new();
    loop {
        active(cancel)?;
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    ensure!(
        format!("{:x}", digest.finalize()) == t.sha256,
        "SHA-256 базового GGUF не совпал. Используйте исходный шаблон AdaptML"
    );
    file.rewind()?;
    let mut content = Content::read(&mut file)?;
    ensure!(
        content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .is_some_and(|s| s == t.architecture),
        "Архитектура шаблона GGUF не совпала"
    );
    let cfg = &engine.model.config;
    let shape = &[cfg.vocab_size, cfg.hidden_size];
    let head = content
        .tensor_infos
        .get("output.weight")
        .or_else(|| content.tensor_infos.get("token_embd.weight"))
        .context("Не найдена выходная матрица базового GGUF")?;
    ensure!(
        head.shape.dims() == shape,
        "Геометрия выходной матрицы GGUF не совпала"
    );

    // Keep the original transformer and embeddings. Create an explicit output
    // matrix even for tied checkpoints, so input embeddings stay frozen.
    let merged = engine.model.merged_head(adapter)?;
    let output_head = QTensor::quantize(&merged, GgmlDType::F16)?;
    let mut overrides = std::collections::HashMap::new();
    for module in &adapter.modules {
        let parts: Vec<_> = module.name.split('.').collect();
        let suffix = match parts[4] {
            "q_proj" => "attn_q",
            "k_proj" => "attn_k",
            "v_proj" => "attn_v",
            "o_proj" => "attn_output",
            "gate_proj" => "ffn_gate",
            "up_proj" => "ffn_up",
            "down_proj" => "ffn_down",
            _ => anyhow::bail!("Unsupported export module"),
        };
        let name = format!("blk.{}.{}.weight", parts[2], suffix);
        let info = content
            .tensor_infos
            .get(&name)
            .context("GGUF target missing")?;
        ensure!(
            info.shape.dims() == [module.output, module.input],
            "GGUF module shape mismatch"
        );
        overrides.insert(
            name,
            QTensor::quantize(
                &engine.model.merged_module(adapter, module)?,
                GgmlDType::F16,
            )?,
        );
    }
    let mut names: Vec<_> = content
        .tensor_infos
        .keys()
        .filter(|name| name.as_str() != "output.weight")
        .collect();
    names.sort_unstable();
    let mut tensors = Vec::with_capacity(names.len() + 1);
    let total = names.len();
    for (i, name) in names.into_iter().enumerate() {
        active(cancel)?;
        tensors.push((
            name.as_str(),
            if let Some(tensor) = overrides.remove(name.as_str()) {
                tensor
            } else {
                content.tensor(&mut file, name, &Device::Cpu)?
            },
        ));
        if i % 16 == 0 || i + 1 == total {
            progress("GGUF tensors", i + 1, total);
        }
    }
    tensors.push(("output.weight", output_head));

    content
        .metadata
        .insert("general.alignment".into(), Value::U32(32));
    content.metadata.insert(
        "general.name".into(),
        Value::String(format!("{} · AdaptML", t.name)),
    );
    content.metadata.insert(
        "adaptml.adapter_sha256".into(),
        Value::String(training::fingerprint(adapter)?),
    );
    let mut metadata: Vec<_> = content
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    metadata.sort_unstable_by_key(|(key, _)| *key);
    let views: Vec<_> = tensors.iter().map(|(key, tensor)| (*key, tensor)).collect();
    active(cancel)?;
    progress("GGUF export", 0, 1);
    let folder = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(folder)?;
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        gguf_file::write(&mut writer, &metadata, &views)?;
        writer.flush()?;
    }
    temp.as_file_mut().sync_all()?;
    active(cancel)?;
    temp.persist(output).map_err(|e| e.error)?;
    Ok(())
}
