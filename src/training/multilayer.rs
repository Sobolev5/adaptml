use super::*;
use std::{
    io::{BufRead, BufReader},
    process::{Command, Stdio},
    sync::{atomic::Ordering, mpsc},
    time::Duration,
};

pub(super) fn train(
    engine: &mut Engine,
    project: &Knowledge,
    config: TrainConfig,
    cancel: &AtomicBool,
    progress: impl Fn(&str, usize, usize),
    render: impl Fn(&str) -> String,
) -> Result<Adapter> {
    engine.use_adapter(None)?;
    let data = project.dataset.as_ref().context("Dataset missing")?;
    let index = (!project.documents.is_empty())
        .then(|| crate::knowledge::Index::build(&project.documents, &project.retrieval))
        .transpose()?;
    let mut rows = Vec::new();
    for row in data
        .rows
        .iter()
        .filter(|r| matches!(r.split, Split::Train | Split::Validation))
    {
        ensure!(!cancel.load(Ordering::Relaxed), "Training cancelled");
        let mut rendered = row.clone();
        rendered.question = render(&row.question);
        let (prompt, answer) = crate::knowledge::evaluation::training_pair(
            engine,
            index.as_ref(),
            project,
            &rendered,
        )?;
        let (ids, start) = engine.training_sequence(&prompt, &answer)?;
        rows.push(serde_json::json!({"ids":ids,"start":start,"split":if row.split==Split::Train{"train"}else{"validation"}}));
    }
    let temp = tempfile::tempdir()?;
    let output = temp.path().join("adapter.safetensors");
    let report = temp.path().join("report.json");
    let request = temp.path().join("request.json");
    let cfg = &engine.model.config;
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let parameters = (v as u64 * h as u64)
        + (cfg.num_hidden_layers as u64 * (4 * h * h + 3 * h * cfg.intermediate_size) as u64);
    // Additional PyTorch model, activations and allocator reserve, beyond the loaded native model.
    let estimated_bytes = parameters
        .saturating_mul(8)
        .saturating_add(1024 * 1024 * 1024);
    let device = engine.training_backend()?;
    std::fs::write(
        &request,
        serde_json::to_vec(
            &serde_json::json!({"model":engine.model_dir,"config":config,"rows":rows,"device":device,"estimated_bytes":estimated_bytes,"output":output,"report":report}),
        )?,
    )?;
    let bundled = std::env::current_exe()?
        .parent()
        .context("Application folder")?
        .join("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_RUNTIME_PYTHON")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            if bundled.is_file() {
                bundled
            } else {
                "python".into()
            }
        });
    let stderr = std::fs::File::create(temp.path().join("stderr.txt"))?;
    let mut command = Command::new(python);
    command
        .args(["-I", "-u", "-c", include_str!("../../tools/lora_train.py")])
        .arg(request)
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::piped())
        .stderr(stderr);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let mut child = command
        .spawn()
        .context("Local PyTorch runtime unavailable")?;
    let stdout = child.stdout.take().context("Training output unavailable")?;
    let (tx, rx) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut error = None;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            anyhow::bail!("Training cancelled; previous adapter retained");
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                if let Ok(event) = serde_json::from_str::<serde_json::Value>(&line) {
                    if let Some(e) = event["error"].as_str() {
                        error = Some(e.to_owned());
                    } else if let Some(stage) = event["stage"].as_str() {
                        progress(
                            stage,
                            event["done"].as_u64().unwrap_or(0) as usize,
                            event["total"].as_u64().unwrap_or(0) as usize,
                        );
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break child.wait()?,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    };
    let _ = reader.join();
    ensure!(
        status.success(),
        "{}",
        error.unwrap_or_else(|| std::fs::read_to_string(temp.path().join("stderr.txt"))
            .unwrap_or_default()
            .chars()
            .take(4000)
            .collect())
    );
    ensure!(!cancel.load(Ordering::Relaxed), "Training cancelled");
    let bytes = std::fs::read(output)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mut names: Vec<_> = tensors
        .names()
        .into_iter()
        .filter_map(|s| s.strip_suffix(".lora_A").map(str::to_owned))
        .collect();
    names.sort();
    let mut modules = Vec::new();
    for name in names {
        let a = tensors.tensor(&format!("{name}.lora_A"))?;
        let b = tensors.tensor(&format!("{name}.lora_B"))?;
        ensure!(
            a.dtype() == Dtype::F32
                && b.dtype() == Dtype::F32
                && a.shape().len() == 2
                && b.shape().len() == 2
                && a.shape()[0] == config.rank
                && b.shape()[1] == config.rank,
            "Invalid training artifact"
        );
        let values = |v: &safetensors::tensor::TensorView| {
            v.data()
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect()
        };
        modules.push(ModuleAdapter {
            name,
            input: a.shape()[1],
            output: b.shape()[0],
            a: values(&a),
            b: values(&b),
        });
    }
    let expected = cfg.num_hidden_layers
        * if config.mode == TrainingMode::Standard {
            4
        } else {
            7
        };
    ensure!(modules.len() == expected, "Missing trained modules");
    let (weights, tokenizer) = engine.identity();
    let adapter = Adapter {
        modules,
        hidden: h,
        vocab: v,
        rank: config.rank,
        alpha: config.rank as f32,
        weights,
        tokenizer,
        a: vec![0.; config.rank * h],
        b: vec![0.; v * config.rank],
        report: serde_json::from_slice(&std::fs::read(&report)?)?,
    };
    adapter.validate()?;
    progress("Checking adapter compatibility", 0, 1);
    let probe: serde_json::Value =
        serde_json::from_slice(&std::fs::read(report.with_extension("probe.json"))?)?;
    let ids: Vec<u32> = serde_json::from_value(probe["ids"].clone())?;
    let indices: Vec<usize> = serde_json::from_value(probe["indices"].clone())?;
    let values: Vec<f32> = serde_json::from_value(probe["values"].clone())?;
    engine.use_adapter(Some(&adapter))?;
    let verification = (|| -> Result<()> {
        let intervention = crate::qwen::Intervention {
            layer: 0,
            scale: None,
            shift: None,
            attention_keys: vec![],
            attention_boost: 1.,
        };
        let run = engine.model.forward(
            &ids,
            0,
            &mut engine.model.new_cache(),
            crate::qwen::Capture::None,
            true,
            &intervention,
        )?;
        let logits = run
            .logits
            .context("Native logits missing")?
            .to_vec2::<f32>()?;
        ensure!(
            indices.len() == values.len() && !indices.is_empty(),
            "Invalid compatibility probe"
        );
        ensure!(
            logits[0].iter().all(|x| x.is_finite()),
            "Non-finite native adapter logits"
        );
        if config.quantization == Quantization::None {
            for (index, value) in indices.into_iter().zip(values) {
                ensure!(
                    logits[0]
                        .get(index)
                        .is_some_and(|x| (x - value).abs() < 0.05),
                    "Native/PyTorch adapter logits differ"
                );
            }
        }
        // QLoRA trains against NF4-dequantized weights. Native inference applies
        // the same adapter to the original full-precision base, so exact logits
        // are not expected to match the quantized training probe.
        Ok(())
    })();
    engine.use_adapter(None)?;
    verification?;
    progress("Checking adapter compatibility", 1, 1);
    Ok(adapter)
}
