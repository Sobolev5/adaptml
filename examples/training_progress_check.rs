//! Real-model regression for staged progress and adapter matrix inspection.
use adaptml::{
    adaptation::{self, Output, Task},
    engine::Engine,
    training::{fingerprint, Adapter, TrainConfig, TrainingMode},
    workspace,
};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{cell::RefCell, path::Path, sync::atomic::AtomicBool};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let mut engine = Engine::load_on(Path::new(args.get(1).context("model path")?), "cuda:0")?;
    let cfg = &engine.model.config;
    let mut project = workspace::load(
        Path::new(args.get(2).context("AML path")?),
        cfg.num_hidden_layers,
        cfg.hidden_size,
    )?
    .knowledge
    .context("project")?;
    let mode: TrainingMode =
        serde_json::from_value(json!(args.get(4).map(String::as_str).unwrap_or("standard")))?;
    let task = project
        .workflows
        .tasks
        .get("tools")
        .context("tools task")?
        .clone();
    let events = RefCell::new(Vec::new());
    let cancel = AtomicBool::new(false);
    let test_cancel = args.get(5).is_some_and(|x| x == "--cancel");
    let result = adaptation::perform_with_progress(
        Task::Train {
            kind: "tools".into(),
            project: task,
            config: TrainConfig {
                mode,
                learning_rate: if mode == TrainingMode::Quick {
                    0.005
                } else {
                    0.0003
                },
                epochs: 1,
                ..Default::default()
            },
        },
        &mut engine,
        &cancel,
        |stage, done, total| {
            if test_cancel && stage.starts_with("LoRA ") {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            eprintln!("{stage}: {done}/{total}");
            events
                .borrow_mut()
                .push(json!({"stage":stage,"done":done,"total":total}));
        },
    );
    if test_cancel {
        ensure!(result.is_err(), "Cancellation unexpectedly succeeded");
        ensure!(
            result.err().unwrap().to_string().contains("cancelled"),
            "Wrong cancellation error"
        );
        std::fs::write(
            &args[3],
            serde_json::to_vec_pretty(&json!({"status":"PASS","cancellation":true}))?,
        )?;
        return Ok(());
    }
    let result = result?;
    let Output::Trained(_, _, adapter) = result else {
        anyhow::bail!("expected trained adapter")
    };
    let events = events.into_inner();
    for stage in [
        "Checking training data",
        "Measuring initial loss",
        "Measuring final validation loss",
    ] {
        ensure!(
            events.iter().any(|e| e["stage"] == stage),
            "Missing stage {stage}"
        );
    }
    ensure!(
        events
            .iter()
            .any(|e| e["stage"].as_str().is_some_and(|s| s.contains("loss="))),
        "Missing epoch loss"
    );
    let names = adapter.matrix_names();
    let a = adapter.matrix_page(&names[0].0, 0)?;
    let b = adapter.matrix_page(&names[1].0, 0)?;
    let restored = Adapter::from_bytes(&adapter.bytes()?)?;
    ensure!(
        fingerprint(&adapter)? == fingerprint(&restored)?,
        "roundtrip identity"
    );
    ensure!(
        adapter.modules.len()
            == match mode {
                TrainingMode::Quick | TrainingMode::Standard =>
                    engine.model.config.num_hidden_layers * 4,
                TrainingMode::Extended => engine.model.config.num_hidden_layers * 7,
            },
        "target count"
    );
    engine.use_adapter(Some(&restored))?;
    engine.use_adapter(None)?;
    std::fs::write(format!("{}.safetensors", args[3]), adapter.bytes()?)?;
    project.workflows.tasks.get_mut("tools").unwrap().adapter = Some(restored.clone());
    let aml = format!("{}.aml", args[3]);
    workspace::save_project(
        Path::new(&aml),
        &[None, None],
        None,
        false,
        "",
        &[],
        Some(&project),
    )?;
    let saved = workspace::load(
        Path::new(&aml),
        engine.model.config.num_hidden_layers,
        engine.model.config.hidden_size,
    )?
    .knowledge
    .unwrap();
    ensure!(
        fingerprint(saved.workflows.tasks["tools"].adapter.as_ref().unwrap())?
            == fingerprint(&restored)?,
        "AML adapter changed"
    );
    if args.get(5).is_some_and(|x| x == "--export") {
        project.adapter = Some(restored);
        adaptml::gguf_export::export(
            &engine,
            &project,
            Path::new(&args[1]),
            Path::new(&format!("{}.gguf", args[3])),
            &AtomicBool::new(false),
            |stage, done, total| eprintln!("{stage}: {done}/{total}"),
        )?;
    }

    ensure!(
        a["data"].as_array().unwrap().len() == 64 && b["data"].as_array().unwrap().len() == 64,
        "bounded matrix pages"
    );
    std::fs::write(
        args.get(3).context("output JSON")?,
        serde_json::to_vec_pretty(
            &json!({"status":"PASS","events":events,"a":a,"b":b,"mode":mode,"modules":adapter.modules.len(),"report":adapter.report}),
        )?,
    )?;
    Ok(())
}
