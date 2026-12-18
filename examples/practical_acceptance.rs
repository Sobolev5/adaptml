//! Runs user-supplied acceptance fixtures through the production workflows.
//! Evidence stays outside Git. A failed stage is recorded, never counted as a pass.
use adaptml::{
    adaptation::{self, Output, Task, TaskProject},
    engine::{Engine, Settings},
    knowledge::{Dataset, Document, Knowledge, Split},
    training, workspace,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{path::Path, sync::atomic::AtomicBool};

fn write(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    std::fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn scenario(
    engine: &mut Engine,
    model: &Path,
    fixtures: &Path,
    out: &Path,
    kind: &str,
) -> Result<()> {
    let cancel = AtomicBool::new(false);
    let mut project = Knowledge::default();
    project.name = format!("PSI practical {kind}");
    project.model = Some(project.check_model(engine)?);
    project.workflows.active = kind.into();
    let mut status = json!({"kind":kind,"training":"NOT_RUN","export":"NOT_RUN"});
    if kind == "documents" {
        project.import(Document::from_path(&fixtures.join("PLANTA-PL-CW201.pdf"))?)?;
        project.dataset = Some(Dataset::parse_jsonl(&std::fs::read_to_string(
            fixtures.join("documents.jsonl"),
        )?)?);
        project.validate()?;
        write(&out.join("documents-import.json"), &project)?;
        let baseline = adaptml::knowledge::evaluation::evaluate(
            engine,
            &project,
            Split::Test,
            &cancel,
            |i, n| eprintln!("documents baseline {i}/{n}"),
        )?;
        write(&out.join("documents-baseline.json"), &baseline)?;
        match training::train(
            engine,
            &project,
            training::TrainConfig {
                epochs: 2,
                ..Default::default()
            },
            &cancel,
            |s, i, n| eprintln!("documents {s} {i}/{n}"),
        ) {
            Ok(a) => {
                status["training"] = json!("PASS");
                project.adapter = Some(a);
            }
            Err(e) => {
                status["training"] = json!("FAIL");
                status["training_error"] = json!(format!("{e:#}"));
            }
        }
        if project.adapter.is_some() {
            project.report = Some(adaptml::knowledge::evaluation::evaluate(
                engine,
                &project,
                Split::Test,
                &cancel,
                |i, n| eprintln!("documents comparison {i}/{n}"),
            )?);
        }
        write(&out.join("documents.json"), &project)?;
    } else {
        let mut task: TaskProject =
            serde_json::from_slice(&std::fs::read(fixtures.join(format!("{kind}.json")))?)?;
        task.validate(kind)?;
        let Output::Evaluation(_, base) = adaptation::perform(
            Task::Evaluate {
                kind: kind.into(),
                project: task.clone(),
                split: "test".into(),
            },
            engine,
            &cancel,
            |i, n| eprintln!("{kind} baseline {i}/{n}"),
        )?
        else {
            unreachable!()
        };
        write(&out.join(format!("{kind}-baseline.json")), &base)?;
        task.reports.push(base);
        match adaptation::perform(
            Task::Train {
                kind: kind.into(),
                project: task.clone(),
                config: training::TrainConfig {
                    epochs: 2,
                    ..Default::default()
                },
            },
            engine,
            &cancel,
            |i, n| eprintln!("{kind} train {i}/{n}"),
        ) {
            Ok(Output::Trained(_, revision, a)) => {
                task.adapter = Some(*a);
                task.adapter_revision = Some(revision);
                status["training"] = json!("PASS");
            }
            Err(e) => {
                status["training"] = json!("FAIL");
                status["training_error"] = json!(format!("{e:#}"));
            }
            _ => unreachable!(),
        }
        if task.adapter.is_some() {
            let Output::Evaluation(_, report) = adaptation::perform(
                Task::Evaluate {
                    kind: kind.into(),
                    project: task.clone(),
                    split: "test".into(),
                },
                engine,
                &cancel,
                |i, n| eprintln!("{kind} comparison {i}/{n}"),
            )?
            else {
                unreachable!()
            };
            task.reports.push(report);
            // Verify cleanup through observable inference, without clearing the
            // adapter ourselves before the baseline comparison.
            for cancelled in [false, true] {
                let failure = if cancelled {
                    engine.use_adapter(task.adapter.as_ref())?;
                    adaptation::perform(
                        Task::Evaluate {
                            kind: kind.into(),
                            project: task.clone(),
                            split: "test".into(),
                        },
                        engine,
                        &AtomicBool::new(true),
                        |_, _| {},
                    )
                } else {
                    adaptation::perform(
                        Task::Run {
                            kind: kind.into(),
                            project: task.clone(),
                            input: " x".repeat(800),
                            adapted: true,
                        },
                        engine,
                        &cancel,
                        |_, _| {},
                    )
                };
                let error = failure.err().context("Expected injected failure")?;
                let message = format!("{error:#}");
                ensure!(
                    message.contains(if cancelled { "cancelled" } else { "512-token" }),
                    "Unexpected failure: {message}"
                );
                let row = &task.reports[0]["rows"][0];
                let prompt = row["model_prompt"].as_str().context("Baseline prompt")?;
                let run = engine.generate(
                    prompt,
                    Settings {
                        max_tokens: 128,
                        layer: 0,
                        inspect_prompt: false,
                        ..Default::default()
                    },
                    &cancel,
                    |_| {},
                )?;
                ensure!(
                    engine.raw_completion(&run, false)?
                        == row["base"]["completion"]
                            .as_str()
                            .context("Baseline completion")?,
                    "Adapter leaked after failure"
                );
                status[if cancelled {
                    "cancel_cleanup"
                } else {
                    "failure_cleanup"
                }] = json!("PASS");
            }
        }
        write(&out.join(format!("{kind}.json")), &task)?;
        project.workflows.tasks.insert(kind.into(), task);
    }
    let aml = out.join(format!("{kind}.aml"));
    workspace::save_project(&aml, &[None, None], None, false, "", &[], Some(&project))?;
    let cfg = &engine.model.config;
    let reopened = workspace::load(&aml, cfg.num_hidden_layers, cfg.hidden_size)?
        .knowledge
        .context("Missing project")?;
    let original = if kind == "documents" {
        project.adapter.as_ref()
    } else {
        project.workflows.tasks[kind].adapter.as_ref()
    };
    let adapter = if kind == "documents" {
        reopened.adapter.as_ref()
    } else {
        reopened.workflows.tasks[kind].adapter.as_ref()
    };
    ensure!(
        original.map(training::fingerprint).transpose()?
            == adapter.map(training::fingerprint).transpose()?,
        "Adapter changed on roundtrip"
    );
    status["roundtrip"] = json!("PASS");
    if let Some(adapter) = adapter {
        status["training_report"] = serde_json::to_value(&adapter.report)?;
        let mut export = reopened.clone();
        export.adapter = Some(adapter.clone());
        match adaptml::gguf_export::export(
            engine,
            &export,
            model,
            &out.join(format!("{kind}.gguf")),
            &cancel,
            |_, _, _| {},
        ) {
            Ok(()) => status["export"] = json!("PASS"),
            Err(e) => {
                status["export"] = json!("FAIL");
                status["export_error"] = json!(format!("{e:#}"));
            }
        }
    }
    write(&out.join(format!("{kind}-stages.json")), &status)?;
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let model = Path::new(args.get(1).context("model folder")?);
    let fixtures = Path::new(args.get(2).context("fixtures folder")?);
    let out = Path::new(args.get(3).context("evidence folder")?);
    std::fs::create_dir_all(out)?;
    let kinds = args
        .get(4)
        .and_then(|v| v.to_str())
        .unwrap_or("documents,structured,behavior");
    let mut engine = Engine::load_on(model, "cuda:0")?;
    let review_only = args.get(5).is_some_and(|arg| arg == "--review-only");
    let mut results = serde_json::Map::<String, Value>::new();
    for kind in kinds.split(',').filter(|_| !review_only) {
        eprintln!("Starting {kind}");
        let result = scenario(&mut engine, model, fixtures, out, kind);
        engine.use_adapter(None)?;
        results.insert(
            kind.into(),
            match result {
                Ok(()) => json!({"execution":"COMPLETE","quality":"REQUIRES_REVIEW"}),
                Err(e) => json!({"execution":"FAIL","error":format!("{e:#}")}),
            },
        );
        write(&out.join("execution.json"), &results)?;
    }
    // A review-only bundle lets the native UI inspect all recorded workflows.
    // The phone contract is data only: this does not execute or qualify OCC-4B.
    let cfg = &engine.model.config;
    let mut bundle = Knowledge::default();
    bundle.name = "Practical acceptance review".into();
    for kind in kinds.split(',') {
        let aml = out.join(format!("{kind}.aml"));
        ensure!(
            !review_only || aml.exists(),
            "Missing review artifact: {}",
            aml.display()
        );
        if !aml.exists() {
            continue;
        }
        let loaded = workspace::load(&aml, cfg.num_hidden_layers, cfg.hidden_size)?
            .knowledge
            .context("Missing project")?;
        if kind == "documents" {
            bundle = loaded;
            bundle.name = "Practical acceptance review".into();
        } else if let Some(task) = loaded.workflows.tasks.get(kind) {
            bundle.workflows.tasks.insert(kind.into(), task.clone());
        }
    }
    let phone = fixtures.join("tools.json");
    if phone.exists() && !bundle.workflows.tasks.contains_key("tools") {
        let task: TaskProject = serde_json::from_slice(&std::fs::read(phone)?)?;
        task.validate("tools")?;
        bundle.workflows.tasks.insert("tools".into(), task);
    }
    workspace::save_project(
        &out.join("review.aml"),
        &[None, None],
        None,
        false,
        "",
        &[],
        Some(&bundle),
    )?;
    let saved = workspace::load(
        &out.join("review.aml"),
        cfg.num_hidden_layers,
        cfg.hidden_size,
    )?
    .knowledge
    .context("Missing review project")?;
    for (kind, task) in &bundle.workflows.tasks {
        let reopened = saved
            .workflows
            .tasks
            .get(kind)
            .context("Missing review task")?;
        ensure!(
            task.adapter
                .as_ref()
                .map(training::fingerprint)
                .transpose()?
                == reopened
                    .adapter
                    .as_ref()
                    .map(training::fingerprint)
                    .transpose()?,
            "Review bundle changed {kind} adapter"
        );
        ensure!(
            task.reports == reopened.reports,
            "Review bundle changed {kind} reports"
        );
    }
    write(
        &out.join("review-stages.json"),
        &json!({"roundtrip":"PASS","tasks":saved.workflows.tasks.keys().collect::<Vec<_>>()}),
    )?;
    Ok(())
}
