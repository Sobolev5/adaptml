use adaptml::{
    adaptation::{self, Output, Task, TaskProject},
    engine::Engine,
    knowledge::{Knowledge, Split},
    training, workspace,
};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{path::PathBuf, sync::atomic::AtomicBool};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let model = PathBuf::from(args.get(1).context("model folder")?);
    let out = PathBuf::from(args.get(2).context("output folder")?);
    std::fs::create_dir_all(&out)?;
    let device = args.get(3).and_then(|v| v.to_str()).unwrap_or("cuda:0");
    let mut engine = Engine::load_on(&model, device)?;
    let cancel = AtomicBool::new(false);
    let cfg = engine.model.config.clone();
    for kind in ["documents", "tools", "structured", "behavior"] {
        eprintln!("Starting {kind}");
        let mut project = if kind == "documents" {
            Knowledge::vacuum_manual()?
        } else {
            Knowledge::default()
        };
        project.model = Some(project.check_model(&engine)?);
        project.workflows.active = kind.into();
        if kind == "documents" {
            let adapter = training::train(
                &mut engine,
                &project,
                training::TrainConfig {
                    epochs: 2,
                    ..Default::default()
                },
                &cancel,
                |s, i, n| eprintln!("{s} {i}/{n}"),
            )?;
            project.adapter = Some(adapter);
            project.report = Some(adaptml::knowledge::evaluation::evaluate(
                &mut engine,
                &project,
                Split::Test,
                &cancel,
                |i, n| eprintln!("documents {i}/{n}"),
            )?);
            std::fs::write(
                out.join("documents.json"),
                serde_json::to_vec_pretty(&project)?,
            )?;
        } else {
            let mut task = TaskProject::example(kind);
            if kind == "tools" {
                task.cases.retain(|c| c.split == "test");
                task.cases
                    .extend(serde_json::from_str::<Vec<adaptation::Example>>(
                        include_str!("fixtures/tools-train.json"),
                    )?);
            }
            let Output::Evaluation(_, base) = adaptation::perform(
                Task::Evaluate {
                    kind: kind.into(),
                    project: task.clone(),
                    split: "test".into(),
                },
                &mut engine,
                &cancel,
                |i, n| eprintln!("baseline {i}/{n}"),
            )?
            else {
                unreachable!()
            };
            task.reports.push(base);
            let Output::Trained(_, revision, adapter) = adaptation::perform(
                Task::Train {
                    kind: kind.into(),
                    project: task.clone(),
                    config: training::TrainConfig {
                        epochs: 2,
                        ..Default::default()
                    },
                },
                &mut engine,
                &cancel,
                |i, n| eprintln!("train {i}/{n}"),
            )?
            else {
                unreachable!()
            };
            if kind == "tools" {
                ensure!(
                    adapter.report.train_rows == 5 && adapter.report.validation_rows == 1,
                    "Original 5/1 split changed"
                );
            }
            task.adapter = Some(*adapter);
            task.adapter_revision = Some(revision);
            let Output::Evaluation(_, evaluation) = adaptation::perform(
                Task::Evaluate {
                    kind: kind.into(),
                    project: task.clone(),
                    split: "test".into(),
                },
                &mut engine,
                &cancel,
                |i, n| eprintln!("comparison {i}/{n}"),
            )?
            else {
                unreachable!()
            };
            task.reports.push(evaluation);
            std::fs::write(
                out.join(format!("{kind}.json")),
                serde_json::to_vec_pretty(&task)?,
            )?;
            project.workflows.tasks.insert(kind.into(), task);
        }
        let aml = out.join(format!("{kind}.aml"));
        workspace::save_project(&aml, &[None, None], None, false, "", &[], Some(&project))?;
        let reopened = workspace::load(&aml, cfg.num_hidden_layers, cfg.hidden_size)?
            .knowledge
            .context("Project missing")?;
        let adapter = if kind == "documents" {
            reopened.adapter.as_ref()
        } else {
            reopened.workflows.tasks[kind].adapter.as_ref()
        }
        .context("Adapter missing")?;
        let original = if kind == "documents" {
            project.adapter.as_ref()
        } else {
            project.workflows.tasks[kind].adapter.as_ref()
        }
        .unwrap();
        ensure!(
            training::fingerprint(adapter)? == training::fingerprint(original)?,
            "Adapter identity changed on AML roundtrip"
        );
        if kind != "documents" {
            ensure!(
                reopened.workflows.tasks[kind].reports.last().unwrap()["adapter"]
                    == training::fingerprint(adapter)?,
                "Report falsely stale"
            );
        }
        let mut export_project = reopened.clone();
        export_project.adapter = Some(adapter.clone());
        adaptml::gguf_export::export(
            &engine,
            &export_project,
            &model,
            &out.join(format!("{kind}.gguf")),
            &cancel,
            |_, _, _| {},
        )?;
        std::fs::write(
            out.join(format!("{kind}-checks.json")),
            serde_json::to_vec_pretty(
                &json!({"roundtrip":true,"gguf_export":true,"training":adapter.report,"fingerprint":training::fingerprint(adapter)?}),
            )?,
        )?;
    }
    Ok(())
}
