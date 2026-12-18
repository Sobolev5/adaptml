use adaptml::{
    adaptation::{self, Output, Task, TaskProject},
    engine::Engine,
    knowledge::{Knowledge, ModelIdentity},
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
    let mut engine = Engine::load_on(&model, "cuda:0")?;
    let cancel = AtomicBool::new(false);
    let mut project = Knowledge::vacuum_manual()?;
    project.workflows.active = "documents".into();
    let (_, answer) = adaptml::knowledge::evaluation::chat(
        &mut engine,
        &project,
        "Что означает индикатор F2?",
        false,
        &cancel,
    )?;
    ensure!(
        !answer.text.is_empty() && !answer.sources.is_empty(),
        "Document chat returned no output or sources"
    );
    project
        .workflows
        .document_history
        .push(json!({"question":"Что означает индикатор F2?","answer":answer}));
    let mut report = json!({"document_chat":answer,"tasks":{}});
    for kind in adaptation::KINDS {
        let task = TaskProject::example(kind);
        task.validate(kind)?;
        let tokens = engine.prompt_tokens(&task.prompt(kind, &task.draft))?;
        eprintln!("{kind}: {tokens} input tokens");
        let Output::Run(_, result, _) = adaptation::perform(
            Task::Run {
                kind: kind.into(),
                project: task.clone(),
                input: task.draft.clone(),
                adapted: false,
            },
            &mut engine,
            &cancel,
            |_, _| {},
        )?
        else {
            unreachable!()
        };
        ensure!(
            result["raw"].is_string() && result["token_ids"].is_array(),
            "Missing raw output provenance"
        );
        let Output::Evaluation(_, evaluation) = adaptation::perform(
            Task::Evaluate {
                kind: kind.into(),
                project: task.clone(),
                split: "test".into(),
            },
            &mut engine,
            &cancel,
            |i, n| eprintln!("{kind} evaluation {i}/{n}"),
        )?
        else {
            unreachable!()
        };
        let mut saved = task;
        saved.history.push(result.clone());
        saved.reports.push(evaluation.clone());
        project.workflows.tasks.insert(kind.into(), saved);
        report["tasks"][kind] = json!({"input_tokens":tokens,"run":result,"evaluation":evaluation});
        std::fs::write(
            out.join("WORKFLOWS-CHECK.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
    }
    let task = project.workflows.tasks["structured"].clone();
    let Output::Trained(_, revision, adapter) = adaptation::perform(
        Task::Train {
            kind: "structured".into(),
            project: task.clone(),
            config: training::TrainConfig {
                epochs: 1,
                ..Default::default()
            },
        },
        &mut engine,
        &cancel,
        |i, n| eprintln!("Training {i}/{n}"),
    )?
    else {
        unreachable!()
    };
    let digest = training::fingerprint(&adapter)?;
    report["training"] = serde_json::to_value(&adapter.report)?;
    let t = project.workflows.tasks.get_mut("structured").unwrap();
    t.adapter = Some(*adapter);
    t.adapter_revision = Some(revision);
    let Output::Evaluation(_, comparison) = adaptation::perform(
        Task::Evaluate {
            kind: "structured".into(),
            project: t.clone(),
            split: "test".into(),
        },
        &mut engine,
        &cancel,
        |i, n| eprintln!("Comparison {i}/{n}"),
    )?
    else {
        unreachable!()
    };
    t.reports.push(comparison.clone());
    report["comparison"] = comparison;
    let (weights, tokenizer) = engine.identity();
    project.model = Some(ModelIdentity { weights, tokenizer });
    for suffix in ["aml", "safetensors"] {
        let path = out.join(format!("roundtrip.{suffix}"));
        workspace::save_project(&path, &[None, None], None, false, "", &[], Some(&project))?;
        let reopened = workspace::load(&path, 24, 896)?
            .knowledge
            .context("Project missing")?;
        ensure!(
            reopened.workflows.tasks.len() == 3 && reopened.workflows.document_history.len() == 1,
            "Workflow data lost"
        );
        ensure!(
            training::fingerprint(
                reopened.workflows.tasks["structured"]
                    .adapter
                    .as_ref()
                    .context("Adapter missing")?
            )? == digest,
            "Adapter changed"
        );
        ensure!(
            reopened.workflows.tasks["tools"].history[0]["raw"]
                == project.workflows.tasks["tools"].history[0]["raw"],
            "Raw response changed"
        );
    }
    report["roundtrip"] =
        json!("AML and legacy container passed; isolated adapter and raw outputs preserved");
    std::fs::write(
        out.join("WORKFLOWS-CHECK.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    // Fresh starter projects; never overwrite the user's current workspace.
    let mut docs = Knowledge::vacuum_manual()?;
    docs.name = "Vacuum manual · Document Chat".into();
    docs.goal = "Answer from the AeroMini manual with source references.".into();
    docs.workflows.active = "documents".into();
    workspace::save_project(
        &out.join("Document-Chat.aml"),
        &[None, None],
        None,
        false,
        "",
        &[],
        Some(&docs),
    )?;
    for (kind, file, name) in [
        ("tools", "Tool-Calling.aml", "Smart home · Tool Calling"),
        (
            "structured",
            "Structured-Output.aml",
            "Contact extraction · Structured Output",
        ),
        (
            "behavior",
            "Response-Behavior.aml",
            "Support replies · Response Behavior",
        ),
    ] {
        let mut p = Knowledge::default();
        p.name = name.into();
        p.goal = "Adapt the selected model and verify held-out scenarios.".into();
        p.workflows.active = kind.into();
        p.workflows
            .tasks
            .insert(kind.into(), TaskProject::example(kind));
        workspace::save_project(
            &out.join(file),
            &[None, None],
            None,
            false,
            "",
            &[],
            Some(&p),
        )?;
        std::fs::write(
            out.join(format!("{kind}-scenarios.json")),
            serde_json::to_vec_pretty(&p.workflows.tasks[kind].cases)?,
        )?;
        std::fs::write(
            out.join(format!("{kind}-schema.json")),
            serde_json::to_vec_pretty(&p.workflows.tasks[kind].schema)?,
        )?;
    }
    eprintln!("Four workflow acceptance complete");
    Ok(())
}
