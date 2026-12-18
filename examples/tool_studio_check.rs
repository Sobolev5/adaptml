use adaptml::{
    engine::Engine,
    home,
    tool_studio::{self, Case, Output, Session, Studio, Task},
};
use anyhow::{Context, Result};
use serde_json::json;
use std::{path::PathBuf, sync::atomic::AtomicBool};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let model = PathBuf::from(args.get(1).context("model folder")?);
    let output = PathBuf::from(args.get(2).context("report file")?);
    let mut engine = Engine::load_on(&model, "cuda:0")?;
    let cancel = AtomicBool::new(false);
    let mut studio = Studio::default();
    let session = Session {
        text: "Открой входную дверь".into(),
        environment: "simulation".into(),
        debug: false,
        state: home::State::default(),
        decision: None,
        raw: String::new(),
        result: None,
        reply: None,
        phase: "running".into(),
        error: None,
        use_adapter: false,
    };
    let Output::Session(pending) = tool_studio::perform(
        Task::Run {
            studio: studio.clone(),
            session,
            adapter: None,
        },
        Some(&mut engine),
        &cancel,
        |_, _| {},
    )?
    else {
        unreachable!()
    };
    std::fs::write(
        &output,
        serde_json::to_vec_pretty(&json!({"pending":pending}))?,
    )?;
    anyhow::ensure!(
        pending.phase == "pending"
            && pending.decision.as_ref().unwrap()["name"] == "open_door"
            && !pending.state.door_open,
        "Model did not propose the expected pending call"
    );
    let Output::Session(executed) = tool_studio::perform(
        Task::Execute {
            studio: studio.clone(),
            session: pending.clone(),
            adapter: None,
        },
        Some(&mut engine),
        &cancel,
        |_, _| {},
    )?
    else {
        unreachable!()
    };
    anyhow::ensure!(
        executed.state.door_open && executed.result.is_some(),
        "Simulation execution failed"
    );
    let Output::Evaluation(base) = tool_studio::perform(
        Task::Evaluate {
            studio: studio.clone(),
            adapter: None,
        },
        Some(&mut engine),
        &cancel,
        |i, n| eprintln!("Base {i}/{n}"),
    )?
    else {
        unreachable!()
    };
    std::fs::write(
        &output,
        serde_json::to_vec_pretty(&json!({"pending":pending,"executed":executed,"base":base}))?,
    )?;
    // Connected evaluation must not execute even top-level statements in a file.
    let marker = output.with_extension("must-not-exist");
    anyhow::ensure!(!marker.exists(), "Use a fresh marker path");
    let source=format!("from pathlib import Path\nPath({}).touch()\ndef read_temperature(room: str):\n    \"\"\"Read the room temperature.\"\"\"\n    return {{'room': room, 'celsius': 21}}\n",serde_json::to_string(&marker.to_string_lossy())?);
    let Output::Imported(mut tools) =
        tool_studio::perform(Task::Import(source), None, &cancel, |_, _| {})?
    else {
        unreachable!()
    };
    tools[0].enabled = true;
    let connected = Studio {
        tools,
        cases: vec![Case {
            text: "Read the kitchen temperature".into(),
            expected: json!({"name":"read_temperature","arguments":{"room":"kitchen"}}),
            split: "test".into(),
            environment: "connected".into(),
        }],
    };
    let Output::Evaluation(connected_report) = tool_studio::perform(
        Task::Evaluate {
            studio: connected,
            adapter: None,
        },
        Some(&mut engine),
        &cancel,
        |_, _| {},
    )?
    else {
        unreachable!()
    };
    anyhow::ensure!(!marker.exists(), "Connected test executed user source");
    studio.cases.push(Case {
        text: "Please open the entrance door now".into(),
        expected: json!({"name":"open_door","arguments":{"door_id":"entrance"}}),
        split: "train".into(),
        environment: "simulation".into(),
    });
    studio.cases.push(Case {
        text: "Please close the entrance door now".into(),
        expected: json!({"name":"close_door","arguments":{"door_id":"entrance"}}),
        split: "train".into(),
        environment: "simulation".into(),
    });
    let Output::Trained(adapter) = tool_studio::perform(
        Task::Train {
            studio: studio.clone(),
            config: Default::default(),
        },
        Some(&mut engine),
        &cancel,
        |i, n| eprintln!("Train {i}/{n}"),
    )?
    else {
        unreachable!()
    };
    let training = serde_json::to_value(&adapter.report)?;
    let Output::Evaluation(comparison) = tool_studio::perform(
        Task::Evaluate {
            studio,
            adapter: Some(adapter),
        },
        Some(&mut engine),
        &cancel,
        |i, n| eprintln!("Compare {i}/{n}"),
    )?
    else {
        unreachable!()
    };
    std::fs::write(
        &output,
        serde_json::to_vec_pretty(
            &json!({"pending":pending,"executed":executed,"base":base,"connected":connected_report,"connected_source_not_executed":true,"training":training,"comparison":comparison}),
        )?,
    )?;
    println!("Tool Studio end-to-end report: {}", output.display());
    Ok(())
}
