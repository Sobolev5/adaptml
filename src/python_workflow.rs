use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

pub fn source(settings: &Value) -> Result<String> {
    for name in ["model", "dataset", "output", "question", "answer"] {
        ensure!(
            settings[name].as_str().is_some_and(|s| s.len() <= 4096),
            "Invalid {name}"
        );
    }
    ensure!(
        matches!(
            settings["operation"].as_str(),
            Some("train" | "evaluate" | "validate" | "preview" | "export" | "check")
        ),
        "Invalid operation"
    );
    ensure!(
        settings["epochs"]
            .as_u64()
            .is_some_and(|n| (1..=100).contains(&n)),
        "Epochs must be 1РІР‚вЂњ100"
    );
    ensure!(
        settings["rank"]
            .as_u64()
            .is_some_and(|n| (1..=128).contains(&n)),
        "Rank must be 1РІР‚вЂњ128"
    );
    ensure!(
        settings["learning_rate"]
            .as_f64()
            .is_some_and(|n| n > 0. && n <= 1.),
        "Invalid learning rate"
    );
    ensure!(settings["skip_empty"].is_boolean(), "Invalid filter");
    let task = settings["task"].as_str().unwrap_or("text");
    ensure!(
        task == "text",
        "Only text-generation workflows are supported"
    );
    let quantization = settings["quantization"].as_str().unwrap_or("none");
    ensure!(
        matches!(quantization, "none" | "nf4"),
        "Unknown base quantization"
    );
    let trainer = include_str!("../tools/lora_train.py")
        .split_once("if __name__ == '__main__':")
        .context("Missing trainer entry point")?
        .0;
    let dataset = include_str!("../tools/workflow_dataset.py");
    let requirements = "torch, transformers, safetensors; GGUF export: gguf, numpy";
    let stage = settings["script_stage"].as_str().unwrap_or("combined");
    let mut literal = String::from("{\n");
    for key in [
        "operation",
        "model",
        "dataset",
        "question",
        "answer",
        "skip_empty",
        "output",
        "rank",
        "epochs",
        "learning_rate",
    ] {
        let value = if key == "operation" && stage == "check" {
            "\"check\"".to_string()
        } else if key == "operation" && stage == "train" && settings[key] == "check" {
            "\"train\"".to_string()
        } else {
            match settings[key].as_bool() {
                Some(true) => "True".to_owned(),
                Some(false) => "False".to_owned(),
                None => serde_json::to_string(&settings[key])?,
            }
        };
        literal.push_str(&format!("    \"{key}\": {value},\n"));
    }
    for (key, default) in [
        ("batch_size", "1"),
        ("accumulation", "1"),
        ("alpha", "0"),
        ("dropout", "0"),
        ("weight_decay", "0"),
        ("warmup_ratio", "0"),
        ("schedule", "\"constant\""),
        ("projections", "\"all\""),
        ("quantization", "\"none\""),
        ("shuffle", "true"),
        ("device", "\"cpu\""),
    ] {
        let mut value = settings
            .get(key)
            .map(|v| v.to_string())
            .unwrap_or_else(|| default.into());
        if value == "true" {
            value = "True".into()
        } else if value == "false" {
            value = "False".into()
        }
        literal.push_str(&format!("    \"{key}\": {value},\n"));
    }
    let limit = settings
        .get("max_example_tokens")
        .cloned()
        .unwrap_or(Value::from(0));
    ensure!(limit.as_u64().is_some(), "Invalid token limit");
    literal.push_str(&format!("    \"max_example_tokens\": {limit},\n"));
    let seed = settings["seed"].as_u64().unwrap_or(42);
    ensure!(seed <= u32::MAX as u64, "Invalid seed");
    let clip = settings["clip"].as_f64().unwrap_or(1.0);
    ensure!(
        clip.is_finite() && clip > 0.0 && clip <= 100.0,
        "Invalid gradient clip"
    );
    literal.push_str(&format!("    \"seed\": {seed},\n    \"clip\": {clip},\n"));
    let scenario = settings["scenario"].as_str().unwrap_or("exact");
    ensure!(
        matches!(
            scenario,
            "exact" | "document" | "tool" | "json" | "behavior"
        ),
        "Unknown benchmark scenario"
    );
    let case = settings["case"].as_u64().unwrap_or(0);
    literal.push_str(&format!(
        "    \"scenario\": {scenario:?},\n    \"case\": {case},\n"
    ));
    let benchmark = include_str!("../tools/workflow_benchmark.py");
    let preview = include_str!("../tools/dataset_preview.py");
    let export = include_str!("../tools/workflow_gguf.py");
    literal.push_str(&format!("    \"task\": {task:?},\n}}"));
    if stage == "check" {
        let rule = match scenario {
            "tool" => include_str!("../tools/checks/tool.py"),
            "json" => include_str!("../tools/checks/json.py"),
            "document" => include_str!("../tools/checks/document.py"),
            "behavior" => include_str!("../tools/checks/behavior.py"),
            _ => include_str!("../tools/checks/exact.py"),
        };
        let utilities = benchmark.split_once("def check_case(").unwrap().0;
        let runtime = benchmark.split_once("def bench_model(").unwrap().1;
        let inputs = format!(
            "import json\nfrom pathlib import Path\ndef emit(*args): pass\n{}",
            dataset.split_once("def prepare(").unwrap().0
        );
        return Ok(format!("# check.py · text / {scenario}\nSETTINGS = {literal}\n\n{rule}\n{inputs}\n{utilities}\ndef bench_model({runtime}\n{}",include_str!("../tools/check_main.py")));
    }
    if stage == "train" {
        return Ok(format!("# workflow.py · training\nSETTINGS = {literal}\n\n{preview}\n{trainer}\n{dataset}\n{export}\n{}",include_str!("../tools/train_main.py")));
    }
    Ok(format!("# Python dependencies: {requirements}\n# Run: python workflow.py [preview|validate|train|evaluate|export|check]\nSETTINGS = {literal}\n\n{preview}\n{trainer}\n{dataset}\n{export}\n{benchmark}\nif __name__ == '__main__':\n    import argparse\n    parser = argparse.ArgumentParser()\n    parser.add_argument(\"operation\", nargs=\"?\", choices=(\"train\", \"evaluate\", \"validate\", \"preview\", \"export\", \"check\"), default=SETTINGS[\"operation\"])\n    for field in (\"model\", \"dataset\", \"output\"):\n        parser.add_argument(\"--\" + field, default=SETTINGS[field])\n    parser.add_argument(\"--case\", type=int, default=SETTINGS[\"case\"], help=\"1-based test index, 0 for all\")\n    parser.add_argument(\"--rescore\", type=Path, help=\"Rescore a saved report.json without inference\")\n    settings = dict(SETTINGS, **vars(parser.parse_args()))\n    if settings[\"rescore\"]:\n        saved=settings[\"rescore\"]\n        score_report(json.loads(saved.read_text(encoding=\"utf-8\")), Path(tempfile.mkdtemp(prefix=\"rescore-\",dir=saved.parent)))\n    elif settings[\"operation\"] == \"check\":\n        benchmark(settings)\n    elif settings[\"operation\"] == \"preview\":\n        preview_dataset(settings)\n    else:\n        workflow(settings)\n"))
}

pub fn run(script: String, cancel: &AtomicBool, report: impl Fn(String)) -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("workflow.py");
    std::fs::write(&path, script)?;
    let bundled = std::env::current_exe()?.with_file_name("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_RUNTIME_PYTHON").unwrap_or_else(|| {
        if bundled.is_file() {
            bundled.into_os_string()
        } else {
            "python".into()
        }
    });
    let stderr = temp.path().join("stderr.txt");
    let mut command = Command::new(python);
    command
        .args(["-I", "-X", "utf8", "-u"])
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&stderr)?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    command.env("ADAPTML_BENCH_VIEW", "1");
    let mut child = command.spawn().context("Start Python runtime")?;
    let stdout = child.stdout.take().context("Read Python output")?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            child.wait()?;
            anyhow::bail!("Workflow stopped");
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => report(line),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => (),
        }
    }
    let status = child.wait()?;
    let errors = std::fs::read_to_string(stderr)?;
    for line in errors.lines() {
        report(line.to_owned());
    }
    ensure!(status.success(), "Python exited with {status}");
    Ok(())
}
