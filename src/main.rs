#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod desktop;
mod knowledge_verify;
mod verify;

use anyhow::Context;
use std::path::PathBuf;

pub fn model_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("ADAPTML_MODEL") {
        return PathBuf::from(dir);
    }
    bundled_model_dir("models/Qwen2.5-0.5B-Instruct")
}

pub fn small_model_dir() -> PathBuf {
    bundled_model_dir("models/SmolLM2-135M-Instruct")
}

fn bundled_model_dir(relative: &str) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for parent in exe.ancestors().skip(1).take(4) {
            let path = parent.join(relative);
            if path.join("config.json").is_file() {
                return path;
            }
        }
        if let Some(parent) = exe.parent() {
            return parent.join(relative);
        }
    }
    PathBuf::from(relative)
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let command = args.next();
    let command = command.as_deref().and_then(std::ffi::OsStr::to_str);
    if command == Some("--workflow-source") {
        let result = (|| -> anyhow::Result<()> {
            let input = args
                .next()
                .ok_or_else(|| anyhow::anyhow!("Missing settings file"))?;
            let output = args
                .next()
                .ok_or_else(|| anyhow::anyhow!("Missing Python output file"))?;
            let settings = serde_json::from_slice(&std::fs::read(input)?)?;
            std::fs::write(output, adaptml::python_workflow::source(&settings)?)?;
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
        return;
    }
    if matches!(
        command,
        Some(
            "--self-test"
                | "--knowledge-self-test"
                | "--ask-project"
                | "--tiny-self-test"
                | "--manual-self-test"
                | "--export-gguf"
        )
    ) {
        let output = args.next().map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from(if command == Some("--self-test") {
                "self-test.json"
            } else {
                "knowledge-result.json"
            })
        });
        let model = model_dir();
        let result = match command {
            Some("--self-test") => verify::self_test(&model),
            Some("--knowledge-self-test") => {
                let portable = args
                    .next()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("Kolobok.aml"));
                knowledge_verify::self_test(&model, &portable)
            }
            Some("--tiny-self-test") => (|| {
                let portable = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите .aml для результата")?;
                let gguf = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите .gguf для результата")?;
                let dir = std::env::var_os("ADAPTML_MODEL")
                    .map(PathBuf::from)
                    .unwrap_or_else(small_model_dir);
                knowledge_verify::tiny_test(&dir, &portable, &gguf)
            })(),
            Some("--manual-self-test") => (|| {
                let portable = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите .aml для результата")?;
                let gguf = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите .gguf для результата")?;
                knowledge_verify::manual_test(&model, &portable, &gguf)
            })(),
            Some("--export-gguf") => (|| {
                let project = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите исходный проект .aml или .mlb")?;
                let gguf = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите .gguf для результата")?;
                knowledge_verify::export(&model, &project, &gguf)
            })(),
            _ => (|| {
                use adaptml::knowledge::evaluation::Mode;
                let project = args
                    .next()
                    .map(PathBuf::from)
                    .context("Укажите файл .aml или .mlb")?;
                let question = args.next().context("Укажите вопрос")?;
                let mode = match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
                    Some("base") => Mode::Base,
                    Some("lora") => Mode::Lora,
                    Some("hybrid") => Mode::Hybrid,
                    None | Some("rag") => Mode::Rag,
                    Some(mode) => anyhow::bail!("Неизвестный режим {mode}"),
                };
                knowledge_verify::ask(&model, &project, &question.to_string_lossy(), mode)
            })(),
        };
        let (report, success) = match result {
            Ok(report) => (report, true),
            Err(error) => (serde_json::json!({"error": format!("{error:#}")}), false),
        };
        let success = std::fs::write(output, serde_json::to_string_pretty(&report).unwrap())
            .is_ok()
            && success;
        std::process::exit(i32::from(!success));
    }
    if let Err(error) = desktop::launch() {
        rfd::MessageDialog::new()
            .set_title("AdaptML")
            .set_description(format!("{error:#}"))
            .show();
    }
}
