use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

pub fn model_name(dir: &std::path::Path) -> String {
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let parent = dir
        .parent()
        .and_then(|p| p.file_name())
        .unwrap_or_default()
        .to_string_lossy();
    if name.len() == 40 && name.chars().all(|c| c.is_ascii_hexdigit()) && parent.contains("--") {
        parent.replace("--", "/")
    } else {
        name.into_owned()
    }
}

pub fn local_models() -> Vec<Value> {
    fn scan(dir: &std::path::Path, depth: usize, items: &mut Vec<Value>) {
        if depth > 4 || items.len() >= 80 {
            return;
        }
        if dir.join("model_index.json").is_file() {
            return;
        }
        if dir.join("config.json").is_file() {
            let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
                return;
            };
            let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
                return;
            };
            let architecture = config["model_type"].as_str().unwrap_or("");
            if matches!(architecture, "vit" | "whisper" | "videomae")
                || ["vision_config", "audio_config", "image_token_id"]
                    .iter()
                    .any(|key| !config[*key].is_null())
            {
                return;
            }
            let name = model_name(dir);
            let size: u64 = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum();
            if size > 0 {
                items.push(json!({"name":name,"path":dir,"architecture":config["model_type"],"bytes":size}));
            }
            return;
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with('.') || name == "gguf" {
                    continue;
                }
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    scan(&entry.path(), depth + 1, items);
                }
            }
        }
    }
    let mut items = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            scan(&parent.join("models"), 0, &mut items);
        }
    }
    items.sort_by_key(|v| v["name"].as_str().unwrap_or("").to_lowercase());
    items
}

pub struct Runtime {
    child: Child,
    input: ChildStdin,
    output: mpsc::Receiver<String>,
    cancel_dir: tempfile::TempDir,
}
impl Runtime {
    pub fn start() -> Result<Self> {
        let exe = std::env::current_exe()?;
        let bundled = exe
            .parent()
            .context("Application folder unavailable")?
            .join("runtime/Scripts/python.exe");
        let python = std::env::var_os("ADAPTML_RUNTIME_PYTHON")
            .map(std::path::PathBuf::from)
            .unwrap_or(if bundled.is_file() {
                bundled
            } else {
                "python".into()
            });
        let mut command = Command::new(python);
        command
            .args(["-I", "-u", "-c", include_str!("../tools/model_runtime.py")])
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        let mut child = command.spawn().context("Python runtime unavailable. Install the bundled runtime or set ADAPTML_RUNTIME_PYTHON.")?;
        let input = child.stdin.take().context("Runtime stdin unavailable")?;
        let out = child.stdout.take().context("Runtime stdout unavailable")?;
        let (tx, output) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            output,
            cancel_dir: tempfile::tempdir()?,
        })
    }
    pub fn request(
        &mut self,
        mut value: Value,
        cancel: &AtomicBool,
        progress: impl Fn(Value),
    ) -> Result<Value> {
        let cancel_path = self.cancel_dir.path().join("cancel");
        if cancel_path.exists() {
            std::fs::remove_file(&cancel_path)?;
        }
        value["cancel_file"] = json!(cancel_path);
        serde_json::to_writer(&mut self.input, &value)?;
        self.input.write_all(b"\n")?;
        self.input.flush()?;
        loop {
            match self.output.recv_timeout(Duration::from_millis(100)) {
                Ok(line) => {
                    let Ok(message) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    match message["event"].as_str() {
                        Some("result") => return Ok(message["data"].clone()),
                        Some("error") => anyhow::bail!(
                            "{}",
                            message["data"]["message"]
                                .as_str()
                                .unwrap_or("Runtime error")
                        ),
                        Some("progress") => progress(message["data"].clone()),
                        _ => {}
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    anyhow::bail!("Model runtime stopped unexpectedly.")
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.load(Ordering::Relaxed) {
                        std::fs::write(&cancel_path, b"cancel")?;
                    }
                }
            }
        }
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_names_distinguish_revisions_from_normal_directories() {
        use std::path::Path;
        assert_eq!(
            model_name(
                Path::new("models/org--model")
                    .join("a".repeat(40))
                    .as_path()
            ),
            "org/model"
        );
        assert_eq!(
            model_name(
                Path::new("models/org--model")
                    .join("z".repeat(40))
                    .as_path()
            ),
            "z".repeat(40)
        );
        assert_eq!(model_name(Path::new("models/SmolLM2")), "SmolLM2");
    }
}
