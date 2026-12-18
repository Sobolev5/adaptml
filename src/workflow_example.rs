use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize)]
pub struct Example {
    pub name: String,
    pub group: String,
    pub model: String,
    pub task: String,
    pub description: String,
    #[serde(default)]
    pub settings: Value,
    #[serde(default)]
    pub editable: bool,
}

pub fn inspect(path: &Path) -> Result<Option<Example>> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(path)?)?;
    let Ok(mut entry) = zip.by_name("workflow-project.json") else {
        return Ok(None);
    };
    ensure!(entry.size() <= 32768, "Project metadata too large");
    let mut data = String::new();
    entry.read_to_string(&mut data)?;
    let value: Example = serde_json::from_str(&data)?;
    ensure!(
        value.task == "text",
        "Only text workflow projects are supported"
    );
    Ok(Some(value))
}

pub fn library() -> Result<Vec<Value>> {
    let root = std::env::current_exe()?.with_file_name("projects");
    let mut items = Vec::new();
    if root.is_dir() {
        for file in std::fs::read_dir(root)?.flatten() {
            let path = file.path();
            if path.extension().is_some_and(|x| x == "aml") {
                if let Ok(Some(info)) = inspect(&path) {
                    items.push(json!({"name":info.name,"group":info.group,"task":info.task,"description":info.description,"kind":"json","path":path}));
                }
            }
        }
    }
    items.sort_by_key(|v| v["path"].as_str().unwrap_or("").to_owned());
    Ok(items)
}

pub fn resolve(path: &Path, info: &Example) -> Result<(PathBuf, Value)> {
    let model = crate::model_runtime::local_models()
        .into_iter()
        .find(|m| m["name"].as_str() == Some(&info.model))
        .context("Install the base model for this project first")?;
    let folder = PathBuf::from(model["path"].as_str().context("Model folder missing")?);
    let runs = PathBuf::from(std::env::var_os("USERPROFILE").context("Home folder missing")?)
        .join("Documents/AdaptML/runs");
    std::fs::create_dir_all(&runs)?;
    let stem = path.file_stem().context("Project name missing")?;
    let output = runs.join(stem);
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path)?)?;
    let entry = archive.by_name("data/examples.jsonl")?;
    let mut sample = Vec::new();
    entry.take(32768).read_to_end(&mut sample)?;
    let first = sample
        .split(|&b| b == 10)
        .next()
        .and_then(|line| serde_json::from_slice::<Value>(line).ok());
    let mut source = String::new();
    if info.editable {
        let mut f = archive.by_name("workflow.py")?;
        ensure!(f.size() <= 2_000_000, "Script too large");
        f.read_to_string(&mut source)?;
        // Refresh the stock dataset reader without overwriting user-authored training code.
        if info.task == "text" {
            use sha2::{Digest, Sha256};
            let mut normalized = source.replace("\r\n", "\n");
            let trainer_start = "\"\"\"Local supervised LoRA training";
            let trainer_end = "    emit('Adapter saved', 1, 1)";
            if let Some(start) = normalized.find(trainer_start) {
                if let Some(end) = normalized[start..]
                    .find(trainer_end)
                    .map(|p| start + p + trainer_end.len())
                {
                    if format!("{:x}", Sha256::digest(normalized[start..end].as_bytes()))
                        == "022bab2ad1b1ee19306491c4e4bf0fd0bdeceeda4204c8ef5fcc1ef150a3b712"
                    {
                        let trainer = include_str!("../tools/lora_train.py")
                            .split_once("if __name__ == '__main__':")
                            .unwrap()
                            .0;
                        normalized.replace_range(start..end, trainer.trim_end());
                        source = normalized.clone();
                    }
                }
            }
            let first = r####""""Read local JSONL or zipped JSONL"####;
            let last = r#"    emit("Saved " + str(destination))"#;
            if let Some(start) = normalized.find(first) {
                if let Some(end) = normalized[start..]
                    .find(last)
                    .map(|p| start + p + last.len())
                {
                    let digest = format!("{:x}", Sha256::digest(normalized[start..end].as_bytes()));
                    if matches!(
                        digest.as_str(),
                        "3c186b4a68f9622b60ce16bb08dc68ae5eb914a08b7f2c8f6f9208bc9cbeef95"
                            | "e63a77771863aefb7dca778c14d2d182150695680c4087e2a72986627329b0eb"
                    ) {
                        source = normalized;
                        source.replace_range(
                            start..end,
                            include_str!("../tools/workflow_dataset.py").trim_end(),
                        );
                        if let Some((head, tail)) = source.split_once("\n}") {
                            if !head.contains("\"max_example_tokens\"") {
                                source =
                                    format!("{head}\n    \"max_example_tokens\": 0,\n}}{tail}");
                            } else if info.settings.get("max_example_tokens").is_none() {
                                let head = head.replace(
                                    "\n    \"max_example_tokens\": 512,",
                                    "\n    \"max_example_tokens\": 0,",
                                );
                                source = format!("{head}\n}}{tail}");
                            }
                        }
                    }
                }
            }
        }
    }
    let mut check = String::new();
    if info.editable {
        if let Ok(mut entry) = archive.by_name("check.py") {
            ensure!(entry.size() <= 2_000_000, "Script too large");
            entry.read_to_string(&mut check)?;
            // Upgrade only the exact previously shipped benchmark body. Keep custom scoring and user edits.
            use sha2::{Digest, Sha256};
            if let Some((head, tail)) = check.split_once("\ndef benchmark(settings):") {
                if let Some((body, main)) = tail.split_once("\nif __name__") {
                    let old = format!("def benchmark(settings):{}", body.trim_end())
                        .replace("\r\n", "\n");
                    if format!("{:x}", Sha256::digest(old.as_bytes()))
                        == "7b02112dcb1055dc46d7efb3b1c9c4da59bc53e5857fe2ed38973719e4adcf91"
                    {
                        let (_, updated) = include_str!("../tools/workflow_benchmark.py")
                            .split_once("def benchmark(settings):")
                            .unwrap();
                        check =
                            format!("{head}\ndef benchmark(settings):{updated}\nif __name__{main}");
                    }
                }
            }
        }
    }
    Ok((
        folder.clone(),
        json!({"model":folder,"dataset":path,"output":output,"task":info.task,"name":info.name,"first":first,"settings":info.settings,"source":source,"check":check,"baseline":if info.editable {crate::python_workflow::source(&info.settings)?}else{String::new()}}),
    ))
}

pub fn copy_dataset(source: &Path, destination: &Path) -> Result<()> {
    ensure!(
        source.canonicalize().ok() != destination.canonicalize().ok(),
        "Choose a separate ZIP file"
    );
    let mut archive = zip::ZipArchive::new(std::fs::File::open(source)?)?;
    let mut temp =
        tempfile::NamedTempFile::new_in(destination.parent().context("Output folder missing")?)?;
    let mut zip = zip::ZipWriter::new(temp.as_file_mut());
    let mut size = 0u64;
    for i in 0..archive.len() {
        let mut f = archive.by_index(i)?;
        if !f.name().to_ascii_lowercase().ends_with(".jsonl") || f.is_dir() {
            continue;
        }
        ensure!(f.enclosed_name().is_some(), "Invalid dataset path");
        size = size.checked_add(f.size()).context("Dataset too large")?;
        ensure!(size <= 256 * 1024 * 1024, "Dataset too large");
        zip.start_file(
            f.name(),
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )?;
        std::io::copy(&mut f, &mut zip)?;
    }
    ensure!(size > 0, "Empty example");
    zip.finish()?.flush()?;
    temp.persist(destination)?;
    Ok(())
}

pub fn save(path: &Path, settings: &Value, source: &str, check_source: &str) -> Result<()> {
    let model = Path::new(settings["model"].as_str().context("Select a model")?);
    let dataset = Path::new(settings["dataset"].as_str().context("Select a dataset")?);
    let mut portable = settings.clone();
    portable["script_stage"] = json!("train");
    portable["operation"] = json!("train");
    portable["model"] = json!(crate::model_runtime::model_name(model));
    portable["dataset"] = json!("data/examples.jsonl");
    portable["output"] = json!("adapter");
    let generated = crate::python_workflow::source(settings)?;
    let relative = crate::python_workflow::source(&portable)?;
    let relocate = |source: &str| {
        let mut script = source.to_owned();
        for key in ["model", "dataset", "output"] {
            let prefix = format!("    \"{key}\": ");
            if let (Some(old), Some(new)) = (
                generated.lines().find(|l| l.starts_with(&prefix)),
                relative.lines().find(|l| l.starts_with(&prefix)),
            ) {
                if let Some((head, body)) = script.split_once("\n}") {
                    script = format!(
                        "{}\n}}{}",
                        head.lines()
                            .map(|l| if l == old { new } else { l })
                            .collect::<Vec<_>>()
                            .join("\n"),
                        body
                    );
                }
            }
        }
        script
    };
    let metadata = json!({"name":path.file_stem().unwrap_or_default().to_string_lossy(),
        "task":portable["task"],"group":portable["task"],"model":portable["model"],
        "description":"","settings":portable,"editable":true});
    write_package(
        path,
        dataset,
        &json!({"metadata":metadata,"script":relocate(source),"check":relocate(check_source)}),
    )
}

pub fn export_dataset(path: &Path, dataset: &Path, task: &str) -> Result<()> {
    write_package(
        path,
        dataset,
        &json!({"metadata":{"task":task},"script":null}),
    )
}

fn write_package(path: &Path, dataset: &Path, contents: &Value) -> Result<()> {
    ensure!(
        contents["metadata"]["task"].as_str().unwrap_or("text") == "text",
        "Only text workflow projects are supported"
    );
    use std::process::{Command, Stdio};
    let runtime = std::env::current_exe()?.with_file_name("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_RUNTIME_PYTHON").unwrap_or_else(|| {
        if runtime.is_file() {
            runtime.into_os_string()
        } else {
            "python".into()
        }
    });
    let temp = tempfile::tempdir()?;
    let payload = temp.path().join("workflow.json");
    std::fs::write(&payload, serde_json::to_vec(contents)?)?;
    let mut command = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let result = command
        .args([
            "-I",
            "-X",
            "utf8",
            "-c",
            include_str!("../tools/save_workflow_project.py"),
        ])
        .arg(path)
        .arg(dataset)
        .arg(payload)
        .stdin(Stdio::null())
        .output()?;
    ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(())
}
/// Read a small sample without starting a workflow or executing project code.
pub fn preview_dataset(
    path: &Path,
    _task: &str,
    page: usize,
    query: &str,
    cancelled: impl Fn() -> bool,
) -> Result<Value> {
    use std::io::{BufRead, BufReader};
    const PAGE_SIZE: usize = 10;
    let query = query.trim().to_lowercase();
    let mut total = 0;
    let mut matches = 0;
    let mut indices = Vec::new();
    let mut rows = |source: &mut dyn Read| -> Result<Vec<Value>> {
        let mut reader = BufReader::new(source);
        let mut result = Vec::new();
        let mut line = String::new();
        loop {
            anyhow::ensure!(!cancelled(), "Cancelled");
            line.clear();
            let bytes = reader
                .by_ref()
                .take(2 * 1024 * 1024 + 1)
                .read_line(&mut line)?;
            if bytes == 0 {
                break;
            }
            ensure!(
                bytes <= 2 * 1024 * 1024,
                "Record exceeds 2 MiB preview limit"
            );
            let text = line.trim_start_matches('\u{feff}').trim();
            if text.is_empty() {
                continue;
            }
            total += 1;
            let value: Value = serde_json::from_str(text)
                .with_context(|| format!("Invalid JSON in record {total}"))?;
            if !query.is_empty() && !value.to_string().to_lowercase().contains(&query) {
                continue;
            }
            if matches / PAGE_SIZE == page {
                indices.push(total);
                result.push(value);
            }
            matches += 1;
        }
        Ok(result)
    };
    let file = std::fs::File::open(path)?;
    let sample = if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
    {
        rows(&mut { file })?
    } else {
        let mut zip = zip::ZipArchive::new(file)?;
        let names: Vec<_> = zip
            .file_names()
            .filter(|n| n.to_lowercase().ends_with(".jsonl"))
            .map(str::to_owned)
            .collect();
        ensure!(names.len() == 1, "Expected one JSONL manifest");
        let sample = rows(&mut zip.by_name(&names[0])?)?;
        sample
    };
    Ok(
        json!({"rows":sample,"indices":indices,"total":total,"matches":matches,"page":page,"size":PAGE_SIZE}),
    )
}

pub fn benchmark_sample(path: &Path, index: usize, question: &str, answer: &str) -> Result<Value> {
    use std::io::{BufRead, BufReader};
    let file = std::fs::File::open(path)?;
    let mut archive;
    let input: Box<dyn Read> = if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("jsonl"))
    {
        Box::new(file)
    } else {
        archive = zip::ZipArchive::new(file)?;
        let names: Vec<_> = archive
            .file_names()
            .filter(|s| s.to_lowercase().ends_with(".jsonl"))
            .map(str::to_owned)
            .collect();
        ensure!(names.len() == 1, "Expected one JSONL manifest");
        Box::new(archive.by_name(&names[0])?)
    };
    let mut count = 0;
    let mut first = Value::Null;
    let mut suggested = "exact";
    for line in BufReader::new(input.take(256 * 1024 * 1024)).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(line.trim_start_matches('\u{feff}'))?;
        if row["split"] != "test" {
            continue;
        }
        count += 1;
        if count == index.max(1) {
            if let Some(text) = row[answer].as_str() {
                if let Ok(v) = serde_json::from_str::<Value>(text) {
                    if v.get("name").is_some() && v.get("arguments").is_some() {
                        suggested = "tool"
                    } else if v.is_object() || v.is_array() {
                        suggested = "json"
                    }
                } else if row[question]
                    .as_str()
                    .unwrap_or("")
                    .contains("Cite the page")
                {
                    suggested = "document"
                }
            }
            first = row;
        }
    }
    Ok(json!({"count":count,"first":first,"suggested":suggested}))
}

pub fn dataset_split(path: &Path, task: &str, options: &Value) -> Result<Value> {
    use std::process::Command;
    let temp = tempfile::tempdir()?;
    let payload = temp.path().join("options.json");
    let manifest = temp.path().join("examples.jsonl");
    std::fs::write(&payload, serde_json::to_vec(options)?)?;
    let runtime = std::env::current_exe()?.with_file_name("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_RUNTIME_PYTHON").unwrap_or_else(|| {
        if runtime.is_file() {
            runtime.into_os_string()
        } else {
            "python".into()
        }
    });
    let mut command = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let result = command
        .args([
            "-I",
            "-X",
            "utf8",
            "-c",
            include_str!("../tools/dataset_split.py"),
        ])
        .arg(path)
        .arg(payload)
        .arg(&manifest)
        .output()?;
    ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
            .lines()
            .last()
            .unwrap_or("Cannot read dataset")
    );
    let mut info: Value = serde_json::from_slice(&result.stdout)?;
    if options["apply"] == true && info.get("problem").is_none() {
        let dataset = if manifest.exists() {
            let parent =
                PathBuf::from(std::env::var_os("USERPROFILE").context("Home folder missing")?)
                    .join("Documents/AdaptML/datasets");
            std::fs::create_dir_all(&parent)?;
            let dir = tempfile::Builder::new()
                .prefix("import-")
                .tempdir_in(parent)?;
            let mut filename = PathBuf::from(path.file_name().context("Dataset filename missing")?);
            filename.set_extension("zip");
            let destination = dir.path().join(&filename);
            write_package(
                &destination,
                path,
                &json!({"metadata":{"task":task},"script":null,"manifest_override":manifest}),
            )?;
            dir.keep().join(filename)
        } else {
            path.to_owned()
        };
        info["dataset"] = json!(dataset);
    }
    Ok(info)
}
