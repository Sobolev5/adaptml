use super::{load_inner, Workspace, FILE_LIMIT};
use crate::{home, knowledge, training::Adapter};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

const WORKSPACE: &str = "workspace.safetensors";
const DATASET: &str = "tests/cases.jsonl";
const ADAPTER: &str = "adapter.safetensors";
const SCRIPT: &str = "scripts/home_simulator.py";
const CONFIG: &str = "config.json";
const TOOLS: &str = "tools.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    schema_version: u32,
    base_model: Option<knowledge::ModelIdentity>,
    files: BTreeMap<String, String>,
}

fn document_path(sha256: &str) -> String {
    format!("documents/{sha256}")
}

pub(super) fn save(
    path: &Path,
    project: Option<&knowledge::Knowledge>,
    save_workspace: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let workspace_file = tempfile::NamedTempFile::new_in(dir)?.into_temp_path();
    save_workspace(&workspace_file)?;
    let mut files = BTreeMap::new();
    files.insert(WORKSPACE.to_owned(), std::fs::read(&workspace_file)?);
    if let Some(project) = project {
        project.validate()?;
        let mut config = serde_json::to_value(project)?;
        config
            .as_object_mut()
            .context("Неверная конфигурация проекта")?
            .remove("dataset");
        files.insert(CONFIG.into(), serde_json::to_vec_pretty(&config)?);
        if let Some(dataset) = &project.dataset {
            files.insert(DATASET.into(), dataset.jsonl()?.into_bytes());
        }
        if let Some(adapter) = &project.adapter {
            files.insert(ADAPTER.into(), adapter.bytes()?);
        }
        for (kind, task) in &project.workflows.tasks {
            if let Some(adapter) = &task.adapter {
                files.insert(format!("adapters/{kind}.safetensors"), adapter.bytes()?);
            }
        }
        for doc in &project.documents {
            files.insert(document_path(&doc.sha256), doc.original.clone());
        }
        if project.home.is_some() {
            let (tools, script) = project.home_assets.as_ref().map_or_else(
                || (home::TOOLS_JSON.as_bytes(), home::SCRIPT.as_bytes()),
                |assets| (assets.tools.as_slice(), assets.script.as_slice()),
            );
            files.insert(TOOLS.into(), tools.to_vec());
            files.insert(SCRIPT.into(), script.to_vec());
        }
    }
    let mut manifest = Manifest {
        format: "adaptml".into(),
        schema_version: 1,
        base_model: project.and_then(|p| p.model.clone()),
        files: BTreeMap::new(),
    };
    for (name, data) in &files {
        ensure!(
            data.len() as u64 <= member_limit(name)?,
            "Вложение {name} слишком большое"
        );
        manifest.files.insert(name.clone(), knowledge::digest(data));
    }
    ensure!(
        files.values().map(|b| b.len() as u64).sum::<u64>() < FILE_LIMIT,
        "Проект превышает 256 МБ"
    );
    let mut output = tempfile::NamedTempFile::new_in(dir)?;
    let mut archive = ZipWriter::new(output.as_file_mut());
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    archive.start_file("manifest.json", opts)?;
    serde_json::to_writer_pretty(&mut archive, &manifest)?;
    for (name, data) in files {
        archive.start_file(name, opts)?;
        archive.write_all(&data)?;
    }
    let file = archive.finish()?;
    ensure!(
        file.metadata()?.len() <= FILE_LIMIT,
        "Проект превышает 256 МБ"
    );
    file.sync_all()?;
    output.persist(path).map_err(|e| e.error)?;
    Ok(())
}

fn member_limit(name: &str) -> Result<u64> {
    Ok(match name {
        "manifest.json" | TOOLS | SCRIPT => 64 * 1024,
        WORKSPACE => FILE_LIMIT,
        ADAPTER => 128 * 1024 * 1024,
        "adapters/tools.safetensors"
        | "adapters/structured.safetensors"
        | "adapters/behavior.safetensors" => 128 * 1024 * 1024,
        CONFIG => 8 * 1024 * 1024,
        DATASET => 1_500_000,
        _ if name
            .strip_prefix("documents/")
            .is_some_and(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit())) =>
        {
            knowledge::MAX_DOCUMENT as u64
        }
        _ => anyhow::bail!("Неизвестное вложение .aml: {name}"),
    })
}

pub(super) fn load(file: File, layers: usize, width: usize) -> Result<Workspace> {
    let mut archive = ZipArchive::new(file).context("Не удалось открыть контейнер .aml")?;
    ensure!(
        (2..=34).contains(&archive.len()),
        "Некорректный состав .aml"
    );
    let mut files = BTreeMap::new();
    let mut total = 0;
    for i in 0..archive.len() {
        let member = archive.by_index(i)?;
        let name = member.name().to_owned();
        let size = member.size();
        let limit = member_limit(&name)?;
        total += size.min(FILE_LIMIT + 1);
        ensure!(
            !files.contains_key(&name)
                && size <= limit
                && total <= FILE_LIMIT
                && member.compression() == CompressionMethod::Stored,
            "Некорректное вложение .aml: {name}"
        );
        let mut data = Vec::new();
        member.take(size + 1).read_to_end(&mut data)?;
        ensure!(data.len() as u64 == size, "Неверная длина вложения {name}");
        files.insert(name, data);
    }
    let manifest: Manifest = serde_json::from_slice(&required(&mut files, "manifest.json")?)?;
    ensure!(
        manifest.format == "adaptml" && manifest.schema_version == 1,
        "Неподдерживаемая версия .aml"
    );
    ensure!(
        manifest.files.len() == files.len(),
        "Неполный список вложений .aml"
    );
    for (name, data) in &files {
        ensure!(
            manifest.files.get(name) == Some(&knowledge::digest(data)),
            "SHA-256 не совпадает для {name}"
        );
    }
    let mut workspace = load_inner(&required(&mut files, WORKSPACE)?, layers, width)?;
    ensure!(
        workspace.knowledge.is_none(),
        "Вложенная конфигурация workspace .aml"
    );
    if let Some(config) = files.remove(CONFIG) {
        let mut project: knowledge::Knowledge = serde_json::from_slice(&config)?;
        ensure!(
            project.dataset.is_none() && project.model == manifest.base_model,
            "Некорректная конфигурация .aml"
        );
        ensure!(project.documents.len() <= 24, "Слишком много документов");
        for doc in &mut project.documents {
            doc.original = required(&mut files, &document_path(&doc.sha256))?;
        }
        if let Some(rows) = files.remove(DATASET) {
            project.dataset = Some(knowledge::Dataset::parse_jsonl(std::str::from_utf8(
                &rows,
            )?)?);
        }
        if let Some(adapter) = files.remove(ADAPTER) {
            project.adapter = Some(Adapter::from_bytes(&adapter)?);
        }
        for (kind, task) in &mut project.workflows.tasks {
            if let Some(bytes) = files.remove(&format!("adapters/{kind}.safetensors")) {
                task.adapter = Some(Adapter::from_bytes(&bytes)?);
            }
        }
        if project.home.is_some() {
            project.home_assets = Some(home::Assets {
                tools: required(&mut files, TOOLS)?,
                script: required(&mut files, SCRIPT)?,
            });
        }
        project.validate()?;
        let legacy = project.workflows.active.is_empty() && project.tool_studio.is_some();
        project.workflows.migrate(project.tool_studio.as_ref());
        if legacy {
            if let Some(task) = project.workflows.tasks.get_mut("tools") {
                task.adapter = project.adapter.take();
            }
        }
        workspace.knowledge = Some(project);
    } else {
        ensure!(
            manifest.base_model.is_none(),
            "В .aml нет конфигурации базовой модели"
        );
    }
    ensure!(files.is_empty(), "Лишние вложения .aml");
    Ok(workspace)
}

fn required(files: &mut BTreeMap<String, Vec<u8>>, name: &str) -> Result<Vec<u8>> {
    files
        .remove(name)
        .with_context(|| format!("В .aml нет {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{knowledge::Knowledge, workspace};

    #[test]
    fn portable_project_and_legacy_workspace_round_trip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("project.aml");
        let project = Knowledge::vacuum_manual()?;
        workspace::save_project(
            &path,
            &[None, None],
            None,
            true,
            "hello",
            &[],
            Some(&project),
        )?;
        let loaded = workspace::load(&path, 24, 896)?;
        let actual = loaded.knowledge.context("No project")?;
        assert_eq!(loaded.prompt, "hello");
        assert_eq!(actual.documents[0].original, project.documents[0].original);
        assert_eq!(
            actual.dataset.unwrap().counts(),
            project.dataset.unwrap().counts()
        );

        let saved = std::fs::read(&path)?;
        let mut damaged = saved.clone();
        let pdf = &project.documents[0].original;
        let offset = saved
            .windows(pdf.len())
            .position(|window| window == pdf)
            .context("Missing PDF bytes")?;
        damaged[offset + 8] ^= 1;
        let invalid = dir.path().join("invalid.aml");
        std::fs::write(&invalid, damaged)?;
        assert!(workspace::load(&invalid, 24, 896).is_err());

        let legacy = dir.path().join("legacy.mlb");
        workspace::save(&legacy, &[None, None], None, true, "legacy")?;
        assert_eq!(workspace::load(&legacy, 24, 896)?.prompt, "legacy");
        Ok(())
    }

    #[test]
    fn home_script_is_data_and_retains_its_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("home.aml");
        let mut project = Knowledge::smart_home();
        let external_script = b"raise RuntimeError('opening must not run this')".to_vec();
        project.home.as_mut().unwrap().door_open = true;
        project.home_assets = Some(home::Assets {
            tools: home::TOOLS_JSON.as_bytes().to_vec(),
            script: external_script.clone(),
        });
        let studio = project.tool_studio.as_mut().unwrap();
        let mut imported = studio.tools[0].clone();
        imported.name = "custom_tool".into();
        imported.source = Some("raise RuntimeError('opening AML must not run this')".into());
        studio.tools.push(imported);
        let expected_studio = serde_json::to_value(studio)?;
        workspace::save_project(&path, &[None, None], None, true, "", &[], Some(&project))?;
        let project = workspace::load(&path, 24, 896)?
            .knowledge
            .context("No project")?;
        assert!(project.home.unwrap().door_open);
        assert_eq!(project.home_assets.unwrap().script, external_script);
        assert_eq!(
            serde_json::to_value(project.tool_studio.unwrap())?,
            expected_studio
        );
        Ok(())
    }
}
