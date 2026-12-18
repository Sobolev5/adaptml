//! Creates validated manual QA projects from recorded acceptance artifacts.
//! Does not train models or invent successful quality reports.
use adaptml::{knowledge::Knowledge, training, workspace};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::path::{Path, PathBuf};

fn load(path: &Path) -> Result<Knowledge> {
    workspace::load(path, 24, 896)?
        .knowledge
        .context("Missing project")
}
fn save(
    out: &Path,
    file: &str,
    name: &str,
    purpose: &str,
    mut p: Knowledge,
) -> Result<serde_json::Value> {
    p.name = name.into();
    p.validate()?;
    let path = out.join(file);
    ensure!(!path.exists(), "Refusing to overwrite {}", path.display());
    workspace::save_project(&path, &[None, None], None, false, "", &[], Some(&p))?;
    let restored = load(&path)?;
    ensure!(
        serde_json::to_value(&p)? == serde_json::to_value(&restored)?,
        "Project data changed: {file}"
    );
    ensure!(
        p.adapter.as_ref().map(training::fingerprint).transpose()?
            == restored
                .adapter
                .as_ref()
                .map(training::fingerprint)
                .transpose()?,
        "Document adapter changed"
    );
    for (kind, task) in &p.workflows.tasks {
        ensure!(
            task.adapter
                .as_ref()
                .map(training::fingerprint)
                .transpose()?
                == restored.workflows.tasks[kind]
                    .adapter
                    .as_ref()
                    .map(training::fingerprint)
                    .transpose()?,
            "Task adapter changed"
        );
    }
    Ok(json!({"file":file,"name":name,"purpose":purpose,"roundtrip":"PASS"}))
}
fn fresh(mut p: Knowledge) -> Knowledge {
    p.adapter = None;
    p.report = None;
    p.workflows.document_history.clear();
    p.workflows.document_step = "setup".into();
    for t in p.workflows.tasks.values_mut() {
        t.adapter = None;
        t.adapter_revision = None;
        t.reports.clear();
        t.history.clear();
        t.step = "setup".into();
    }
    p
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let source = PathBuf::from(args.get(1).context("acceptance artifact folder")?);
    let out = PathBuf::from(args.get(2).context("new output folder")?);
    std::fs::create_dir_all(&out)?;
    let mut manifest = Vec::new();
    for (n, kind, label) in [
        (1, "tools", "Телефон"),
        (2, "structured", "Погода JSON"),
        (3, "behavior", "Поддержка"),
        (4, "documents", "Инструкция PLANTA"),
    ] {
        let mut trained = load(&source.join(format!("{kind}.aml")))?;
        trained.workflows.document_step = "evaluate".into();
        for task in trained.workflows.tasks.values_mut() {
            task.step = "evaluate".into();
        }
        let start = fresh(trained.clone());
        if kind != "documents" {
            let t = &start.workflows.tasks[kind];
            std::fs::write(
                out.join(format!("{kind}-cases.json")),
                serde_json::to_vec_pretty(&t.cases)?,
            )?;
            if kind != "behavior" {
                std::fs::write(
                    out.join(format!("{kind}-schema.json")),
                    serde_json::to_vec_pretty(&t.schema)?,
                )?;
            }
        }
        manifest.push(save(
            &out,
            &format!("{n:02}-{kind}-start.aml"),
            &format!("{label} — с начала"),
            "Задача → данные → обучение → экзамен → экспорт",
            start,
        )?);
        manifest.push(save(
            &out,
            &format!("{:02}-{kind}-trained.aml", n + 4),
            &format!("{label} — обучено, качество проверить"),
            "Готовый адаптер и настоящие результаты; качество не считается принятым",
            trained,
        )?);
    }
    manifest.push(save(
        &out,
        "09-all-workflows.aml",
        "Четыре задачи — переключение",
        "Переключать задачи; проверить сохранность раздельных адаптеров и отчётов",
        load(&source.join("review.aml"))?,
    )?);
    let mut empty = fresh(load(&source.join("tools.aml"))?);
    empty
        .workflows
        .tasks
        .get_mut("tools")
        .unwrap()
        .cases
        .clear();
    manifest.push(save(
        &out,
        "10-tools-empty-data.aml",
        "Телефон — импорт данных",
        "Обучение недоступно до добавления данных; импорт tools-cases.json",
        empty,
    )?);
    let mut missing = fresh(load(&source.join("structured.aml"))?);
    missing
        .workflows
        .tasks
        .get_mut("structured")
        .unwrap()
        .cases
        .retain(|c| c.split != "train");
    manifest.push(save(
        &out,
        "11-weather-no-training.aml",
        "Погода — нет обучения",
        "Проверка доступна; обучение недоступно, пока нет train-примеров",
        missing,
    )?);
    let mut rag = fresh(load(&source.join("documents.aml"))?);
    rag.dataset = None;
    manifest.push(save(
        &out,
        "12-pdf-sources-only.aml",
        "PDF — только источники",
        "Поиск и чат без дообучения; отсутствие датасета не равно обучению",
        rag,
    )?);
    let mut stale = load(&source.join("structured.aml"))?;
    stale
        .workflows
        .tasks
        .get_mut("structured")
        .unwrap()
        .instructions
        .push_str("\nЕсли указан другой город, не подменяй его Москвой.");
    manifest.push(save(
        &out,
        "13-weather-stale-report.aml",
        "Погода — изменён контракт",
        "Старый отчёт должен требовать повторной проверки",
        stale,
    )?);
    std::fs::write(out.join("invalid-json.json"), b"{broken")?;
    std::fs::write(
        out.join("invalid-tool-cases.json"),
        serde_json::to_vec_pretty(
            &json!([{"input":"Wrong type sample","expected":{"name":"set_flashlight","arguments":{"enabled":"yes"}},"split":"train","group":""}]),
        )?,
    )?;
    std::fs::write(
        out.join("MANIFEST.json"),
        serde_json::to_vec_pretty(
            &json!({"model":"Qwen2.5-0.5B-Instruct from AdaptML-FirstLaunch","not_occ_qualification":true,"projects":manifest}),
        )?,
    )?;
    println!("{} AML projects saved and reopened", manifest.len());
    Ok(())
}
