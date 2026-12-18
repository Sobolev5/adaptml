use adaptml::{
    engine::{Engine, Run, Settings},
    knowledge::{
        evaluation::{self, Mode},
        Knowledge, Split,
    },
    training::{self, Adapter, TrainConfig},
    workspace,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    sync::atomic::AtomicBool,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn open(path: &Path, engine: &Engine) -> Result<workspace::Workspace> {
    let c = &engine.model.config;
    workspace::load(path, c.num_hidden_layers, c.hidden_size)
}

fn logits(run: &Run) -> Result<Vec<(u32, u32)>> {
    Ok(run
        .steps
        .first()
        .context("Нет логитов первого токена")?
        .choices
        .iter()
        .map(|c| (c.id, c.logit.to_bits()))
        .collect())
}

pub fn self_test(model: &Path, portable: &Path) -> Result<Value> {
    let start = Instant::now();
    let mut engine = Engine::load(model)?;
    let cancel = AtomicBool::new(false);
    let mut project = Knowledge::kolobok()?;
    project.model = Some(project.check_model(&engine)?);
    let question = "Какого цвета камешек лежал на лесной тропе в учебной версии?";
    let pair = evaluation::compare(&mut engine, &project, question, Mode::Rag, &cancel)
        .context("Захват Base/RAG")?;
    let layers = engine.model.config.num_hidden_layers;
    for run in [&pair.baseline, &pair.candidate] {
        let captured = run
            .prompt_layers
            .as_ref()
            .context("Нет активаций промпта")?;
        ensure!(
            captured.len() == run.input_tokens.len()
                && captured.iter().all(|row| row.len() == layers),
            "Трасса токенов неполная"
        );
    }
    ensure!(
        pair.candidate_answer
            .sources
            .iter()
            .any(|s| s.included && s.text.to_lowercase().contains("синий камешек")),
        "Поиск потерял исходный фрагмент"
    );

    let adapter = training::train(
        &mut engine,
        &project,
        TrainConfig::default(),
        &cancel,
        |_, _, _| {},
    )
    .context("Обучение LoRA")?;
    ensure!(
        !adapter.modules.is_empty()
            && adapter.modules.iter().flat_map(|m| &m.b).any(|x| *x != 0.0)
            && adapter.report.final_loss < adapter.report.initial_loss,
        "LoRA не уменьшила loss обучающей выборки"
    );
    let adapter = Adapter::from_bytes(&adapter.bytes()?)?;
    let settings = Settings {
        max_tokens: 1,
        inspect_prompt: false,
        ..Default::default()
    };
    let prompt = evaluation::baseline_prompt(question);
    let before = engine.generate(&prompt, settings.clone(), &cancel, |_| {})?;
    engine.use_adapter(Some(&adapter))?;
    let after = engine.generate(&prompt, settings.clone(), &cancel, |_| {})?;
    engine.use_adapter(None)?;
    let reset = engine.generate(&prompt, settings, &cancel, |_| {})?;
    ensure!(
        logits(&before)? == logits(&reset)? && logits(&before)? != logits(&after)?,
        "Установка или снятие LoRA нарушает воспроизведение логитов"
    );
    let adapter_report = adapter.report.clone();
    project.adapter = Some(adapter);

    let evaluation = evaluation::evaluate(&mut engine, &project, Split::Test, &cancel, |_, _| {})
        .context("Четырёхсторонняя оценка Test")?;
    project.report = Some(evaluation.clone());
    workspace::save_project(portable, &[None, None], None, true, "", &[], Some(&project))?;
    let suffix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temp = std::env::temp_dir().join(format!(
        "AdaptML-relocation-{}-{suffix}",
        std::process::id()
    ));
    fs::create_dir(&temp)?;
    let extension = portable.extension().unwrap_or_default();
    let relocated = temp.join("relocated").with_extension(extension);
    let damaged = temp.join("damaged").with_extension(extension);
    let result = (|| {
        fs::copy(portable, &relocated)?;
        let reopened = open(&relocated, &engine)?
            .knowledge
            .context("Нет проекта после переноса")?;
        ensure!(
            project.documents[0].original == reopened.documents[0].original,
            "При переносе изменился PDF"
        );
        ensure!(
            training::fingerprint(
                reopened
                    .adapter
                    .as_ref()
                    .context("Нет LoRA после переноса")?
            )? == evaluation
                .adapter_sha256
                .as_deref()
                .context("Нет отпечатка LoRA")?,
            "При переносе изменился адаптер"
        );
        let rerun = evaluation::ask(&mut engine, &reopened, question, Mode::Rag, &cancel)?;
        ensure!(
            rerun.text == pair.candidate_answer.text
                && rerun.citations == pair.candidate_answer.citations,
            "Ответ после переноса изменился"
        );
        let mut bytes = fs::read(&relocated)?;
        let pdf = b"%PDF-1.";
        let offset = bytes
            .windows(pdf.len())
            .position(|w| w == pdf)
            .context("PDF не встроен")?;
        bytes[offset] ^= 1;
        fs::write(&damaged, bytes)?;
        ensure!(
            open(&damaged, &engine).is_err(),
            "Повреждённое вложение принято"
        );
        Ok::<_, anyhow::Error>(rerun)
    })();
    let _ = fs::remove_file(relocated);
    let _ = fs::remove_file(damaged);
    let _ = fs::remove_dir(temp);
    let rerun = result?;
    Ok(json!({
        "version": env!("CARGO_PKG_VERSION"), "passed": true, "runtime": evaluation.runtime,
        "elapsed_ms": start.elapsed().as_millis(), "workspace_bytes": fs::metadata(portable)?.len(),
        "question": question, "baseline": pair.baseline_answer, "rag": pair.candidate_answer,
        "tokens_captured": [pair.baseline.input_tokens.len(), pair.candidate.input_tokens.len()],
        "layers_per_token": layers, "training": adapter_report,
        "adapter_changed_logits": true, "adapter_removal_restored_logits": true,
        "portable": {"relocated": true, "tampered_pdf_rejected": true, "rerun": rerun},
        "evaluation": evaluation
    }))
}

pub fn ask(model: &Path, path: &Path, question: &str, mode: Mode) -> Result<Value> {
    let mut engine = Engine::load(model)?;
    let project = open(path, &engine)?
        .knowledge
        .context("В файле нет проекта Workflow")?;
    let result = evaluation::ask(
        &mut engine,
        &project,
        question,
        mode,
        &AtomicBool::new(false),
    )?;
    Ok(json!({"mode":mode,"result":result}))
}

pub fn export(model: &Path, portable: &Path, output: &Path) -> Result<Value> {
    let engine = Engine::load(model)?;
    let project = open(portable, &engine)?
        .knowledge
        .context("В файле нет Workflow")?;
    adaptml::gguf_export::export(
        &engine,
        &project,
        model,
        output,
        &AtomicBool::new(false),
        |_, _, _| {},
    )?;
    Ok(json!({"passed":true,"file":output,"bytes":fs::metadata(output)?.len()}))
}

pub fn tiny_test(model: &Path, portable: &Path, output: &Path) -> Result<Value> {
    let started = Instant::now();
    let cancel = AtomicBool::new(false);
    let mut engine = Engine::load(model)?;
    ensure!(
        engine.model.config.model_type == "llama" && engine.model.config.hidden_size == 576,
        "Тест рассчитан на SmolLM2 135M"
    );
    let mut project = Knowledge::routing()?;
    project.model = Some(project.check_model(&engine)?);
    let config = TrainConfig {
        epochs: 8,
        rank: 4,
        learning_rate: 0.015,
        ..TrainConfig::default()
    };
    let adapter = training::train(&mut engine, &project, config, &cancel, |_, _, _| {})?;
    ensure!(
        adapter.report.final_loss < adapter.report.initial_loss,
        "Обучение не уменьшило train loss"
    );
    let training_report = adapter.report.clone();
    project.adapter = Some(adapter);
    let validation =
        evaluation::evaluate(&mut engine, &project, Split::Validation, &cancel, |_, _| {})?;
    let test = evaluation::evaluate(&mut engine, &project, Split::Test, &cancel, |_, _| {})?;
    let example = test.completed[1]
        .cases
        .first()
        .context("Нет тестовых примеров")?;
    let comparison = evaluation::compare(
        &mut engine,
        &project,
        &example.question,
        Mode::Lora,
        &cancel,
    )?;
    ensure!(
        logits(&comparison.baseline)? != logits(&comparison.candidate)?,
        "LoRA не изменила логиты"
    );
    project.report = Some(test.clone());
    workspace::save_project(portable, &[None, None], None, true, "", &[], Some(&project))?;
    let reopened = open(portable, &engine)?
        .knowledge
        .context("Не открыт экспортированный проект")?;
    adaptml::gguf_export::export(&engine, &reopened, model, output, &cancel, |_, _, _| {})?;
    Ok(json!({
        "passed":true,"model":"SmolLM2-135M-Instruct","layers":engine.model.config.num_hidden_layers,
        "elapsed_ms":started.elapsed().as_millis(),"gguf_bytes":fs::metadata(output)?.len(),
        "training":training_report,"validation":validation,"test":test,
        "example":{"question":example.question,"a":comparison.baseline_answer,"b":comparison.candidate_answer}
    }))
}

pub fn manual_test(model: &Path, portable: &Path, output: &Path) -> Result<Value> {
    let started = Instant::now();
    let cancel = AtomicBool::new(false);
    let mut engine = Engine::load(model)?;
    let mut project = Knowledge::vacuum_manual()?;
    project.model = Some(project.check_model(&engine)?);
    let adapter = training::train(
        &mut engine,
        &project,
        training::manual_config(),
        &cancel,
        |_, _, _| {},
    )?;
    ensure!(
        adapter.report.final_loss < adapter.report.initial_loss,
        "Train loss не снизился"
    );
    let training_report = adapter.report.clone();
    project.adapter = Some(adapter);
    let question = project
        .dataset
        .as_ref()
        .and_then(|d| d.rows.iter().find(|r| r.split == Split::Test))
        .context("Нет тестового вопроса")?
        .question
        .clone();
    let pair = evaluation::compare(&mut engine, &project, &question, Mode::Hybrid, &cancel)?;
    ensure!(
        pair.baseline_mode == Mode::Rag
            && pair.baseline_answer.model_prompt == pair.candidate_answer.model_prompt,
        "Ожидался одинаковый промпт для Base + RAG и LoRA + RAG"
    );
    ensure!(
        logits(&pair.baseline)? != logits(&pair.candidate)?,
        "LoRA не изменила логиты"
    );
    let test = evaluation::evaluate(&mut engine, &project, Split::Test, &cancel, |_, _| {})?;
    project.report = Some(test.clone());
    workspace::save_project(portable, &[None, None], None, true, "", &[], Some(&project))?;
    let reopened = open(portable, &engine)?
        .knowledge
        .context("Проект .aml пуст")?;
    adaptml::gguf_export::export(&engine, &reopened, model, output, &cancel, |_, _, _| {})?;
    Ok(
        json!({"passed":true,"runtime":test.runtime,"elapsed_ms":started.elapsed().as_millis(),
        "gguf_bytes":fs::metadata(output)?.len(),"training":training_report,"test":test,
        "question":question,"baseline":pair.baseline_answer,"adapted":pair.candidate_answer}),
    )
}
