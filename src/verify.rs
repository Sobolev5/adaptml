use anyhow::{ensure, Context, Result};
use adaptml::debugger::{Controller, Stage};
use adaptml::engine::{self, Engine, Settings};
use std::path::Path;
use std::sync::{atomic::AtomicBool, Arc};
use std::time::Duration;

pub fn self_test(dir: &Path) -> Result<serde_json::Value> {
    let files = adaptml::weights::WeightFiles::from_dir(dir)?;
    let catalog = adaptml::catalog::Catalog::from_weights(&files)?;
    let sample = catalog.sample("model.layers.14.self_attn.q_proj.weight")?;
    ensure!(
        !sample.is_empty() && sample.iter().any(|&v| v != 0.0),
        "Нет значений для просмотра"
    );
    let tokens = engine::tokenize(dir, "Привет, мир!", false)?;
    ensure!(!tokens.is_empty(), "Пустая токенизация");
    let mut engine = Engine::load(dir)?;
    let cancel = AtomicBool::new(false);
    let mut settings = Settings {
        max_tokens: 8,
        ..Settings::default()
    };
    let prompt = "What is the capital of France? Answer in one word.";
    let a = engine.generate(prompt, settings.clone(), &cancel, |_| {})?;
    let replay = engine.generate(prompt, settings.clone(), &cancel, |_| {})?;
    ensure!(
        !a.steps.is_empty() && a.first_difference(&replay).is_none() && a.same_input(&replay),
        "Greedy не воспроизвёл токены"
    );
    ensure!(
        a.steps
            .iter()
            .zip(&replay.steps)
            .all(|(a, b)| a.choices[0].logit.to_bits() == b.choices[0].logit.to_bits()),
        "В одинаковом CPU-прогоне разошлись логиты"
    );
    ensure!(
        a.text.contains("Paris"),
        "Модель не ответила Paris: {}",
        a.text
    );
    if engine::requested_backend() == "cpu" {
        ensure!(
            a.layer_profile.len() == 24
                && a.layer_profile
                    .iter()
                    .all(|l| l.calls == a.steps.len() && l.wall_us >= l.attention_us + l.mlp_us),
            "Неполная CPU-трасса времени"
        );
    }
    let quick_capture = engine.generate(
        prompt,
        Settings {
            inspect_prompt: false,
            ..settings.clone()
        },
        &cancel,
        |_| {},
    )?;
    ensure!(
        quick_capture.first_difference(&a).is_none()
            && quick_capture.steps[0].choices[0].logit.to_bits()
                == a.steps[0].choices[0].logit.to_bits(),
        "Захват активаций изменил вычисление"
    );
    let lens = engine.lens(&a.steps[0].layers, &[a.steps[0].id])?;
    ensure!(
        lens.len() == 24 && lens.last().context("Нет последнего слоя")?.top.id == a.steps[0].id,
        "Последний слой Logit Lens не согласуется с генерацией"
    );
    let first = &a.steps[0].layers;
    ensure!(
        first.iter().all(|l| l.len() == 896),
        "Неверная ширина активации"
    );

    engine.fit_concept(
        "Test",
        14,
        &["A joyful surprise!".to_owned()],
        &["A routine event.".to_owned()],
        &cancel,
    )?;
    settings.strength = 2.0;
    settings.concept = "Test".into();
    settings.max_tokens = 1;
    let steer = engine.generate(prompt, settings.clone(), &cancel, |_| {})?;
    let (_, steer_delta) = adaptml::math::distance(&first[14], &steer.steps[0].layers[14]);
    ensure!(
        (steer_delta - 2.0).abs() < 1e-3,
        "Steering должен вносить сдвиг с нормой 2: {steer_delta}"
    );
    let out =
        std::env::temp_dir().join(format!("adaptml-test-{}.safetensors", std::process::id()));
    engine::export_vector(&steer, &out)?;
    let vector = std::fs::read(&out)?;
    std::fs::remove_file(out)?;
    ensure!(
        safetensors::SafeTensors::deserialize(&vector)?
            .tensor("control_vector")?
            .shape()
            == [896],
        "Экспортируемый вектор имеет неверную форму"
    );

    settings.strength = 0.0;
    settings.muted = vec![14];
    let muted = engine.generate(prompt, settings.clone(), &cancel, |_| {})?;
    ensure!(
        muted.steps[0].layers[14][14] == 0.0,
        "Knockout не обнулил координату"
    );
    settings.muted.clear();
    settings.boost = 5.0;
    settings.boost_bytes = Some((0, 4));
    let boosted = engine.generate(prompt, settings.clone(), &cancel, |_| {})?;
    let (_, boost_before) = adaptml::math::distance(&first[13], &boosted.steps[0].layers[13]);
    let (_, boost_after) = adaptml::math::distance(&first[14], &boosted.steps[0].layers[14]);
    ensure!(
        boost_before == 0.0 && boost_after > 0.0,
        "Усиление должно начинаться на целевом слое"
    );

    engine.quick_fix("Fix #1", prompt, "London", "Paris", 14, &cancel)?;
    settings.boost = 1.0;
    settings.boost_bytes = None;
    settings.concept = "Fix #1".into();
    settings.strength = 2.0;
    let fixed = engine.generate(prompt, settings, &cancel, |_| {})?;
    let scores = engine.scan("What a delightful day!", 14, &cancel)?;
    ensure!(
        scores.iter().any(|(name, _)| name == "Fix #1") && scores.len() == 8,
        "Скан не вернул все концепты"
    );
    let control = Arc::new(Controller::default());
    control.set_breakpoints(&std::collections::BTreeMap::from([(
        (14, Stage::Output),
        "activation.norm > 0".into(),
    )]))?;
    control.begin(true);
    let peer = control.clone();
    let (send, recv) = std::sync::mpsc::channel::<adaptml::debugger::Paused>();
    let driver = std::thread::spawn(move || -> Result<f32> {
        let run = || -> Result<f32> {
            let frame = recv.recv_timeout(Duration::from_secs(30))?;
            ensure!(
                frame.location.layer == 14
                    && frame.location.stage == Stage::Output
                    && frame.values.len() == 896
                    && frame.cause == "Условная точка останова",
                "Некорректная пауза"
            );
            let changed = frame.values[0] + 1.0;
            peer.edit(0, changed)?;
            peer.command("layer")?;
            let frame = recv.recv_timeout(Duration::from_secs(30))?;
            ensure!(
                frame.location.layer == 15 && frame.location.stage == Stage::Output,
                "Step Layer остановился не на следующем слое"
            );
            peer.command("token")?;
            let frame = recv.recv_timeout(Duration::from_secs(30))?;
            ensure!(
                frame.location.stage == Stage::Token && frame.emitted.is_some(),
                "Step Token не дождался выбора токена"
            );
            peer.replace_breakpoints(Default::default());
            peer.command("continue")?;
            Ok(changed)
        };
        let result = run();
        if result.is_err() {
            let _ = peer.command("stop");
        }
        result
    });
    let debug = engine.generate_controlled(
        prompt,
        Settings {
            max_tokens: 6,
            ..Settings::default()
        },
        &cancel,
        &control,
        &|frame| {
            let _ = send.send(frame);
        },
        |_| {},
    )?;
    control.finish();
    let changed = driver
        .join()
        .map_err(|_| anyhow::anyhow!("Поток теста отладчика завершился ошибкой"))??;
    ensure!(
        debug.edits.len() == 1 && debug.steps[0].layers[14][0] == changed,
        "Правка не сохранена в вычисленном слое"
    );
    let debug_replay = engine.replay(&debug, &cancel, |_| {})?;
    ensure!(
        debug_replay.first_difference(&debug).is_none()
            && debug_replay.steps[0].layers[14][0] == changed,
        "Replay не применил сохранённую правку"
    );
    let attention = engine.attention(&a, 14, a.input_tokens.len() - 1, &cancel)?;
    ensure!(
        attention.rows.len() == 14
            && attention.kv_heads == 2
            && attention
                .rows
                .iter()
                .all(|r| (r.iter().sum::<f32>() - 1.0).abs() < 1e-5),
        "Недопустимое распределение GQA"
    );
    let patched = Engine::patch_from(&a, 14, a.input_tokens.len() - 1, 1.0)?;
    let patched_run = engine.generate(
        prompt,
        Settings {
            patch: Some(patched),
            layer: 14,
            strength: 1.0,
            concept: "Test".into(),
            max_tokens: 1,
            ..Settings::default()
        },
        &cancel,
        |_| {},
    )?;
    ensure!(
        patched_run.steps[0].layers[14] == a.steps[0].layers[14],
        "Patch не восстанавливает состояние донора"
    );
    let alternative = a.steps[0].choices[1].id;
    let forced = engine.generate(
        prompt,
        Settings {
            forced: vec![alternative],
            max_tokens: 1,
            ..Settings::default()
        },
        &cancel,
        |_| {},
    )?;
    ensure!(
        forced.steps[0].id == alternative,
        "Закреплённый токен не применился"
    );
    let sampled_settings = Settings {
        max_tokens: 3,
        sampling: adaptml::sampling::Sampling {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            seed: 42,
            ..Default::default()
        },
        ..Settings::default()
    };
    let sampled = engine.generate(prompt, sampled_settings.clone(), &cancel, |_| {})?;
    let sampled_again = engine.generate(prompt, sampled_settings, &cancel, |_| {})?;
    ensure!(
        sampled.first_difference(&sampled_again).is_none()
            && sampled.steps[0].sampling_probability.is_some(),
        "Seed не воспроизводит sampling"
    );
    let plan = adaptml::script::Plan::parse(
        &serde_json::json!({"prompt":prompt,"target_id":59604,"layers":[13,14],
        "mode":{"op":"ablation","coordinates":[0]}})
        .to_string(),
    )?;
    let measurements = plan.execute(&mut engine, None, &cancel, |_, _| {})?;
    ensure!(
        measurements.rows.len() == 2
            && measurements.rows.iter().all(|m| m.target_probability > 0.0),
        "Сценарий не вернул вероятности модели"
    );
    let sample = vec![
        a.steps[0].layers[0].as_slice(),
        a.steps[0].layers[14].as_slice(),
    ];
    let basis = adaptml::math::PcaBasis::fit(&sample).context("Не удалось создать базу теста")?;
    let workspace = tempfile::tempdir()?;
    let path = workspace.path().join("test.mlb");
    adaptml::workspace::save_archive(
        &path,
        &[Some(Box::new(a.clone())), Some(Box::new(debug))],
        Some(&basis),
        true,
        prompt,
        &[
            adaptml::workspace::Branch {
                id: 1,
                parent: None,
                name: "Saved A".into(),
                run: Box::new(a.clone()),
            },
            adaptml::workspace::Branch {
                id: 2,
                parent: Some(1),
                name: "Variant".into(),
                run: Box::new(patched_run),
            },
        ],
    )?;
    let saved = adaptml::workspace::load(&path, 24, 896)?;
    ensure!(
        saved.baseline_basis
            && saved.prompt == prompt
            && saved.runs[1].as_ref().context("Нет B")?.edits.len() == 1
            && saved.branches.len() == 2
            && saved.branches[1].parent == Some(1)
            && saved
                .basis
                .as_ref()
                .is_some_and(|p| p.transform(&sample) == basis.transform(&sample)),
        "Рабочая область не воспроизводится"
    );

    Ok(serde_json::json!({
        "weights_sha256": a.weights_sha256, "tensor_count": catalog.entries.len(),
        "prompt": prompt, "answer": a.text, "token_ids": a.steps.iter().map(|s| s.id).collect::<Vec<_>>(),
        "first_token_ms": a.first_token_ms, "elapsed_ms": a.elapsed_ms,
        "generated_steps": a.steps.len(), "logit_lens_layers": lens.len(),
        "repeat_matches": true, "knockout": true, "steering_delta": steer_delta,
        "attention_delta": boost_after, "fix_output": fixed.text, "scan_concepts": scores.len(),
        "russian_tokens": tokens, "capture_equivalence":true,
        "breakpoint_step_layer_and_token":true, "paused_residual_edit_and_replay":true,
        "workspace_roundtrip":true, "attention_heads":attention.rows.len(),
        "weight_parts":files.shards.len(),"conditional_breakpoint_and_watch":true,
        "seeded_sampling":true,"teacher_forcing":true,"activation_patch":true,"branch_roundtrip":true,
        "script_measurements":measurements.rows.len(), "profile_layers":a.layer_profile.len()
    }))
}
