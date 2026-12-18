use crate::debugger::{Controller, Paused};
use crate::engine::{AttentionProbe, Engine, LensRow, Run, Settings, Trajectory};
use crate::knowledge::{evaluation, Document, Index, Knowledge, Split};
use crate::script::{Plan, Report};
use crate::training::{self, Adapter, TrainConfig};
use anyhow::{ensure, Context, Result};
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, mpsc, Arc};

pub enum Command {
    PythonWorkflow(String),
    DocumentAsk {
        project: Box<Knowledge>,
        question: String,
        adapted: bool,
    },
    Adaptation(crate::adaptation::Task),
    ToolStudio(crate::tool_studio::Task),
    Runtime(serde_json::Value),
    Load(PathBuf, String),
    Example,
    KnowledgeTemplate,
    RoutingTemplate,
    VacuumTemplate,
    HomePreview {
        state: crate::home::State,
        text: String,
    },
    HomeExecute {
        state: crate::home::State,
        call: crate::home::Call,
    },
    KnowledgeImport(PathBuf),
    KnowledgeIndex(Box<Knowledge>),
    KnowledgeCompare {
        project: Box<Knowledge>,
        question: String,
        mode: evaluation::Mode,
    },
    KnowledgeEval {
        project: Box<Knowledge>,
        split: Split,
    },
    KnowledgeTrain {
        project: Box<Knowledge>,
        config: TrainConfig,
    },
    KnowledgeExportGguf {
        project: Box<Knowledge>,
        directory: PathBuf,
        output: PathBuf,
    },
    Script {
        plan: Plan,
        donor: Option<Box<Run>>,
    },
    Attention {
        run: Box<Run>,
        comparison: Option<Box<Run>>,
        layer: usize,
        position: usize,
        adapter: Option<Box<Adapter>>,
    },
    Replay {
        slot: usize,
        run: Box<Run>,
        adapter: Option<Box<Adapter>>,
    },
    Run {
        slot: usize,
        prompt: String,
        settings: Settings,
        breakpoints: bool,
    },
    Lens {
        a: Option<Trajectory>,
        b: Option<Trajectory>,
        candidates: Vec<u32>,
        adapter_ids: [Option<String>; 2],
        adapter: Option<Box<Adapter>>,
    },
    Fit {
        name: String,
        layer: usize,
        plus: Vec<String>,
        minus: Vec<String>,
    },
    Fix {
        name: String,
        prompt: String,
        bad: String,
        good: String,
        layer: usize,
    },
    Scan {
        text: String,
        layer: usize,
    },
}

pub enum Event {
    PythonLine(String),
    PythonFinished,
    DocumentAnswer(String, crate::knowledge::evaluation::Answer, Box<Run>),
    Adaptation(crate::adaptation::Output),
    ToolStudio(crate::tool_studio::Output),
    RuntimeProgress(serde_json::Value),
    RuntimeResult(String, serde_json::Value),
    Ready((String, String)),
    KnowledgeTemplate(Box<Knowledge>),
    HomeTrace(crate::home::Trace),
    KnowledgeImported(Document),
    KnowledgeIndex(usize),
    KnowledgePair(evaluation::Pair),
    KnowledgeReport(evaluation::Report),
    KnowledgeAdapter(Box<Adapter>),
    KnowledgeGgufExported(PathBuf),
    KnowledgeProgress(String, usize, usize),
    ScriptProgress(usize, usize),
    Script(Report),
    Paused(Paused),
    Attention(AttentionProbe, Option<AttentionProbe>),
    Example {
        a: Box<Run>,
        b: Box<Run>,
        position: usize,
        lens: [Vec<LensRow>; 2],
    },
    Replayed {
        slot: usize,
        run: Box<Run>,
        matches: bool,
    },
    Text(String),
    Generated(usize, Box<Run>),
    Lens(Vec<LensRow>, Vec<LensRow>),
    Concept(String, usize, bool),
    Scan(Vec<(String, f32)>),
    Error(String),
}

pub fn start(
    cancel: Arc<AtomicBool>,
    controller: Arc<Controller>,
    notify: impl Fn(Event) + Send + 'static,
) -> mpsc::Sender<Command> {
    let (send, commands) = mpsc::channel();
    std::thread::Builder::new()
        .name("adaptml-model".into())
        .spawn(move || {
            let mut engine = None;
            let mut runtime = None;
            for cmd in commands {
                let result: Result<Event> = (|| {
                    let cmd = match cmd {
                        Command::PythonWorkflow(source) => {
                            crate::python_workflow::run(source, &cancel, |line| {
                                notify(Event::PythonLine(line))
                            })?;
                            return Ok(Event::PythonFinished);
                        }
                        Command::DocumentAsk {
                            project,
                            question,
                            adapted,
                        } => {
                            let model = engine.as_mut().context("Load a research model")?;
                            let (run, answer) =
                                evaluation::chat(model, &project, &question, adapted, &cancel)?;
                            return Ok(Event::DocumentAnswer(question, answer, run));
                        }
                        Command::Adaptation(task) => {
                            let model = engine
                                .as_mut()
                                .context("Load a native research model before adapting")?;
                            let result = crate::adaptation::perform_with_progress(
                                task,
                                model,
                                &cancel,
                                |stage, done, total| {
                                    notify(Event::KnowledgeProgress(stage.into(), done, total))
                                },
                            );
                            model.use_adapter(None)?;
                            return Ok(Event::Adaptation(result?));
                        }
                        Command::ToolStudio(task) => {
                            let result = crate::tool_studio::perform(
                                task,
                                engine.as_mut(),
                                &cancel,
                                |done, total| {
                                    notify(Event::KnowledgeProgress(
                                        "Tool Studio".into(),
                                        done,
                                        total,
                                    ))
                                },
                            );
                            if let Some(model) = engine.as_mut() {
                                model.use_adapter(None)?;
                            }
                            return Ok(Event::ToolStudio(result?));
                        }
                        Command::Runtime(payload) => {
                            let operation = payload["operation"].as_str().unwrap_or("").to_owned();

                            if runtime.is_none() {
                                runtime = Some(crate::model_runtime::Runtime::start()?);
                            }
                            let value =
                                runtime.as_mut().unwrap().request(payload, &cancel, |p| {
                                    notify(Event::RuntimeProgress(p))
                                })?;
                            if operation == "load" {
                                engine = None;
                            }
                            return Ok(Event::RuntimeResult(operation, value));
                        }
                        Command::Load(dir, device) => {
                            let model = Engine::load_on(&dir, &device)?;
                            runtime = None;
                            let identity = model.identity();
                            engine = Some(model);
                            return Ok(Event::Ready(identity));
                        }
                        Command::KnowledgeTemplate => {
                            return Ok(Event::KnowledgeTemplate(Box::new(Knowledge::kolobok()?)))
                        }
                        Command::RoutingTemplate => {
                            return Ok(Event::KnowledgeTemplate(Box::new(Knowledge::routing()?)))
                        }
                        Command::VacuumTemplate => {
                            return Ok(Event::KnowledgeTemplate(Box::new(
                                Knowledge::vacuum_manual()?,
                            )))
                        }
                        Command::HomePreview { state, text } => {
                            return Ok(Event::HomeTrace(crate::home::preview(&state, &text)?))
                        }
                        Command::HomeExecute { state, call } => {
                            return Ok(Event::HomeTrace(crate::home::execute(&state, &call)?))
                        }
                        Command::KnowledgeImport(path) => {
                            return Ok(Event::KnowledgeImported(Document::from_path(&path)?))
                        }
                        Command::KnowledgeIndex(project) => {
                            return Ok(Event::KnowledgeIndex(
                                Index::build(&project.documents, &project.retrieval)?.len(),
                            ))
                        }
                        other => other,
                    };
                    let model = engine.as_mut().context("Модель ещё не загружена")?;
                    match cmd {
                        Command::Load(..)
                        | Command::ToolStudio(_)
                        | Command::Adaptation(_)
                        | Command::DocumentAsk { .. }
                        | Command::PythonWorkflow(_)
                        | Command::Runtime(_)
                        | Command::KnowledgeTemplate
                        | Command::RoutingTemplate
                        | Command::VacuumTemplate
                        | Command::HomePreview { .. }
                        | Command::HomeExecute { .. }
                        | Command::KnowledgeImport(_)
                        | Command::KnowledgeIndex(_) => unreachable!(),
                        Command::KnowledgeCompare {
                            project,
                            question,
                            mode,
                        } => Ok(Event::KnowledgePair(evaluation::compare(
                            model, &project, &question, mode, &cancel,
                        )?)),
                        Command::KnowledgeEval { project, split } => {
                            let report = evaluation::evaluate(
                                model,
                                &project,
                                split,
                                &cancel,
                                |done, total| {
                                    notify(Event::KnowledgeProgress(
                                        "Evaluation".into(),
                                        done,
                                        total,
                                    ))
                                },
                            )?;
                            Ok(Event::KnowledgeReport(report))
                        }
                        Command::KnowledgeTrain { project, config } => {
                            project.check_model(model)?;
                            let adapter = training::train(
                                model,
                                &project,
                                config,
                                &cancel,
                                |stage, done, total| {
                                    notify(Event::KnowledgeProgress(stage.into(), done, total))
                                },
                            )?;
                            Ok(Event::KnowledgeAdapter(Box::new(adapter)))
                        }
                        Command::KnowledgeExportGguf {
                            project,
                            directory,
                            output,
                        } => {
                            crate::gguf_export::export(
                                model,
                                &project,
                                &directory,
                                &output,
                                &cancel,
                                |stage, done, total| {
                                    notify(Event::KnowledgeProgress(stage.into(), done, total))
                                },
                            )?;
                            Ok(Event::KnowledgeGgufExported(output))
                        }
                        Command::Script { plan, donor } => Ok(Event::Script(plan.execute(
                            model,
                            donor.as_deref(),
                            &cancel,
                            |done, total| notify(Event::ScriptProgress(done, total)),
                        )?)),
                        Command::Attention {
                            run,
                            comparison,
                            layer,
                            position,
                            adapter,
                        } => {
                            set_recorded_adapter(
                                model,
                                run.adapter_sha256.as_deref(),
                                adapter.as_deref(),
                            )?;
                            let a = model.attention(&run, layer, position, &cancel)?;
                            let b = comparison
                                .map(|run| {
                                    set_recorded_adapter(
                                        model,
                                        run.adapter_sha256.as_deref(),
                                        adapter.as_deref(),
                                    )?;
                                    model.attention(&run, layer, position, &cancel)
                                })
                                .transpose()?;
                            Ok(Event::Attention(a, b))
                        }
                        Command::Example => {
                            let prompt = "Explain how a neural network thinks.";
                            let base = Settings {
                                layer: 14
                                    .min(model.model.config.num_hidden_layers.saturating_sub(1)),
                                ..Settings::default()
                            };
                            let a = model.generate(prompt, base.clone(), &cancel, |_| {})?;
                            let b = model.generate(
                                prompt,
                                Settings {
                                    strength: 1.5,
                                    concept: "Поэтичность".to_owned(),
                                    ..base
                                },
                                &cancel,
                                |_| {},
                            )?;
                            let range = crate::engine::user_range(&model.model.config, prompt);
                            let position = a
                                .input_tokens
                                .iter()
                                .position(|t| {
                                    t.start <= range.start + 22 && t.end > range.start + 22
                                })
                                .context("Не найдена последняя позиция промпта")?;
                            let inspect = |run: &Run| {
                                let trace = run
                                    .prompt_layers
                                    .as_ref()
                                    .and_then(|frames| frames.get(position))
                                    .context("Нет активаций для примера")?;
                                model.lens(trace, &[])
                            };
                            let lens = [inspect(&a)?, inspect(&b)?];
                            Ok(Event::Example {
                                a: Box::new(a),
                                b: Box::new(b),
                                position,
                                lens,
                            })
                        }
                        Command::Replay { slot, run, adapter } => {
                            set_recorded_adapter(
                                model,
                                run.adapter_sha256.as_deref(),
                                adapter.as_deref(),
                            )?;
                            let repeated = model.replay(&run, &cancel, |text| {
                                notify(Event::Text(text.to_owned()))
                            })?;
                            let matches = run.first_difference(&repeated).is_none();
                            Ok(Event::Replayed {
                                slot,
                                run: Box::new(repeated),
                                matches,
                            })
                        }
                        Command::Run {
                            slot,
                            prompt,
                            settings,
                            breakpoints,
                        } => {
                            controller.begin(breakpoints);
                            let run = model.generate_controlled(
                                &prompt,
                                settings,
                                &cancel,
                                &controller,
                                &|p| notify(Event::Paused(p)),
                                |text| notify(Event::Text(text.to_owned())),
                            );
                            controller.finish();
                            let run = run?;
                            Ok(Event::Generated(slot, Box::new(run)))
                        }
                        Command::Lens {
                            a,
                            b,
                            candidates,
                            adapter_ids,
                            adapter,
                        } => {
                            let mut inspect = |t: Option<Trajectory>, digest: Option<&str>| {
                                t.map(|xs| {
                                    set_recorded_adapter(model, digest, adapter.as_deref())?;
                                    model.lens(&xs, &candidates)
                                })
                                .transpose()
                                .map(|v| v.unwrap_or_default())
                            };
                            Ok(Event::Lens(
                                inspect(a, adapter_ids[0].as_deref())?,
                                inspect(b, adapter_ids[1].as_deref())?,
                            ))
                        }
                        Command::Fit {
                            name,
                            layer,
                            plus,
                            minus,
                        } => {
                            model.fit_concept(&name, layer, &plus, &minus, &cancel)?;
                            Ok(Event::Concept(name, layer, false))
                        }
                        Command::Fix {
                            name,
                            prompt,
                            bad,
                            good,
                            layer,
                        } => {
                            model.quick_fix(&name, &prompt, &bad, &good, layer, &cancel)?;
                            Ok(Event::Concept(name, layer, true))
                        }
                        Command::Scan { text, layer } => {
                            Ok(Event::Scan(model.scan(&text, layer, &cancel)?))
                        }
                    }
                })();
                if let Some(model) = engine.as_mut() {
                    let _ = model.use_adapter(None);
                }
                notify(result.unwrap_or_else(|e| Event::Error(format!("{e:#}"))));
            }
        })
        .expect("Не удалось запустить вычислительный поток");
    send
}

fn set_recorded_adapter(
    model: &mut Engine,
    digest: Option<&str>,
    available: Option<&Adapter>,
) -> Result<()> {
    if let Some(digest) = digest {
        let adapter = available.context("В проекте отсутствует LoRA этого прогона")?;
        ensure!(
            training::fingerprint(adapter)? == digest,
            "В проекте загружена другая версия LoRA"
        );
        model.use_adapter(Some(adapter))
    } else {
        model.use_adapter(None)
    }
}
