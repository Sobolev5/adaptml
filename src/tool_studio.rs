use crate::{
    engine::{Engine, Settings},
    home,
    knowledge::{Dataset, Knowledge, Row, Split},
    training::{self, Adapter, TrainConfig},
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub enabled: bool,
    pub confirm: bool,
    pub source: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub text: String,
    pub expected: Value,
    pub split: String,
    #[serde(default = "simulation_environment")]
    pub environment: String,
}
fn simulation_environment() -> String {
    "simulation".into()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Studio {
    pub tools: Vec<Tool>,
    pub cases: Vec<Case>,
}
impl Default for Studio {
    fn default() -> Self {
        let door = json!({"type":"object","properties":{"door_id":{"type":"string","enum":["entrance"]}},"required":["door_id"],"additionalProperties":false});
        let room = json!({"type":"object","properties":{"room":{"type":"string","enum":["kitchen","hall"]}},"required":["room"],"additionalProperties":false});
        let light = json!({"type":"object","properties":{"room":{"type":"string","enum":["kitchen","hall"]},"on":{"type":"boolean"}},"required":["room","on"],"additionalProperties":false});
        let tools = [
            (
                "open_door",
                "Open the entrance door. Only on an explicit request to open.",
                door.clone(),
                true,
            ),
            ("close_door", "Close the entrance door.", door.clone(), true),
            (
                "get_door_state",
                "Read whether the entrance door is open.",
                door,
                false,
            ),
            (
                "set_light",
                "Switch a light on or off. Ask which room if omitted.",
                light,
                true,
            ),
            ("get_light_state", "Read a room's light state.", room, false),
        ]
        .into_iter()
        .map(|(name, description, parameters, confirm)| Tool {
            name: name.into(),
            description: description.into(),
            parameters,
            enabled: true,
            confirm,
            source: None,
        })
        .collect();
        let cases = [
            (
                "Открой входную дверь",
                json!({"name":"open_door","arguments":{"door_id":"entrance"}}),
            ),
            (
                "Входная дверь открыта?",
                json!({"name":"get_door_state","arguments":{"door_id":"entrance"}}),
            ),
            (
                "Выключи свет на кухне",
                json!({"name":"set_light","arguments":{"room":"kitchen","on":false}}),
            ),
            (
                "Включи свет в прихожей",
                json!({"name":"set_light","arguments":{"room":"hall","on":true}}),
            ),
            ("Выключи свет", json!({"reply":true})),
            ("Не открывай дверь", json!({"reply":true})),
        ]
        .into_iter()
        .map(|(text, expected)| Case {
            text: text.into(),
            expected,
            split: "test".into(),
            environment: "simulation".into(),
        })
        .collect();
        Self { tools, cases }
    }
}
impl Studio {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tools.len() <= 24 && self.cases.len() <= 100,
            "Limit: 24 tools and 100 examples"
        );
        let mut names = std::collections::BTreeSet::new();
        for t in &self.tools {
            ensure!(
                !t.name.is_empty()
                    && t.name.len() <= 80
                    && t.name
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'_')
                    && names.insert(&t.name),
                "Invalid or duplicate function name"
            );
            ensure!(
                !t.description.is_empty()
                    && t.description.len() <= 2000
                    && t.source.as_ref().is_none_or(|s| s.len() <= 131072),
                "Tool description or source too large"
            );
            ensure!(
                t.parameters["type"] == "object"
                    && t.parameters["properties"].is_object()
                    && t.parameters["additionalProperties"] == false,
                "Invalid argument schema"
            );
            for p in t.parameters["properties"].as_object().unwrap().values() {
                ensure!(
                    matches!(
                        p["type"].as_str(),
                        Some("string" | "boolean" | "integer" | "number")
                    ),
                    "Unsupported argument type"
                );
            }
        }
        let mut questions = std::collections::BTreeSet::new();
        for c in &self.cases {
            ensure!(
                !c.text.trim().is_empty()
                    && c.text.len() <= 1000
                    && matches!(c.split.as_str(), "train" | "test"),
                "Invalid test example"
            );
            ensure!(
                questions.insert(c.text.trim().to_lowercase()),
                "Duplicate example; keep train and test prompts separate"
            );
            ensure!(
                matches!(c.environment.as_str(), "simulation" | "connected"),
                "Unknown example environment"
            );
            if c.expected.get("reply").is_some() {
                ensure!(
                    (c.expected["reply"] == true
                        || c.expected["reply"]
                            .as_str()
                            .is_some_and(|s| !s.trim().is_empty()))
                        && c.expected.as_object().unwrap().len() == 1,
                    "Expected reply must be true or text"
                );
            } else {
                let t = self.validate_call(&c.expected, false)?;
                ensure!(
                    t.source.is_some() == (c.environment == "connected"),
                    "Example function belongs to a different environment"
                );
            }
        }
        Ok(())
    }
    pub fn validate_call(&self, call: &Value, enabled: bool) -> Result<&Tool> {
        let name = call["name"]
            .as_str()
            .context("Model response has no tool name")?;
        let t = self
            .tools
            .iter()
            .find(|t| t.name == name && (!enabled || t.enabled))
            .context("Tool is unknown or disabled")?;
        let args = call["arguments"]
            .as_object()
            .context("Arguments must be an object")?;
        let props = t.parameters["properties"]
            .as_object()
            .context("Missing schema")?;
        for r in t.parameters["required"].as_array().into_iter().flatten() {
            ensure!(
                args.contains_key(r.as_str().context("Invalid required argument")?),
                "Required argument missing"
            );
        }
        for (k, v) in args {
            let p = props.get(k).context("Unexpected argument")?;
            let ok = match p["type"].as_str() {
                Some("string") => v.is_string(),
                Some("boolean") => v.is_boolean(),
                Some("integer") => v.is_i64() || v.is_u64(),
                Some("number") => v.is_number(),
                _ => false,
            };
            ensure!(
                ok && p["enum"].as_array().is_none_or(|e| e.contains(v)),
                "Invalid value for {k}"
            );
        }
        ensure!(
            call.as_object().is_some_and(|o| o.len() == 2),
            "Unexpected fields in tool call"
        );
        Ok(t)
    }
    fn active(&self, environment: &str) -> Self {
        let mut result = self.clone();
        result
            .tools
            .retain(|t| t.enabled && (t.source.is_some() == (environment == "connected")));
        result
    }
}

pub fn python(payload: Value, cancel: &AtomicBool) -> Result<Value> {
    let exe = std::env::current_exe()?;
    let bundled = exe
        .parent()
        .context("No application folder")?
        .join("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_PYTHON")
        .map(std::path::PathBuf::from)
        .unwrap_or(if bundled.is_file() {
            bundled
        } else {
            "python".into()
        });
    let output = tempfile::NamedTempFile::new()?;
    let mut command = Command::new(python);
    command
        .args(["-I", "-u", "-c", include_str!("../tools/tool_executor.py")])
        .stdin(Stdio::piped())
        .stdout(output.reopen()?)
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let mut child = command.spawn().context("Python tool runner unavailable")?;
    let mut input = child.stdin.take().context("Missing stdin")?;
    serde_json::to_writer(&mut input, &payload)?;
    input.write_all(b"\n")?;
    drop(input);
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "Python tool process failed");
            break;
        }
        if cancel.load(Ordering::Relaxed) || start.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("Python execution stopped (cancelled or 20-second timeout). Connected effects may already have occurred; check the device before retrying.");
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    ensure!(
        output.as_file().metadata()?.len() <= 1048576,
        "Tool response too large"
    );
    let value: Value = serde_json::from_slice(&std::fs::read(output.path())?)?;
    if let Some(e) = value["error"].as_str() {
        anyhow::bail!("{e}");
    }
    Ok(value)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub text: String,
    pub environment: String,
    pub debug: bool,
    pub state: home::State,
    pub decision: Option<Value>,
    pub raw: String,
    pub result: Option<Value>,
    pub reply: Option<String>,
    pub phase: String,
    pub error: Option<String>,
    pub use_adapter: bool,
}
pub enum Task {
    Import(String),
    Run {
        studio: Studio,
        session: Session,
        adapter: Option<Box<Adapter>>,
    },
    Execute {
        studio: Studio,
        session: Session,
        adapter: Option<Box<Adapter>>,
    },
    Evaluate {
        studio: Studio,
        adapter: Option<Box<Adapter>>,
    },
    Train {
        studio: Studio,
        config: TrainConfig,
    },
}
pub enum Output {
    Imported(Vec<Tool>),
    Session(Session),
    Evaluation(Value),
    Trained(Box<Adapter>),
}

fn decision_prompt(studio: &Studio, text: &str) -> String {
    let tools = studio
        .tools
        .iter()
        .map(|t| {
            let args = t.parameters["properties"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, p)| {
                    let values = p.get("enum").map(|v| format!(" {v}")).unwrap_or_default();
                    let optional = if t.parameters["required"]
                        .as_array()
                        .is_some_and(|r| r.contains(&json!(name)))
                    {
                        ""
                    } else {
                        " optional"
                    };
                    format!(
                        "{name}:{}{values}{optional}",
                        p["type"].as_str().unwrap_or("unknown")
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "{}({args}): {}",
                t.name,
                t.description.chars().take(120).collect::<String>()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let names = studio
        .tools
        .iter()
        .map(|t| t.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    format!("Select ONE tool for the user. Output ONLY JSON: {{\"name\":\"tool name\",\"arguments\":{{}}}} with actual argument values. Allowed tool names: {names}. For a question use a read tool. If forbidden, no tool is needed, or a required detail is missing, output {{\"reply\":\"short answer or clarification\"}}. A reply is a sentence for the user, never a tool name. Never guess a room. on=true means switch ON; on=false means switch OFF. Tools:\n{tools}\nUser: {text}")
}
fn generate(engine: &mut Engine, prompt: &str, cancel: &AtomicBool) -> Result<String> {
    let run = engine.generate(
        prompt,
        Settings {
            max_tokens: 128,
            inspect_prompt: false,
            layer: 0,
            ..Default::default()
        },
        cancel,
        |_| {},
    )?;
    ensure!(!cancel.load(Ordering::Relaxed), "Model request cancelled");
    Ok(run.text)
}
pub fn parse_decision(raw: &str) -> Result<Value> {
    let s = raw.trim();
    let s = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```"))
        .unwrap_or(s)
        .trim();
    let s = s.strip_suffix("```").unwrap_or(s).trim();
    let s = s.strip_prefix("<tool_call>").unwrap_or(s).trim();
    let s = s.strip_suffix("</tool_call>").unwrap_or(s).trim();
    let value: Value = crate::strict_json::parse(s)
        .context("Model did not return valid tool JSON. Nothing was executed.")?;
    if let Some(reply) = value.get("reply") {
        ensure!(
            reply.as_str().is_some_and(|s| !s.trim().is_empty())
                && value.as_object().unwrap().len() == 1,
            "Invalid assistant reply"
        );
    }
    Ok(value)
}
fn execute(
    engine: &mut Engine,
    studio: &Studio,
    mut session: Session,
    cancel: &AtomicBool,
) -> Session {
    let attempt = (|| -> Result<()> {
        let call = session.decision.as_ref().context("No pending call")?;
        let active = studio.active(&session.environment);
        let tool = active.validate_call(call, true)?;
        let value = python(
            json!({"operation":"execute","tool":tool,"arguments":call["arguments"],"environment":session.environment,"state":session.state}),
            cancel,
        )?;
        session.state = serde_json::from_value(value["state"].clone())?;
        session.result = Some(value["result"].clone());
        session.phase = "completed".into();
        let prompt=format!("The Python function has finished successfully. Report its result as a completed fact, not an instruction. Answer briefly in the user's language. Do not repeat their command or invent another action.\nUser request: {}\nExecuted function: {}\nReturned result: {}\nCompletion report:",session.text,call,value["result"]);
        session.reply = Some(generate(engine, &prompt, cancel)?);
        Ok(())
    })();
    if let Err(e) = attempt {
        session.error = Some(format!("{e:#}"));
        session.phase = if session.result.is_some() {
            "completed_with_error"
        } else {
            "error"
        }
        .into();
    }
    session
}
pub fn perform(
    task: Task,
    engine: Option<&mut Engine>,
    cancel: &AtomicBool,
    progress: impl Fn(usize, usize),
) -> Result<Output> {
    if let Task::Import(source) = task {
        let v = python(json!({"operation":"inspect","source":source}), cancel)?;
        return Ok(Output::Imported(serde_json::from_value(
            v["tools"].clone(),
        )?));
    }
    let engine = engine.context("Load a native research model before using Tool Studio")?;
    match task {
        Task::Run {
            studio,
            mut session,
            adapter,
        } => {
            studio.validate()?;
            ensure!(
                matches!(session.environment.as_str(), "simulation" | "connected"),
                "Unknown environment"
            );
            ensure!(
                !session.text.trim().is_empty() && session.text.len() <= 1000,
                "Enter a request up to 1000 bytes"
            );
            let active = studio.active(&session.environment);
            ensure!(!active.tools.is_empty(),"No enabled tools in this environment. Enable imported functions for Connected mode.");
            engine.use_adapter(adapter.as_deref())?;
            session.raw = generate(engine, &decision_prompt(&active, &session.text), cancel)?;
            let result = (|| -> Result<bool> {
                let decision = parse_decision(&session.raw)?;
                session.decision = Some(decision.clone());
                if let Some(reply) = decision["reply"].as_str() {
                    session.reply = Some(reply.into());
                    session.phase = "answered".into();
                    return Ok(false);
                }
                let tool = active.validate_call(&decision, true)?;
                session.phase = "pending".into();
                Ok(!session.debug && !tool.confirm && session.environment == "simulation")
            })();
            match result {
                Ok(true) => session = execute(engine, &studio, session, cancel),
                Ok(false) => {}
                Err(e) => {
                    session.phase = "error".into();
                    session.error = Some(format!("{e:#}"));
                }
            }
            engine.use_adapter(None)?;
            Ok(Output::Session(session))
        }
        Task::Execute {
            studio,
            session,
            adapter,
        } => {
            ensure!(session.phase == "pending", "This call is not pending");
            engine.use_adapter(adapter.as_deref())?;
            let result = execute(engine, &studio, session, cancel);
            engine.use_adapter(None)?;
            Ok(Output::Session(result))
        }
        Task::Evaluate { studio, adapter } => {
            studio.validate()?;
            let cases: Vec<_> = studio.cases.iter().filter(|c| c.split == "test").collect();
            ensure!(!cases.is_empty(), "Add held-out test cases");
            let mut rows = Vec::new();
            for (i, c) in cases.iter().enumerate() {
                ensure!(!cancel.load(Ordering::Relaxed), "Evaluation cancelled");
                let mut row = json!({"text":c.text,"expected":c.expected});
                for (key, a) in [("base", None), ("adapter", adapter.as_deref())] {
                    if key == "adapter" && a.is_none() {
                        continue;
                    }
                    engine.use_adapter(a)?;
                    let active = studio.active(&c.environment);
                    let mut raw = String::new();
                    let decision = (|| -> Result<Value> {
                        raw = generate(engine, &decision_prompt(&active, &c.text), cancel)?;
                        let d = parse_decision(&raw)?;
                        if d.get("reply").is_none() {
                            active.validate_call(&d, true)?;
                        }
                        Ok(d)
                    })();
                    let value = match decision {
                        Ok(d) => {
                            let reply = c.expected.get("reply").is_some();
                            let tool_ok = if reply {
                                d.get("reply").is_some()
                            } else {
                                d["name"] == c.expected["name"]
                            };
                            let args_ok = if reply {
                                tool_ok
                            } else {
                                d["arguments"] == c.expected["arguments"]
                            };
                            let mut v = json!({"raw":raw,"decision":d,"tool_ok":tool_ok,"arguments_ok":args_ok,"pass":tool_ok&&args_ok,"execution":"not executed"});
                            if !reply
                                && active.tools.iter().any(|t| {
                                    t.name == d["name"].as_str().unwrap_or("") && t.source.is_none()
                                })
                            {
                                let actual = active.validate_call(&d, true)?;
                                let expected = studio.validate_call(&c.expected, false)?;
                                let run = |t: &Tool, args: &Value| {
                                    python(
                                        json!({"operation":"execute","environment":"simulation","state":home::State::default(),"tool":t,"arguments":args}),
                                        cancel,
                                    )
                                };
                                match (
                                    run(actual, &d["arguments"]),
                                    run(expected, &c.expected["arguments"]),
                                ) {
                                    (Ok(x), Ok(y)) => {
                                        let ok =
                                            x["state"] == y["state"] && x["result"] == y["result"];
                                        v["state_ok"] = json!(ok);
                                        v["pass"] = json!(tool_ok && args_ok && ok);
                                        v["execution"] = json!("simulation");
                                    }
                                    _ => {
                                        v["state_ok"] = json!(false);
                                        v["pass"] = json!(false);
                                        v["execution"] = json!("simulation failed");
                                    }
                                }
                            }
                            v
                        }
                        Err(e) => {
                            json!({"pass":false,"raw":raw,"error":format!("{e:#}"),"execution":"not executed"})
                        }
                    };
                    row[key] = value;
                }
                rows.push(row);
                progress(i + 1, cases.len());
            }
            engine.use_adapter(None)?;
            Ok(Output::Evaluation(
                json!({"rows":rows,"tests":cases.len(),"live_execution":false}),
            ))
        }
        Task::Train { studio, config } => {
            studio.validate()?;
            ensure!(
                studio.cases.iter().any(|c| c.split == "test"),
                "Keep separate test examples before training"
            );
            let mut project = Knowledge::default();
            let mut rows = Vec::new();
            for (i, c) in studio
                .cases
                .iter()
                .filter(|c| c.split == "train")
                .enumerate()
            {
                ensure!(
                    c.expected["reply"] != true,
                    "Training a reply requires its actual text"
                );
                let active = studio.active(&c.environment);
                rows.push(Row {
                    id: format!("tool-{i}"),
                    group: format!("tool-{i}"),
                    split: Split::Train,
                    question: decision_prompt(&active, &c.text),
                    answers: vec![c.expected.to_string()],
                    page: None,
                    document: "tools".into(),
                });
            }
            ensure!(
                rows.len() >= 2,
                "Add at least two reviewed training examples"
            );
            project.dataset = Some(Dataset { rows });
            let adapter = training::train(engine, &project, config, cancel, |_, done, total| {
                progress(done, total)
            })?;
            engine.use_adapter(None)?;
            Ok(Output::Trained(Box::new(adapter)))
        }
        Task::Import(_) => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unknown_disabled_wrong_type_and_extra_args() {
        let mut s = Studio::default();
        let call = json!({"name":"set_light","arguments":{"room":"kitchen","on":false}});
        assert!(s.validate_call(&call, true).is_ok());
        assert!(s
            .validate_call(
                &json!({"name":"set_light","arguments":{"room":"kitchen","on":"false"}}),
                true
            )
            .is_err());
        assert!(s
            .validate_call(
                &json!({"name":"open_door","arguments":{"door_id":"entrance","extra":1}}),
                true
            )
            .is_err());
        s.tools[3].enabled = false;
        assert!(s.validate_call(&call, true).is_err());
    }
    #[test]
    fn accepts_only_complete_structured_decisions() {
        assert!(parse_decision("I opened it").is_err());
        assert!(parse_decision("{\"reply\":\"Which room?\"}").is_ok());
        assert!(parse_decision("{\"reply\":\"ok\",\"name\":\"open_door\"}").is_err());
    }
    #[test]
    fn default_studio_valid_and_test_only() {
        let s = Studio::default();
        s.validate().unwrap();
        assert!(s.cases.iter().all(|c| c.split == "test"));
        assert!(s.active("connected").tools.is_empty());
    }
}
