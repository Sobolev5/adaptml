use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
};

pub const SCRIPT: &str = include_str!("../tools/home_simulator.py");
pub const TOOLS_JSON: &str = r#"{
  "version": 1,
  "tools": [
    {"name":"door_open","arguments":{}},
    {"name":"door_close","arguments":{}},
    {"name":"light_set","arguments":{"room":["kitchen","hall"],"on":"boolean"}}
  ]
}"#;

#[derive(Clone, Debug)]
pub struct Assets {
    pub tools: Vec<u8>,
    pub script: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub door_open: bool,
    pub lights: Lights,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lights {
    pub kitchen: bool,
    pub hall: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            door_open: false,
            lights: Lights {
                kitchen: true,
                hall: false,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    name: String,
    args: Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Trace {
    pub call: Call,
    pub before: State,
    pub after: Option<State>,
}

pub fn preview(state: &State, text: &str) -> Result<Trace> {
    ensure!(
        !text.trim().is_empty() && text.len() <= 1000,
        "Введите одну короткую команду"
    );
    invoke(
        json!({"operation":"preview","state":state,"text":text}),
        state,
    )
}

pub fn execute(state: &State, call: &Call) -> Result<Trace> {
    let trace = invoke(
        json!({"operation":"execute","state":state,"call":call}),
        state,
    )?;
    ensure!(
        trace.after.is_some() && trace.call == *call,
        "Некорректный результат Python"
    );
    Ok(trace)
}

fn invoke(payload: Value, before: &State) -> Result<Trace> {
    #[derive(Deserialize)]
    struct Response {
        trace: Option<Trace>,
        error: Option<String>,
    }
    let bundled = std::env::current_exe()?
        .parent()
        .context("Application folder unavailable")?
        .join("runtime/Scripts/python.exe");
    let python = std::env::var_os("ADAPTML_PYTHON")
        .map(std::path::PathBuf::from)
        .unwrap_or(if bundled.is_file() {
            bundled
        } else {
            "python".into()
        });
    let mut command = Command::new(python);
    command
        .args(["-I", "-S", "-c", SCRIPT])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let mut child = command
        .spawn()
        .context("Для симулятора нужен Python 3 в PATH или в ADAPTML_PYTHON")?;
    let written = (|| {
        let mut input = child.stdin.take().context("Недоступен ввод Python")?;
        serde_json::to_writer(&mut input, &payload)?;
        input.write_all(b"\n")?;
        Ok::<_, anyhow::Error>(())
    })();
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "Сбой Python: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    written?;
    let response: Response =
        serde_json::from_slice(&output.stdout).context("Некорректный ответ Python")?;
    let trace = response.trace.with_context(|| {
        response
            .error
            .unwrap_or_else(|| "Нет результата Python".into())
    })?;
    ensure!(
        trace.before == *before,
        "Симулятор вернул другое начальное состояние"
    );
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The distributed example uses the user's local Python 3.
    #[test]
    #[ignore = "requires Python 3"]
    fn preview_then_execute_in_python() -> Result<()> {
        let before = State::default();
        for text in [
            "не открывай дверь",
            "выключи свет",
            "открой дверь и выключи свет",
        ] {
            assert!(preview(&before, text).is_err());
        }
        let pending = preview(&before, "Пожалуйста, открой дверь")?;
        assert!(pending.after.is_none());
        let opened = execute(&before, &pending.call)?.after.unwrap();
        assert!(opened.door_open);
        let off = preview(&opened, "выключи свет на кухне")?;
        let dark = execute(&opened, &off.call)?.after.unwrap();
        assert!(dark.door_open && !dark.lights.kitchen);
        assert_eq!(execute(&dark, &off.call)?.after.unwrap(), dark);
        Ok(())
    }
}
