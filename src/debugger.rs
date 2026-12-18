use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Condvar, Mutex};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Input,
    InputNorm,
    AttentionWeights,
    Attention,
    Residual,
    PostNorm,
    Mlp,
    Output,
    Token,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Location {
    pub step: usize,
    pub token_position: usize,
    pub layer: usize,
    pub stage: Stage,
}

#[derive(Clone, Debug, Serialize)]
pub struct Paused {
    pub location: Location,
    pub values: Vec<f32>,
    pub emitted: Option<u32>,
    pub cause: &'static str,
}

#[derive(Clone, Copy)]
enum Field {
    Layer,
    Position,
    Step,
    Norm,
    Mean,
    IsNan,
    Coordinate(usize),
    Emitted,
}

impl Field {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name.trim() {
            "layer.index" => Self::Layer,
            "token.position" => Self::Position,
            "step.index" => Self::Step,
            "residual.norm" | "activation.norm" => Self::Norm,
            "activation.mean" => Self::Mean,
            "activation.has_nan" => Self::IsNan,
            "token.emitted" => Self::Emitted,
            other => {
                let i = other
                    .strip_prefix("residual[")
                    .and_then(|s| s.strip_suffix(']'))
                    .context("Неизвестное поле отладчика")?;
                let i = i
                    .split_once(',')
                    .filter(|(row, _)| row.trim() == "0")
                    .map_or(i, |(_, col)| col);
                Self::Coordinate(
                    i.trim()
                        .parse()
                        .context("Укажите числовую координату residual")?,
                )
            }
        })
    }

    fn value(self, at: Location, values: &[f32], emitted: Option<u32>) -> Option<f64> {
        let value = match self {
            Self::Layer => at.layer as f64,
            Self::Position => at.token_position as f64,
            Self::Step => at.step as f64,
            Self::Norm if !values.is_empty() => values
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt(),
            Self::Mean if !values.is_empty() => {
                values.iter().map(|&x| f64::from(x)).sum::<f64>() / values.len() as f64
            }
            Self::IsNan if !values.is_empty() => f64::from(values.iter().any(|v| v.is_nan())),
            Self::Coordinate(index) => f64::from(*values.get(index)?),
            Self::Emitted => f64::from(emitted?),
            _ => return None,
        };
        value.is_finite().then_some(value)
    }

    fn needs_tensor(self) -> bool {
        matches!(
            self,
            Self::Norm | Self::Mean | Self::IsNan | Self::Coordinate(_)
        )
    }
}

struct Condition {
    field: Field,
    operator: &'static str,
    threshold: f64,
}

impl Condition {
    fn parse(expression: &str) -> Result<Self> {
        for operator in ["<=", ">=", "==", "!=", "<", ">"] {
            if let Some((left, right)) = expression.split_once(operator) {
                let field = Field::parse(left)?;
                let threshold = match right.trim() {
                    "true" => 1.0,
                    "false" => 0.0,
                    value => value
                        .parse::<f64>()
                        .context("Порог должен быть числом или true/false")?,
                };
                ensure!(threshold.is_finite(), "Порог должен быть конечным");
                return Ok(Self {
                    field,
                    operator,
                    threshold,
                });
            }
        }
        bail!("Нужно условие с одним сравнением: например, activation.norm > 10");
    }

    fn matches(&self, at: Location, values: &[f32], emitted: Option<u32>) -> bool {
        self.field
            .value(at, values, emitted)
            .is_some_and(|x| match self.operator {
                "<=" => x <= self.threshold,
                ">=" => x >= self.threshold,
                "==" => x == self.threshold,
                "!=" => x != self.threshold,
                "<" => x < self.threshold,
                ">" => x > self.threshold,
                _ => unreachable!("parser restricts operators"),
            })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edit {
    pub location_step: usize,
    pub layer: usize,
    pub token_position: usize,
    pub coordinate: usize,
    pub value: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Go,
    Pause,
    Layer,
    Into,
    Out,
    Cursor(usize),
    Token,
    Stop,
}
struct State {
    active: bool,
    breakpoints: bool,
    mode: Mode,
    paused: Option<(Location, usize)>,
    pending: Vec<(usize, f32)>,
    points: BTreeMap<(usize, Stage), Option<Condition>>,
}

pub struct Controller {
    state: Mutex<State>,
    wake: Condvar,
}

impl Default for Controller {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                active: false,
                breakpoints: false,
                mode: Mode::Go,
                paused: None,
                pending: vec![],
                points: BTreeMap::new(),
            }),
            wake: Condvar::new(),
        }
    }
}

impl Controller {
    pub fn begin(&self, breakpoints: bool) {
        let mut state = self.state.lock().unwrap();
        state.active = true;
        state.breakpoints = breakpoints;
        state.mode = Mode::Go;
        state.paused = None;
        state.pending.clear();
    }
    pub fn finish(&self) {
        let mut state = self.state.lock().unwrap();
        state.active = false;
        state.mode = Mode::Go;
        state.paused = None;
        state.pending.clear();
    }
    pub fn active(&self) -> bool {
        self.state.lock().unwrap().active
    }
    pub fn command(&self, name: &str) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        ensure!(state.active, "Сейчас нет активного прогона");
        if name == "pause" {
            if state.paused.is_none() {
                state.mode = Mode::Pause;
            }
            return Ok(());
        }
        let mode = match name {
            "continue" => Mode::Go,
            "layer" => Mode::Layer,
            "into" => Mode::Into,
            "out" => {
                let (at, _) = state.paused.context("Сначала остановите вычисление")?;
                ensure!(
                    at.stage != Stage::Token,
                    "Шаг уже находится на границе токена"
                );
                if at.stage == Stage::Output {
                    Mode::Token
                } else {
                    Mode::Out
                }
            }
            "token" => Mode::Token,
            "stop" => Mode::Stop,
            _ => bail!("Неизвестная команда отладки"),
        };
        if !matches!(mode, Mode::Stop) {
            ensure!(state.paused.is_some(), "Сначала остановите вычисление");
        }
        state.mode = mode;
        state.paused = None;
        self.wake.notify_all();
        Ok(())
    }
    pub fn replace_breakpoints(&self, points: BTreeSet<(usize, Stage)>) {
        self.state.lock().unwrap().points = points.into_iter().map(|point| (point, None)).collect();
    }
    pub fn set_breakpoints(&self, points: &BTreeMap<(usize, Stage), String>) -> Result<()> {
        let compiled = points
            .iter()
            .map(|(&at, expression)| {
                let expr = if expression.trim().is_empty() {
                    None
                } else {
                    Some(Condition::parse(expression)?)
                };
                Ok((at, expr))
            })
            .collect::<Result<_>>()?;
        self.state.lock().unwrap().points = compiled;
        Ok(())
    }
    pub fn run_to_layer(&self, layer: usize) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        ensure!(state.paused.is_some(), "Сначала остановите вычисление");
        state.mode = Mode::Cursor(layer);
        state.paused = None;
        self.wake.notify_all();
        Ok(())
    }
    pub fn edit(&self, coordinate: usize, value: f32) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let (location, width) = state
            .paused
            .ok_or_else(|| anyhow::anyhow!("Модель должна быть на паузе"))?;
        ensure!(
            location.stage == Stage::Output,
            "Редактирование доступно на выходе слоя"
        );
        ensure!(
            coordinate < width && value.is_finite() && value.abs() <= 1.0e6,
            "Недопустимая координата или значение"
        );
        state.pending.push((coordinate, value));
        Ok(())
    }
    pub fn checkpoint(
        &self,
        at: Location,
        snapshot: impl FnOnce() -> Result<Vec<f32>>,
        emitted: Option<u32>,
        notify: &dyn Fn(Paused),
    ) -> Result<Vec<Edit>> {
        let mut state = self.state.lock().unwrap();
        if state.mode == Mode::Stop {
            bail!("Прогон остановлен");
        }
        let mut snapshot = Some(snapshot);
        let mut prefetched = None;
        let reason = match state.mode {
            Mode::Pause => Some("Пауза"),
            Mode::Into if at.stage != Stage::Token => Some("Следующая операция"),
            Mode::Layer if at.stage == Stage::Output => Some("Завершён слой"),
            Mode::Out if at.stage == Stage::Output => Some("Текущий слой завершён"),
            Mode::Cursor(layer) if at.layer == layer && at.stage == Stage::Output => {
                Some("Достигнут слой")
            }
            Mode::Token if at.stage == Stage::Token => Some("Выбран токен"),
            Mode::Go if state.breakpoints => match state.points.get(&(at.layer, at.stage)) {
                Some(None) => Some("Точка останова"),
                Some(Some(condition)) => {
                    if condition.field.needs_tensor() {
                        prefetched = Some(snapshot.take().expect("snapshot unused")()?);
                    }
                    condition
                        .matches(at, prefetched.as_deref().unwrap_or(&[]), emitted)
                        .then_some("Условная точка останова")
                }
                None => None,
            },
            _ => None,
        };
        let Some(cause) = reason else {
            return Ok(vec![]);
        };
        let values = match prefetched {
            Some(values) => values,
            None => snapshot.expect("snapshot unused")()?,
        };
        state.paused = Some((at, values.len()));
        notify(Paused {
            location: at,
            values,
            emitted,
            cause,
        });
        state = self.wake.wait_while(state, |s| s.paused.is_some()).unwrap();
        if state.mode == Mode::Stop {
            bail!("Прогон остановлен");
        }
        Ok(state
            .pending
            .drain(..)
            .map(|(coordinate, value)| Edit {
                location_step: at.step,
                layer: at.layer,
                token_position: at.token_position,
                coordinate,
                value,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn breakpoint_pauses_at_real_boundary_and_edit_is_delivered() -> Result<()> {
        let ctl = std::sync::Arc::new(Controller::default());
        ctl.replace_breakpoints(BTreeSet::from([(14, Stage::Output)]));
        ctl.begin(true);
        let another = ctl.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let run = std::thread::spawn(move || {
            another.checkpoint(
                Location {
                    step: 0,
                    token_position: 5,
                    layer: 14,
                    stage: Stage::Output,
                },
                || Ok(vec![1.0, 2.0]),
                None,
                &|frame| tx.send(frame).unwrap(),
            )
        });
        let frame = rx.recv_timeout(std::time::Duration::from_secs(2))?;
        assert_eq!(frame.values, [1., 2.]);
        assert!(ctl.edit(2, 1.0).is_err());
        ctl.edit(1, 8.0)?;
        ctl.command("continue")?;
        assert_eq!(run.join().unwrap()?[0].value, 8.0);
        Ok(())
    }
}
