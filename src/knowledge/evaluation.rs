use super::{retrieval::words, Index, Knowledge, ModelIdentity, Row, Source, Split};
use crate::engine::{Engine, Run, Settings};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

pub const METRIC_VERSION: &str = "adaptml-docqa-v2";
const GENERATION_LIMIT: usize = 128;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Base,
    Rag,
    Lora,
    Hybrid,
}

impl Mode {
    fn rag(self) -> bool {
        matches!(self, Self::Rag | Self::Hybrid)
    }
    pub fn adapted(self) -> bool {
        matches!(self, Self::Lora | Self::Hybrid)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Answer {
    pub text: String,
    pub model_prompt: String,
    pub sources: Vec<Source>,
    pub citations: Vec<usize>,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub question: String,
    pub expected: Vec<String>,
    pub expected_page: Option<u32>,
    pub answer: Answer,
    pub exact: bool,
    pub f1: f64,
    pub retrieval_hit: Option<bool>,
    pub citation_hits: usize,
    pub citation_total: usize,
    pub supported: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metrics {
    pub total: usize,
    pub answerable: usize,
    pub correct: usize,
    pub exact_match: f64,
    pub token_f1: f64,
    pub retrieval_recall: Option<f64>,
    pub citation_precision: Option<f64>,
    pub citation_recall: Option<f64>,
    pub supported_answer_rate: Option<f64>,
    pub unanswerable_accuracy: Option<f64>,
    pub mean_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evaluation {
    pub mode: Mode,
    pub metrics: Metrics,
    pub cases: Vec<Case>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub model: ModelIdentity,
    pub metric_version: String,
    pub split: Split,
    pub retrieval: super::RetrievalConfig,
    pub dataset_sha256: String,
    pub documents: Vec<String>,
    pub runtime: String,
    pub adapter_sha256: Option<String>,
    pub max_tokens: usize,
    pub completed: Vec<Evaluation>,
    pub advisor: Vec<String>,
}

impl Report {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.completed.len() <= 4
                && self.completed.iter().all(|e| e.cases.len() <= 64)
                && self.documents.len() <= 24,
            "Некорректный объём отчёта"
        );
        Ok(())
    }
}

pub struct Pair {
    pub question: String,
    pub baseline: Box<Run>,
    pub candidate: Box<Run>,
    pub baseline_answer: Answer,
    pub candidate_answer: Answer,
    pub baseline_mode: Mode,
    pub candidate_mode: Mode,
}

pub fn baseline_prompt(question: &str) -> String {
    let question = chat_text(question);
    format!("Ответь кратко по-русски на вопрос. Если не знаешь ответ, напиши «Нет данных».\nВопрос: {question}\nОтвет:")
}

pub fn base_prompt(project: &Knowledge, question: &str) -> String {
    if project.documents.is_empty() {
        chat_text(question)
    } else {
        baseline_prompt(question)
    }
}

fn chat_text(text: &str) -> String {
    text.replace("<|", "‹|")
}

fn contextual(project: &Knowledge, question: &str, sources: &[Source]) -> String {
    let mut prompt = String::from(if project.manual_demo {
        "Ответь по инструкции AeroMini. Начни с номера источника, например [1], затем дай короткий ответ. Если в источнике ответа нет, напиши «Нет данных».\n\n"
    } else {
        "Ответь кратко по справочным фрагментам. Если ответа в них нет, напиши «Нет данных». \
         После ответа укажи номер источника в квадратных скобках.\n\n"
    });
    for s in sources.iter().filter(|s| s.included) {
        prompt.push_str(&format!("[{}] {}\n", s.ordinal, chat_text(&s.text)));
    }
    let question = chat_text(question);
    prompt.push_str(&format!("\nВопрос: {question}\nОтвет:"));
    prompt
}

fn prepare(
    engine: &Engine,
    index: Option<&Index>,
    project: &Knowledge,
    question: &str,
    mode: Mode,
) -> Result<(String, Vec<Source>)> {
    ensure!(
        !question.trim().is_empty() && question.len() <= 1600,
        "Введите вопрос длиной до 1600 байт"
    );
    if !mode.rag() {
        return Ok((base_prompt(project, question), Vec::new()));
    }
    let index = index.context("В проекте нет источников для RAG")?;
    let mut sources = index.search(question, project.retrieval.top_k);
    for i in 0..sources.len() {
        sources[i].included = true;
        if engine.prompt_tokens(&contextual(project, question, &sources))?
            > project.retrieval.context_tokens
        {
            sources[i].included = false;
        }
    }
    Ok((contextual(project, question, &sources), sources))
}

fn answer(
    engine: &mut Engine,
    project: &Knowledge,
    index: Option<&Index>,
    question: &str,
    mode: Mode,
    capture: bool,
    cancel: &AtomicBool,
) -> Result<(Box<Run>, Answer)> {
    let prepared = prepare(engine, index, project, question, mode)?;
    generate_answer(engine, prepared, capture, cancel)
}

fn generate_answer(
    engine: &mut Engine,
    (prompt, sources): (String, Vec<Source>),
    capture: bool,
    cancel: &AtomicBool,
) -> Result<(Box<Run>, Answer)> {
    let layer = 14.min(engine.model.config.num_hidden_layers.saturating_sub(1));
    let run = engine.generate(
        &prompt,
        Settings {
            layer,
            max_tokens: GENERATION_LIMIT,
            inspect_prompt: capture,
            ..Default::default()
        },
        cancel,
        |_| {},
    )?;
    ensure!(!cancel.load(Ordering::Relaxed), "Проверка отменена");
    let (_, citations) = extract_citations(&run.text);
    let response = Answer {
        text: run.text.clone(),
        model_prompt: prompt,
        sources,
        citations,
        elapsed_ms: run.elapsed_ms,
    };
    Ok((Box::new(run), response))
}

pub fn ask(
    engine: &mut Engine,
    project: &Knowledge,
    question: &str,
    mode: Mode,
    cancel: &AtomicBool,
) -> Result<Answer> {
    project.check_model(engine)?;
    let index = mode
        .rag()
        .then(|| Index::build(&project.documents, &project.retrieval))
        .transpose()?;
    let result = (|| {
        install(engine, project, mode)?;
        answer(
            engine,
            project,
            index.as_ref(),
            question,
            mode,
            false,
            cancel,
        )
        .map(|(_, a)| a)
    })();
    engine.use_adapter(None)?;
    result
}

pub fn chat(
    engine: &mut Engine,
    project: &Knowledge,
    question: &str,
    adapted: bool,
    cancel: &AtomicBool,
) -> Result<(Box<Run>, Answer)> {
    project.check_model(engine)?;
    let index = Index::build(&project.documents, &project.retrieval)?;
    let mode = if adapted { Mode::Hybrid } else { Mode::Rag };
    let (mut prompt, sources) = prepare(engine, Some(&index), project, question, mode)?;
    let mut history = String::new();
    for turn in project.workflows.document_history.iter().rev().take(4) {
        let next = format!(
            "User: {}\nAssistant: {}\n{}",
            turn["question"].as_str().unwrap_or(""),
            turn["answer"]["text"].as_str().unwrap_or(""),
            history
        );
        if engine.prompt_tokens(&format!("Earlier conversation:\n{next}\n{prompt}"))? > 512 {
            break;
        }
        history = next;
    }
    if !history.is_empty() {
        prompt = format!("Earlier conversation:\n{history}\n{prompt}");
    }
    let result = (|| {
        install(engine, project, mode)?;
        generate_answer(engine, (prompt, sources), true, cancel)
    })();
    engine.use_adapter(None)?;
    result
}

pub fn compare(
    engine: &mut Engine,
    project: &Knowledge,
    question: &str,
    mode: Mode,
    cancel: &AtomicBool,
) -> Result<Pair> {
    project.check_model(engine)?;
    let index = mode
        .rag()
        .then(|| Index::build(&project.documents, &project.retrieval))
        .transpose()?;
    let baseline_mode = if mode == Mode::Hybrid {
        Mode::Rag
    } else {
        Mode::Base
    };
    let candidate_input = prepare(engine, index.as_ref(), project, question, mode)?;
    let baseline_input = if mode == Mode::Hybrid {
        candidate_input.clone()
    } else {
        prepare(engine, None, project, question, baseline_mode)?
    };
    let result = (|| {
        engine.use_adapter(None)?;
        let (baseline, baseline_answer) = generate_answer(engine, baseline_input, true, cancel)?;
        install(engine, project, mode)?;
        let (candidate, candidate_answer) = generate_answer(engine, candidate_input, true, cancel)?;
        Ok(Pair {
            question: question.into(),
            baseline,
            candidate,
            baseline_answer,
            candidate_answer,
            baseline_mode,
            candidate_mode: mode,
        })
    })();
    engine.use_adapter(None)?;
    result
}

pub(crate) fn training_pair(
    engine: &Engine,
    index: Option<&Index>,
    project: &Knowledge,
    row: &Row,
) -> Result<(String, String)> {
    let mode = if index.is_some() {
        Mode::Rag
    } else {
        Mode::Base
    };
    let (mut prompt, mut sources) = prepare(engine, index, project, &row.question, mode)?;
    let mut target = row
        .answers
        .first()
        .cloned()
        .unwrap_or_else(|| "Нет данных.".into());
    if let (Some(index), Some(page)) = (index, row.page) {
        if !sources
            .iter()
            .any(|s| s.included && s.page == page && s.document == row.document)
        {
            // Training labels are available here. Do not feed this supervised
            // source-selection path into baseline, validation metrics or test.
            let mut source = index
                .training_source(&row.question, &target, &row.document, page)
                .context("На размеченной странице не найден обучающий фрагмент")?;
            source.included = true;
            sources = vec![source];
            prompt = contextual(project, &row.question, &sources);
            ensure!(
                engine.prompt_tokens(&prompt)? <= project.retrieval.context_tokens,
                "Размеченный обучающий фрагмент превышает бюджет контекста"
            );
        }
        let source = sources
            .iter()
            .find(|source| {
                source.included && source.page == page && source.document == row.document
            })
            .with_context(|| {
                format!(
                    "Для {} страница-эталон не попала во вход. Проверьте поиск и бюджет контекста",
                    row.id
                )
            })?;
        target = format!("[{}] {target}", source.ordinal);
    }
    Ok((prompt, target))
}

fn install(engine: &mut Engine, project: &Knowledge, mode: Mode) -> Result<()> {
    let adapter = if mode.adapted() {
        Some(
            project
                .adapter
                .as_ref()
                .context("Сначала обучите или импортируйте LoRA")?,
        )
    } else {
        None
    };
    engine.use_adapter(adapter)
}

pub fn evaluate(
    engine: &mut Engine,
    project: &Knowledge,
    split: Split,
    cancel: &AtomicBool,
    progress: impl Fn(usize, usize),
) -> Result<Report> {
    let model = project.check_model(engine)?;
    let data = project
        .dataset
        .as_ref()
        .context("Добавьте датасет перед оценкой")?;
    data.validate()?;
    project.validate_references(data)?;
    let rows: Vec<_> = data.rows.iter().filter(|row| row.split == split).collect();
    ensure!(
        !rows.is_empty() && rows.len() <= 64,
        "Для одной оценки нужен набор от 1 до 64 вопросов"
    );
    let index = (!project.documents.is_empty())
        .then(|| Index::build(&project.documents, &project.retrieval))
        .transpose()?;
    let mut modes = vec![Mode::Base];
    if index.is_some() {
        modes.push(Mode::Rag);
    }
    if project.adapter.is_some() {
        modes.push(Mode::Lora);
        if index.is_some() {
            modes.push(Mode::Hybrid);
        }
    }
    let mut modes_report = Vec::new();
    let mut runtime = String::new();
    let result = (|| {
        let total = rows.len() * modes.len();
        let mut done = 0;
        for mode in modes {
            install(engine, project, mode)?;
            let mut cases = Vec::new();
            for row in &rows {
                ensure!(!cancel.load(Ordering::Relaxed), "Оценка отменена");
                let (run, a) = answer(
                    engine,
                    project,
                    index.as_ref(),
                    &row.question,
                    mode,
                    false,
                    cancel,
                )?;
                runtime = run.engine.clone();
                cases.push(score(row, a, mode));
                done += 1;
                progress(done, total);
            }
            modes_report.push(Evaluation {
                mode,
                metrics: aggregate(&cases, mode),
                cases,
            });
        }
        let advisor = advice(&modes_report);
        Ok(Report {
            model,
            metric_version: METRIC_VERSION.into(),
            split,
            retrieval: project.retrieval.clone(),
            dataset_sha256: super::digest(data.jsonl()?.as_bytes()),
            documents: project.documents.iter().map(|d| d.sha256.clone()).collect(),
            runtime,
            adapter_sha256: project
                .adapter
                .as_ref()
                .map(crate::training::fingerprint)
                .transpose()?,
            max_tokens: GENERATION_LIMIT,
            completed: modes_report,
            advisor,
        })
    })();
    engine.use_adapter(None)?;
    result
}

fn score(row: &Row, answer: Answer, mode: Mode) -> Case {
    let (text, _) = extract_citations(&answer.text);
    let clean = words(
        text.split_once(':')
            .filter(|(left, _)| left.trim().eq_ignore_ascii_case("ответ"))
            .map_or(&text, |(_, r)| r),
    );
    let normalized = clean.join(" ");
    let mut f1 = 0.0f64;
    let exact = if row.answers.is_empty() {
        [
            "нет данных",
            "не указано",
            "в тексте нет",
            "не известно",
            "не сказано",
            "нет информации",
            "в тексте не указано",
        ]
        .iter()
        .any(|refusal| normalized == *refusal)
    } else {
        let mut matched = false;
        for a in &row.answers {
            let target = words(a);
            matched |= target == clean;
            f1 = f1.max(token_f1(&target, &clean));
        }
        matched
    };
    let correct_source =
        |s: &Source| s.included && Some(s.page) == row.page && s.document == row.document;
    let retrieval_hit = if mode.rag() && row.page.is_some() {
        Some(answer.sources.iter().any(correct_source))
    } else {
        None
    };
    let citation_hits = answer
        .citations
        .iter()
        .filter(|&&id| {
            answer
                .sources
                .iter()
                .any(|s| s.ordinal == id && correct_source(s))
        })
        .count();
    let citation_total = answer.citations.len();
    let supported = exact && citation_hits > 0;
    Case {
        id: row.id.clone(),
        question: row.question.clone(),
        expected: row.answers.clone(),
        expected_page: row.page,
        answer,
        exact,
        f1,
        retrieval_hit,
        citation_hits,
        citation_total,
        supported,
    }
}

pub fn extract_citations(text: &str) -> (String, Vec<usize>) {
    let mut answer = String::new();
    let mut refs = BTreeSet::new();
    let mut rest = text;
    while let Some((head, tail)) = rest.split_once('[') {
        answer.push_str(head);
        if let Some((value, after)) = tail.split_once(']') {
            if let Ok(refer) = value.trim().parse::<usize>() {
                refs.insert(refer);
                answer.push(' ');
                rest = after;
                continue;
            }
        }
        answer.push('[');
        rest = tail;
    }
    answer.push_str(rest);
    (answer, refs.into_iter().collect())
}

fn token_f1(expected: &[String], actual: &[String]) -> f64 {
    if expected.is_empty() || actual.is_empty() {
        return 0.0;
    }
    let mut counts = BTreeMap::new();
    for token in expected {
        *counts.entry(token).or_insert(0usize) += 1;
    }
    let mut matches = 0;
    for token in actual {
        if let Some(left) = counts.get_mut(token).filter(|n| **n > 0) {
            *left -= 1;
            matches += 1;
        }
    }
    2.0 * matches as f64 / (expected.len() + actual.len()) as f64
}

fn fraction(num: usize, den: usize) -> Option<f64> {
    (den > 0).then(|| num as f64 / den as f64)
}

fn aggregate(cases: &[Case], mode: Mode) -> Metrics {
    let total = cases.len();
    let answerable = cases.iter().filter(|c| !c.expected.is_empty()).count();
    let correct = cases.iter().filter(|c| c.exact).count();
    let retrieval_hits = cases
        .iter()
        .filter(|c| c.retrieval_hit == Some(true))
        .count();
    let cited = cases.iter().filter(|c| c.citation_hits > 0).count();
    Metrics {
        total,
        answerable,
        correct,
        exact_match: fraction(correct, total).unwrap_or(0.0),
        token_f1: cases
            .iter()
            .filter(|c| !c.expected.is_empty())
            .map(|c| c.f1)
            .sum::<f64>()
            / answerable.max(1) as f64,
        retrieval_recall: mode
            .rag()
            .then(|| fraction(retrieval_hits, answerable))
            .flatten(),
        citation_precision: mode
            .rag()
            .then(|| {
                fraction(
                    cases.iter().map(|c| c.citation_hits).sum(),
                    cases.iter().map(|c| c.citation_total).sum(),
                )
            })
            .flatten(),
        citation_recall: mode.rag().then(|| fraction(cited, answerable)).flatten(),
        supported_answer_rate: mode
            .rag()
            .then(|| fraction(cases.iter().filter(|c| c.supported).count(), answerable))
            .flatten(),
        unanswerable_accuracy: fraction(
            cases
                .iter()
                .filter(|c| c.expected.is_empty() && c.exact)
                .count(),
            total - answerable,
        ),
        mean_ms: cases
            .iter()
            .map(|c| c.answer.elapsed_ms as f64)
            .sum::<f64>()
            / total.max(1) as f64,
    }
}

fn advice(modes: &[Evaluation]) -> Vec<String> {
    let Some(rag) = modes.iter().find(|e| e.mode == Mode::Rag) else {
        return match modes {
            [base, tuned] => vec![format!(
                "Точных ответов из {}: Base — {}, LoRA — {}.",
                base.metrics.total, base.metrics.correct, tuned.metrics.correct
            )],
            _ => vec!["Обучите LoRA и оцените ту же выборку, чтобы сравнить ответы.".into()],
        };
    };
    let missed = rag
        .cases
        .iter()
        .filter(|c| c.retrieval_hit == Some(false))
        .count();
    let incorrect = rag
        .cases
        .iter()
        .filter(|c| c.retrieval_hit == Some(true) && !c.exact)
        .count();
    let mut out = vec![];
    if missed > 0 {
        out.push(format!("В {missed} ответных вопросах нужной страницы не было во входе модели. На validation проверьте top-k и размер фрагментов."));
    }
    if incorrect > 0 {
        out.push(format!("В {incorrect} случаях страница попала во вход, а ответ не совпал с эталоном. Проверьте формулировку, формат ответа и ограничения модели."));
    }
    if rag.metrics.unanswerable_accuracy.is_some_and(|x| x < 0.8) {
        out.push("Точность отказа на вопросах без ответа ниже 80%. Разберите эти случаи отдельно от поиска.".into());
    }
    if rag.metrics.citation_precision.is_some_and(|x| x < 0.85) {
        out.push("Точность ссылок ниже 85%. Сопоставьте номера из ответа со страницами, которые попали во вход модели.".into());
    }
    if let Some(base) = modes.iter().find(|e| e.mode == Mode::Base) {
        if modes
            .iter()
            .any(|e| e.mode == Mode::Lora && e.metrics.exact_match <= base.metrics.exact_match)
        {
            out.push("LoRA не улучшила точность Base на этой выборке. Изучите ответы до выбора адаптера.".into());
        }
    }
    if out.is_empty() {
        out.push("В текущей выборке не выявлено явных провалов поиска или точного ответа. Проверьте новые документы.".into());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abstention_prefix_cannot_hide_a_fabricated_answer() {
        let row = Row {
            id: "missing".into(),
            group: "missing".into(),
            split: Split::Test,
            question: "Battery capacity?".into(),
            answers: vec![],
            page: None,
            document: "manual.pdf".into(),
        };
        let make = |text: &str| Answer {
            text: text.into(),
            model_prompt: String::new(),
            sources: vec![],
            citations: vec![],
            elapsed_ms: 0,
        };
        assert!(score(&row, make("Нет данных. [1]"), Mode::Rag).exact);
        assert!(!score(&row, make("Нет данных, но ёмкость 4000 мАч."), Mode::Rag).exact);
        assert!(!score(&row, make("Не указано. Наверное, 3000 мАч."), Mode::Rag).exact);
    }
    #[test]
    fn exact_match_does_not_treat_substring_as_fact() {
        let row = Row {
            id: "1".into(),
            group: "stone".into(),
            split: Split::Test,
            question: "Цвет?".into(),
            answers: vec!["синий".into()],
            page: Some(1),
            document: "test.pdf".into(),
        };
        let make = |text: &str| Answer {
            text: text.into(),
            model_prompt: "Цвет?".into(),
            sources: vec![],
            citations: extract_citations(text).1,
            elapsed_ms: 3,
        };
        assert!(score(&row, make("Синий [1]."), Mode::Rag).exact);
        assert!(!score(&row, make("Не синий [1]."), Mode::Rag).exact);
        assert_eq!(extract_citations("Нет данных [3] [3]").1, vec![3]);
    }
}
