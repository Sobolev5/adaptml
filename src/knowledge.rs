pub mod evaluation;
mod retrieval;

pub use retrieval::{Index, RetrievalConfig, Source};

use anyhow::{bail, ensure, Context, Result};
use lopdf::{content::Operation, Object, Stream};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const MAX_DOCUMENT: usize = 12 * 1024 * 1024;
pub const MAX_ORIGINALS: usize = 32 * 1024 * 1024;
pub const MAX_ROWS: usize = 512;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Page {
    pub number: u32,
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub name: String,
    pub sha256: String,
    pub pages: Vec<Page>,
    #[serde(skip)]
    pub original: Vec<u8>,
}

impl Document {
    pub fn from_path(path: &Path) -> Result<Self> {
        ensure!(
            path.metadata()?.len() <= MAX_DOCUMENT as u64,
            "Документ превышает 12 МБ"
        );
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .context("Нужно имя документа в UTF-8")?;
        Self::parse(name, &std::fs::read(path)?)
    }

    pub fn parse(name: &str, bytes: &[u8]) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_DOCUMENT,
            "Размер документа вне диапазона"
        );
        ensure!(
            name.len() <= 180 && !name.is_empty() && !name.contains(['\\', '/', ':']),
            "Непереносимое имя документа"
        );
        let ext = Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let pages = match ext.as_str() {
            "pdf" => {
                let mut pdf =
                    lopdf::Document::load_mem(bytes).context("Не удалось разобрать PDF")?;
                ensure!(!pdf.is_encrypted(), "PDF защищён паролем");
                let table = pdf.get_pages();
                ensure!(
                    !table.is_empty() && table.len() <= 250,
                    "Поддерживаются PDF от 1 до 250 страниц"
                );
                table
                    .into_iter()
                    .map(|(number, page_id)| {
                        separate_pdf_lines(&mut pdf, page_id)
                            .with_context(|| format!("Разметка строк страницы {number}"))?;
                        let text = pdf
                            .extract_text(&[number])
                            .with_context(|| format!("Извлечение страницы {number}"))?;
                        Ok(Page {
                            number,
                            text: normalize_pdf_wraps(&text),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            "txt" | "md" | "json" | "jsonl" | "csv" => vec![Page {
                number: 1,
                text: std::str::from_utf8(bytes)
                    .context("Сохраните текстовый файл в UTF-8")?
                    .trim_start_matches('\u{feff}')
                    .trim()
                    .to_owned(),
            }],
            _ => bail!("Поддерживаются PDF, TXT, Markdown, JSON, JSONL и CSV"),
        };
        ensure!(
            pages
                .iter()
                .any(|page| page.text.chars().any(char::is_alphanumeric)),
            "В документе нет извлекаемого текста. Для скана нужен OCR"
        );
        ensure!(
            pages.iter().map(|page| page.text.len()).sum::<usize>() <= 1_000_000,
            "Извлечённый текст превышает 1 МБ"
        );
        Ok(Self {
            name: name.to_owned(),
            sha256: digest(bytes),
            pages,
            original: bytes.to_vec(),
        })
    }
}

// Some PDF text streams put a discretionary line-wrap hyphen on its own line.
// Repair only that narrow pattern; inline hyphens, bullets and numbers survive.
fn normalize_pdf_wraps(text: &str) -> String {
    let text = text.replace('\u{00ad}', "");
    let lines: Vec<_> = text.lines().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim() == "-"
            && i + 1 < lines.len()
            && out
                .trim_end()
                .chars()
                .next_back()
                .is_some_and(char::is_lowercase)
            && lines[i + 1]
                .trim_start()
                .chars()
                .next()
                .is_some_and(char::is_lowercase)
        {
            out.truncate(out.trim_end().len());
            out.push_str(lines[i + 1].trim_start());
            out.push('\n');
            i += 2;
        } else {
            out.push_str(lines[i]);
            out.push('\n');
            i += 1;
        }
    }
    out.trim().to_owned()
}

fn separate_pdf_lines(pdf: &mut lopdf::Document, page: lopdf::ObjectId) -> Result<()> {
    let mut content = pdf.get_and_decode_page_content(page)?;
    let mut changed = false;
    for operation in &mut content.operations {
        if operation.operator == "T*" {
            // lopdf joins consecutive text draws inside a text block. Insert a
            // space at explicit PDF line breaks for the extraction copy.
            *operation = Operation::new("TJ", vec![Object::Array(Vec::new())]);
            changed = true;
        }
    }
    if changed {
        let contents = pdf.add_object(Stream::new(lopdf::Dictionary::new(), content.encode()?));
        pdf.get_object_mut(page)?
            .as_dict_mut()?
            .set("Contents", contents);
    }
    Ok(())
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub id: String,
    pub group: String,
    pub split: Split,
    pub question: String,
    pub answers: Vec<String>,
    #[serde(default)]
    pub page: Option<u32>,
    #[serde(default = "default_doc")]
    pub document: String,
}

fn default_doc() -> String {
    "Kolobok.pdf".into()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Dataset {
    pub rows: Vec<Row>,
}

impl Dataset {
    pub fn parse_jsonl(text: &str) -> Result<Self> {
        ensure!(text.len() <= 1_500_000, "Датасет превышает 1,5 МБ");
        let rows = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .enumerate()
            .map(|(i, line)| {
                serde_json::from_str(line).with_context(|| format!("JSONL, строка {}", i + 1))
            })
            .collect::<Result<_>>()?;
        let dataset = Self { rows };
        dataset.validate()?;
        Ok(dataset)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.rows.is_empty() && self.rows.len() <= MAX_ROWS,
            "Датасет должен содержать от 1 до {MAX_ROWS} записей"
        );
        let mut ids = BTreeSet::new();
        let mut groups = BTreeMap::new();
        let mut questions = BTreeMap::new();
        for row in &self.rows {
            ensure!(
                !row.id.trim().is_empty() && ids.insert(&row.id),
                "Повторяющийся или пустой ID: {}",
                row.id
            );
            ensure!(
                !row.group.trim().is_empty()
                    && !row.question.trim().is_empty()
                    && row.question.len() <= 1600,
                "Заполните группу и вопрос у {}",
                row.id
            );
            ensure!(
                row.answers.len() <= 20
                    && row
                        .answers
                        .iter()
                        .all(|a| !a.trim().is_empty() && a.len() <= 600),
                "Проверьте варианты ответа у {}",
                row.id
            );
            ensure!(
                row.page != Some(0) && (row.page.is_none() || !row.answers.is_empty()),
                "{}: у ссылки на источник должен быть ответ и номер страницы от 1",
                row.id
            );
            ensure!(
                groups
                    .insert(&row.group, row.split)
                    .is_none_or(|split| split == row.split),
                "Утечка данных: группа {} встречается в разных выборках",
                row.group
            );
            let terms = retrieval::words(&row.question);
            let clean = terms.join(" ");
            ensure!(
                questions.insert(clean, row.id.as_str()).is_none(),
                "Повтор вопроса у {}: {}",
                row.id,
                row.question
            );
        }
        let features: Vec<_> = self
            .rows
            .iter()
            .map(|r| {
                retrieval::words(&r.question)
                    .into_iter()
                    .collect::<BTreeSet<_>>()
            })
            .collect();
        for (i, left) in self.rows.iter().enumerate() {
            for j in i + 1..self.rows.len() {
                if left.split == self.rows[j].split {
                    continue;
                }
                let (a, b) = (&features[i], &features[j]);
                if a.len().min(b.len()) < 6 {
                    continue;
                }
                let overlap = a.intersection(b).count();
                ensure!(
                    100 * overlap < 92 * (a.len() + b.len() - overlap),
                    "Похожие вопросы в разных выборках: строка {} ({}): {:?}; строка {} ({}): {:?}",
                    i + 1,
                    left.id,
                    left.question,
                    j + 1,
                    self.rows[j].id,
                    self.rows[j].question
                );
            }
        }
        Ok(())
    }

    pub fn counts(&self) -> [usize; 3] {
        let mut out = [0; 3];
        for row in &self.rows {
            out[row.split as usize] += 1;
        }
        out
    }

    pub fn jsonl(&self) -> Result<String> {
        let lines = self
            .rows
            .iter()
            .map(serde_json::to_string)
            .collect::<serde_json::Result<Vec<_>>>()?;
        Ok(lines.join("\n") + "\n")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Knowledge {
    #[serde(default)]
    pub workflows: crate::adaptation::Suite,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_studio: Option<crate::tool_studio::Studio>,
    pub name: String,
    pub goal: String,
    pub model: Option<ModelIdentity>,
    pub documents: Vec<Document>,
    pub dataset: Option<Dataset>,
    pub retrieval: RetrievalConfig,
    pub report: Option<evaluation::Report>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home: Option<crate::home::State>,
    #[serde(skip)]
    pub home_assets: Option<crate::home::Assets>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub manual_demo: bool,
    #[serde(skip)]
    pub adapter: Option<crate::training::Adapter>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelIdentity {
    pub weights: String,
    pub tokenizer: String,
}

impl Default for Knowledge {
    fn default() -> Self {
        Self {
            workflows: crate::adaptation::Suite::default(),
            tool_studio: None,
            name: "Knowledge project".into(),
            goal: "Ответы по документам с указанием страницы".into(),
            model: None,
            documents: vec![],
            dataset: None,
            retrieval: RetrievalConfig::default(),
            report: None,
            home: None,
            home_assets: None,
            manual_demo: false,
            adapter: None,
        }
    }
}

impl Knowledge {
    pub fn smart_home() -> Self {
        Self {
            tool_studio: Some(crate::tool_studio::Studio::default()),
            name: "Smart home · Tool Studio".into(),
            goal: "Connect Python functions, inspect model-selected calls and test their behavior."
                .into(),
            home: Some(crate::home::State::default()),
            ..Default::default()
        }
    }

    pub fn vacuum_manual() -> Result<Self> {
        let mut project = Self {
            name: "Чат по инструкции пылесоса".into(),
            goal: "Обучите LoRA отвечать по инструкции. Вопрос, фрагмент PDF и номер источника можно проверить вместе с ответом.".into(),
            manual_demo: true,
            retrieval: RetrievalConfig { top_k: 1, sentence_lines: true, ..Default::default() },
            ..Default::default()
        };
        project.import(Document::parse(
            "AeroMini.pdf",
            include_bytes!("../assets/vacuum/AeroMini.pdf"),
        )?)?;
        let dataset = Dataset::parse_jsonl(include_str!("../assets/vacuum/qa.jsonl"))?;
        project.validate_references(&dataset)?;
        project.dataset = Some(dataset);
        Ok(project)
    }

    pub fn routing() -> Result<Self> {
        let project = Self {
            name: "Маршрутизация заявок".into(),
            goal: "Вернуть одну метку для англоязычной заявки: billing, access или hardware."
                .into(),
            dataset: Some(Dataset::parse_jsonl(include_str!(
                "../assets/routing.jsonl"
            ))?),
            ..Default::default()
        };
        project.validate()?;
        Ok(project)
    }

    pub fn kolobok() -> Result<Self> {
        let mut result=Self{name:"Колобок · Knowledge".into(),
            goal:"Отвечать по учебной адаптации, указывать источник и распознавать вопросы без ответа".into(),..Default::default()};
        result.import(Document::parse(
            "Kolobok.pdf",
            include_bytes!("../assets/kolobok/Kolobok.pdf"),
        )?)?;
        result.dataset = Some(Dataset::parse_jsonl(include_str!(
            "../assets/kolobok/qa.jsonl"
        ))?);
        result.validate()?;
        Ok(result)
    }

    pub fn import(&mut self, doc: Document) -> Result<()> {
        ensure!(
            self.documents.len() < 24,
            "В одном проекте не более 24 документов"
        );
        ensure!(
            self.documents
                .iter()
                .all(|d| d.sha256 != doc.sha256 && d.name != doc.name),
            "Документ уже добавлен или имя совпадает"
        );
        ensure!(
            self.documents
                .iter()
                .map(|d| d.original.len())
                .sum::<usize>()
                + doc.original.len()
                <= MAX_ORIGINALS,
            "Исходники проекта превышают 32 МБ"
        );
        self.documents.push(doc);
        self.report = None;
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        self.workflows.validate()?;
        if let Some(studio) = &self.tool_studio {
            studio.validate()?;
        }
        ensure!(
            !self.name.trim().is_empty() && self.name.len() <= 180 && self.goal.len() <= 1800,
            "Имя или цель превышают допустимый размер"
        );
        ensure!(self.documents.len() <= 24, "Слишком много документов");
        let mut names = BTreeSet::new();
        let mut digests = BTreeSet::new();
        let mut total = 0;
        for doc in &self.documents {
            ensure!(
                !doc.name.is_empty()
                    && doc.name.len() <= 180
                    && !doc.name.contains(['\\', '/', ':'])
                    && names.insert(&doc.name)
                    && digests.insert(&doc.sha256),
                "Некорректное имя или повтор документа"
            );
            ensure!(
                !doc.original.is_empty()
                    && doc.original.len() <= MAX_DOCUMENT
                    && digest(&doc.original) == doc.sha256,
                "Исходник {} не совпадает с SHA-256",
                doc.name
            );
            ensure!(
                !doc.pages.is_empty()
                    && doc.pages.len() <= 250
                    && doc
                        .pages
                        .iter()
                        .enumerate()
                        .all(|(i, p)| p.number == i as u32 + 1)
                    && doc.pages.iter().map(|p| p.text.len()).sum::<usize>() <= 1_000_000,
                "Некорректные страницы {}",
                doc.name
            );
            total += doc.original.len();
        }
        ensure!(total <= MAX_ORIGINALS, "Исходники проекта слишком велики");
        self.retrieval.validate()?;
        if let Some(dataset) = &self.dataset {
            dataset.validate()?;
        }
        if let Some(report) = &self.report {
            report.validate()?;
        }
        if let Some(adapter) = &self.adapter {
            adapter.validate()?;
        }
        Ok(())
    }

    pub fn validate_references(&self, dataset: &Dataset) -> Result<()> {
        for row in &dataset.rows {
            if let Some(page) = row.page {
                ensure!(
                    self.documents
                        .iter()
                        .find(|doc| doc.name == row.document)
                        .is_some_and(|doc| doc
                            .pages
                            .iter()
                            .any(|p| p.number == page && !p.text.is_empty())),
                    "У {} нет страницы {} в {}",
                    row.id,
                    page,
                    row.document
                );
            }
        }
        Ok(())
    }

    pub fn check_model(&self, engine: &crate::engine::Engine) -> Result<ModelIdentity> {
        let (weights, tokenizer) = engine.identity();
        let id = ModelIdentity { weights, tokenizer };
        ensure!(
            self.model.as_ref().is_none_or(|expected| expected == &id),
            "Откройте те же веса и токенизатор, с которыми сохранён проект"
        );
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pdf_wraps_preserve_numbers_and_real_hyphens() {
        assert_eq!(
            normalize_pdf_wraps("пыле \n-\nсос и устрой\u{00ad}ство"),
            "пылесос и устройство"
        );
        for text in [
            "700 мл\n-\n750 мл",
            "Список\n-\nОчистить фильтр",
            "контейнер-пылесборник",
            "220–240 В",
        ] {
            assert_eq!(normalize_pdf_wraps(text), text);
        }
    }
    #[test]
    fn real_pdf_has_page_provenance_and_independent_rows() -> Result<()> {
        let project = Knowledge::kolobok()?;
        assert_eq!(project.documents[0].pages.len(), 4);
        assert!(project.documents[0].pages[0].text.contains("положила его"));
        assert!(project.documents[0].pages[0]
            .text
            .contains("ударил в деревянный"));
        assert!(project.documents[0].pages[1].text.contains("семь ромашек"));
        project.validate_references(project.dataset.as_ref().unwrap())?;
        let seed = project.dataset.as_ref().unwrap().rows[0].clone();
        let mut crossed = seed.clone();
        crossed.id = "other".into();
        crossed.question = "Кто приготовил его для деда?".into();
        crossed.split = Split::Test;
        assert!(Dataset {
            rows: vec![seed, crossed]
        }
        .validate()
        .is_err());
        assert!(Document::parse("invalid.pdf", b"not a pdf").is_err());
        Ok(())
    }
}
