use super::Document;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RetrievalConfig {
    pub chunk_words: usize,
    pub overlap: usize,
    pub top_k: usize,
    pub context_tokens: usize,
    #[serde(default)]
    pub sentence_lines: bool,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            chunk_words: 58,
            overlap: 12,
            top_k: 4,
            context_tokens: 380,
            sentence_lines: false,
        }
    }
}
impl RetrievalConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (12..=160).contains(&self.chunk_words)
                && self.overlap < self.chunk_words
                && (1..=12).contains(&self.top_k)
                && (80..=440).contains(&self.context_tokens),
            "Проверьте размер фрагмента, перекрытие, top-k и бюджет контекста"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub ordinal: usize,
    pub document: String,
    pub document_sha256: String,
    pub page: u32,
    pub word_start: usize,
    pub text: String,
    pub score: f64,
    pub included: bool,
}

struct Chunk {
    source: Source,
    terms: BTreeMap<String, usize>,
    len: usize,
}

pub struct Index {
    chunks: Vec<Chunk>,
    frequencies: BTreeMap<String, usize>,
    average_len: f64,
}

pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn keys(text: &str) -> Vec<String> {
    const STOP: [&str; 25] = [
        "в", "на", "из", "и", "а", "к", "с", "у", "что", "где", "был", "была", "были", "быть",
        "ли", "по", "о", "как", "это", "во", "же", "вот", "при", "для", "он",
    ];
    words(text)
        .into_iter()
        .filter(|s| !STOP.contains(&s.as_str()))
        .map(|s| {
            // A short common prefix handles many inflected forms without discarding digits.
            if s.chars().any(|c| ('а'..='я').contains(&c)) && s.chars().count() >= 5 {
                s.chars().take(4).collect()
            } else {
                s
            }
        })
        .collect()
}

impl Index {
    pub fn build(documents: &[Document], config: &RetrievalConfig) -> Result<Self> {
        config.validate()?;
        ensure!(
            !documents.is_empty(),
            "Добавьте документ перед построением индекса"
        );
        let mut chunks = Vec::new();
        let mut frequencies = BTreeMap::new();
        for doc in documents {
            for page in &doc.pages {
                for (start, text) in page_chunks(&page.text, config) {
                    let tokens = keys(&text);
                    if !tokens.is_empty() {
                        let len = tokens.len();
                        let mut terms = BTreeMap::new();
                        for token in tokens {
                            *terms.entry(token).or_insert(0) += 1;
                        }
                        for key in terms.keys() {
                            *frequencies.entry(key.clone()).or_insert(0) += 1;
                        }
                        chunks.push(Chunk {
                            source: Source {
                                ordinal: 0,
                                document: doc.name.clone(),
                                document_sha256: doc.sha256.clone(),
                                page: page.number,
                                word_start: start,
                                text,
                                score: 0.0,
                                included: false,
                            },
                            terms,
                            len,
                        });
                        ensure!(chunks.len() <= 12_000, "Индекс превышает 12 000 фрагментов");
                    }
                }
            }
        }
        ensure!(
            !chunks.is_empty(),
            "Из документов не получено ни одного текстового фрагмента"
        );
        let average_len = chunks.iter().map(|c| c.len).sum::<usize>() as f64 / chunks.len() as f64;
        Ok(Self {
            chunks,
            frequencies,
            average_len,
        })
    }
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn search(&self, question: &str, top_k: usize) -> Vec<Source> {
        self.search_filtered(question, top_k, None)
    }

    /// Supervised training may use an explicitly annotated page. Evaluation never
    /// calls this path: its retrieval must remain independent of reference answers.
    pub fn training_source(
        &self,
        question: &str,
        answer: &str,
        document: &str,
        page: u32,
    ) -> Option<Source> {
        self.search_filtered(&format!("{question} {answer}"), 1, Some((document, page)))
            .into_iter()
            .next()
    }

    fn search_filtered(
        &self,
        question: &str,
        top_k: usize,
        page: Option<(&str, u32)>,
    ) -> Vec<Source> {
        let query: BTreeSet<_> = keys(question).into_iter().collect();
        let weighted: Vec<_> = query
            .iter()
            .filter_map(|term| {
                self.frequencies.get(term).map(|&df| {
                    (
                        term,
                        (1.0 + (self.chunks.len() as f64 - df as f64 + 0.5) / (df as f64 + 0.5))
                            .ln(),
                    )
                })
            })
            .collect();
        let mut scores: Vec<_> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, chunk)| {
                page.is_none_or(|(document, page)| {
                    chunk.source.document == document && chunk.source.page == page
                })
            })
            .map(|(i, chunk)| {
                let denominator = 1.2 * (0.25 + 0.75 * chunk.len as f64 / self.average_len);
                let score = weighted
                    .iter()
                    .filter_map(|(term, idf)| {
                        chunk.terms.get(*term).map(|count| {
                            let tf = *count as f64;
                            idf * tf * 2.2 / (tf + denominator)
                        })
                    })
                    .sum::<f64>();
                (i, score)
            })
            .filter(|&(_, score)| score > 0.0)
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scores
            .into_iter()
            .take(top_k)
            .enumerate()
            .map(|(ordinal, (i, score))| {
                let mut source = self.chunks[i].source.clone();
                source.ordinal = ordinal + 1;
                source.score = score;
                source
            })
            .collect()
    }
}

fn page_chunks(text: &str, config: &RetrievalConfig) -> Vec<(usize, String)> {
    if config.sentence_lines {
        let mut start = 0;
        let sentences: Vec<_> = text
            .lines()
            .filter_map(|line| {
                let offset = start;
                let count = line.split_whitespace().count();
                start += count;
                let trimmed = line.trim();
                (count >= 4 && count <= config.chunk_words && trimmed.ends_with(['.', '?', '!']))
                    .then(|| (offset, trimmed.to_owned()))
            })
            .collect();
        if sentences.len() >= 3 {
            return sentences;
        }
    }
    let words: Vec<_> = text.split_whitespace().collect();
    let step = config.chunk_words - config.overlap;
    let mut chunks = Vec::new();
    for start in (0..words.len()).step_by(step) {
        let end = (start + config.chunk_words).min(words.len());
        chunks.push((start, words[start..end].join(" ")));
        if end == words.len() {
            break;
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supervised_source_stays_on_annotated_document_and_page() {
        let doc = Document {
            name: "manual.pdf".into(),
            sha256: "a".repeat(64),
            original: vec![],
            pages: vec![
                super::super::Page {
                    number: 1,
                    text: "Модель PL-CW201".into(),
                },
                super::super::Page {
                    number: 2,
                    text: "Как называется модель пылесоса? Другой прибор.".into(),
                },
            ],
        };
        let index = Index::build(&[doc], &RetrievalConfig::default()).unwrap();
        let query = "Как называется модель пылесоса?";
        assert_eq!(index.search(query, 1)[0].page, 2);
        let source = index
            .training_source(query, "PL-CW201", "manual.pdf", 1)
            .unwrap();
        assert_eq!(source.page, 1);
        assert!(source.text.contains("PL-CW201"));
        assert!(index
            .training_source(query, "PL-CW201", "other.pdf", 1)
            .is_none());
        assert!(index
            .training_source(query, "PL-CW201", "manual.pdf", 3)
            .is_none());
        assert_eq!(
            index.search(query, 1)[0].page,
            2,
            "Training must not mutate inference retrieval"
        );
    }
}
