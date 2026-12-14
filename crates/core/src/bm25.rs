use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::chunker::Chunk;
use crate::vector_store::{ChunkId, SearchHit};

const K1: f32 = 1.2;
const B: f32 = 0.75;

const WEIGHT_NAME: f32 = 4.0;
const WEIGHT_SIGNATURE: f32 = 2.0;
const WEIGHT_PARENT: f32 = 1.5;
const WEIGHT_DOC: f32 = 1.5;
const WEIGHT_BODY: f32 = 1.0;

#[derive(Debug, Error)]
pub enum Bm25Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Code-aware tokenizer:
/// - Splits on non-alphanumeric characters (preserving `_` initially to capture full identifiers)
/// - Emits the lowercased full identifier (e.g. `start_timer`, `getUserById`)
/// - Splits `snake_case` on `_` and `camelCase`/`PascalCase`/acronym boundaries, emitting each
///   lowercased part as well.
pub fn tokenize_code(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            emit_identifier_tokens(&current, &mut tokens);
            current.clear();
        }
    }
    if !current.is_empty() {
        emit_identifier_tokens(&current, &mut tokens);
    }

    tokens
}

fn emit_identifier_tokens(ident: &str, out: &mut Vec<String>) {
    let trimmed = ident.trim_matches('_');
    if trimmed.is_empty() {
        return;
    }

    let full_lower = trimmed.to_ascii_lowercase();
    out.push(full_lower.clone());

    let mut sub_parts = Vec::new();
    for snake_seg in trimmed.split('_') {
        if snake_seg.is_empty() {
            continue;
        }
        split_camel_case(snake_seg, &mut sub_parts);
    }

    // Only emit sub-parts if splitting actually produced multiple parts or a different token.
    if sub_parts.len() > 1 || (sub_parts.len() == 1 && sub_parts[0] != full_lower) {
        out.extend(sub_parts);
    }
}

fn split_camel_case(seg: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = seg.chars().collect();
    if chars.is_empty() {
        return;
    }

    let mut start = 0usize;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();

        let boundary = (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_alphabetic() && curr.is_ascii_digit())
            || (prev.is_ascii_digit() && curr.is_alphabetic())
            || (prev.is_uppercase()
                && curr.is_uppercase()
                && next.is_some_and(|n| n.is_lowercase()));

        if boundary {
            let part: String = chars[start..i].iter().collect();
            out.push(part.to_ascii_lowercase());
            start = i;
        }
    }

    let tail: String = chars[start..].iter().collect();
    if !tail.is_empty() {
        out.push(tail.to_ascii_lowercase());
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DocEntry {
    id: ChunkId,
    len: f32,
    terms: Vec<String>,
}

/// Inverted-index BM25 retriever with code-aware tokenization and field boosting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bm25Index {
    docs: Vec<Option<DocEntry>>,
    id_to_doc: HashMap<ChunkId, usize>,
    postings: HashMap<String, HashMap<usize, f32>>,
    active_docs: usize,
    total_doc_len: f64,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.active_docs
    }

    pub fn is_empty(&self) -> bool {
        self.active_docs == 0
    }

    /// Indexes (or replaces) a [`Chunk`] with field-boosted term frequencies.
    pub fn insert_chunk(&mut self, chunk: &Chunk) {
        if self.id_to_doc.contains_key(&chunk.id) {
            self.remove(&chunk.id);
        }

        let mut tf: HashMap<String, f32> = HashMap::new();
        accumulate_tokens(&chunk.name, WEIGHT_NAME, &mut tf);
        accumulate_tokens(&chunk.signature, WEIGHT_SIGNATURE, &mut tf);
        if let Some(parent) = &chunk.parent {
            accumulate_tokens(parent, WEIGHT_PARENT, &mut tf);
        }
        if let Some(doc) = &chunk.doc_comment {
            accumulate_tokens(doc, WEIGHT_DOC, &mut tf);
        }
        accumulate_tokens(&chunk.body_text, WEIGHT_BODY, &mut tf);

        let doc_len: f32 = tf.values().sum();
        let terms: Vec<String> = tf.keys().cloned().collect();

        let doc_idx = self.docs.len();
        self.docs.push(Some(DocEntry {
            id: chunk.id.clone(),
            len: doc_len,
            terms,
        }));
        self.id_to_doc.insert(chunk.id.clone(), doc_idx);
        self.active_docs += 1;
        self.total_doc_len += doc_len as f64;

        for (term, weight) in tf {
            self.postings.entry(term).or_default().insert(doc_idx, weight);
        }
    }

    /// Removes a chunk from the index by ID. Returns `true` if it was present.
    pub fn remove(&mut self, id: &str) -> bool {
        let Some(doc_idx) = self.id_to_doc.remove(id) else {
            return false;
        };
        let Some(entry) = self.docs[doc_idx].take() else {
            return false;
        };

        self.active_docs -= 1;
        self.total_doc_len -= entry.len as f64;

        for term in entry.terms {
            if let Some(map) = self.postings.get_mut(&term) {
                map.remove(&doc_idx);
                if map.is_empty() {
                    self.postings.remove(&term);
                }
            }
        }
        true
    }

    /// Searches the index using Okapi BM25 and returns the top `top_k` hits.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<SearchHit> {
        if top_k == 0 || self.active_docs == 0 {
            return Vec::new();
        }

        let query_tokens: HashSet<String> = tokenize_code(query).into_iter().collect();
        if query_tokens.is_empty() {
            return Vec::new();
        }

        let n = self.active_docs as f32;
        let avg_dl = (self.total_doc_len / self.active_docs as f64).max(1.0) as f32;

        let mut scores: HashMap<usize, f32> = HashMap::new();
        for term in &query_tokens {
            let Some(doc_map) = self.postings.get(term) else {
                continue;
            };
            let df = doc_map.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();

            for (&doc_idx, &tf) in doc_map {
                let Some(entry) = &self.docs[doc_idx] else {
                    continue;
                };
                let denom = tf + K1 * (1.0 - B + B * (entry.len / avg_dl));
                let term_score = idf * (tf * (K1 + 1.0)) / denom;
                *scores.entry(doc_idx).or_insert(0.0) += term_score;
            }
        }

        let mut hits: Vec<SearchHit> = scores
            .into_iter()
            .filter_map(|(doc_idx, score)| {
                self.docs[doc_idx].as_ref().map(|entry| SearchHit {
                    id: entry.id.clone(),
                    score,
                })
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        hits.truncate(top_k);
        hits
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Bm25Error> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, Bm25Error> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let index = serde_json::from_reader(reader)?;
        Ok(index)
    }
}

fn accumulate_tokens(text: &str, weight: f32, tf: &mut HashMap<String, f32>) {
    for token in tokenize_code(text) {
        *tf.entry(token).or_insert(0.0) += weight;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::{chunk_source, ChunkerConfig};
    use crate::walker::Language;
    use tempfile::TempDir;

    #[test]
    fn tokenizer_splits_snake_and_camel_and_keeps_full_ident() {
        assert_eq!(
            tokenize_code("start_timer"),
            vec!["start_timer", "start", "timer"]
        );
        assert_eq!(
            tokenize_code("getUserById"),
            vec!["getuserbyid", "get", "user", "by", "id"]
        );
        assert_eq!(
            tokenize_code("HTTPServer::new()"),
            vec!["httpserver", "http", "server", "new"]
        );
    }

    #[test]
    fn searching_start_timer_returns_defining_chunk_first() {
        let src = r#"
pub fn run_loop() {
    start_timer(10);
    start_timer(20);
    start_timer(30);
    println!("timer started");
}

/// Starts a named timer with the given duration in milliseconds.
pub fn start_timer(duration_ms: u64) {
    let _ = duration_ms;
}

pub fn stop_timer() {
    println!("stop");
}
"#;
        let chunks = chunk_source("src/timers.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        let mut idx = Bm25Index::new();
        for c in &chunks {
            idx.insert_chunk(c);
        }

        let hits = idx.search("start_timer", 3);
        assert!(!hits.is_empty());
        let top_chunk = chunks.iter().find(|c| c.id == hits[0].id).unwrap();
        assert_eq!(top_chunk.name, "start_timer");
    }

    #[test]
    fn remove_and_save_load_roundtrip() {
        let src = r#"
pub fn alpha() {}
pub fn beta() {}
"#;
        let chunks = chunk_source("src/lib.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        let mut idx = Bm25Index::new();
        for c in &chunks {
            idx.insert_chunk(c);
        }
        assert_eq!(idx.len(), 2);
        assert!(idx.remove(&chunks[0].id));
        assert_eq!(idx.len(), 1);
        assert!(idx.search("alpha", 5).is_empty());
        assert_eq!(idx.search("beta", 5).len(), 1);

        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("bm25.json");
        idx.save(&path).unwrap();
        let reloaded = Bm25Index::load(&path).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded.search("beta", 5), idx.search("beta", 5));
    }
}
