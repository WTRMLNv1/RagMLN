use std::cmp::Ordering;
use std::collections::HashMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::bm25::Bm25Index;
use crate::embedder::{EmbedError, Embedder};
use crate::vector_store::{SearchHit, VectorStore, VectorStoreError};

/// Retrieval mode selectable at search or eval time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Vector,
    Bm25,
    Hybrid,
}

impl FromStr for SearchMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "vector" => Ok(Self::Vector),
            "bm25" => Ok(Self::Bm25),
            "hybrid" => Ok(Self::Hybrid),
            other => Err(format!(
                "invalid search mode '{other}' (expected: vector, bm25, hybrid)"
            )),
        }
    }
}

/// Configuration for [`hybrid_search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchConfig {
    pub mode: SearchMode,
    pub top_k: usize,
    /// Number of candidates fetched from each retriever before RRF fusion.
    pub candidate_k: usize,
    /// RRF smoothing constant `k` (`score = sum(1 / (rrf_k + rank))`, 1-indexed rank).
    pub rrf_k: f32,
    /// Optional prefix prepended to queries before embedding (e.g. for BGE models).
    pub query_prefix: Option<String>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            mode: SearchMode::Hybrid,
            top_k: 10,
            candidate_k: 50,
            rrf_k: 60.0,
            query_prefix: None,
        }
    }
}

#[derive(Debug, Error)]
pub enum SearchError {
    #[error("embedder is required for {0:?} search mode")]
    MissingEmbedder(SearchMode),

    #[error("embedding failed: {0}")]
    Embed(#[from] EmbedError),

    #[error("vector store search failed: {0}")]
    VectorStore(#[from] VectorStoreError),
}

/// Merges multiple ranked hit lists using Reciprocal Rank Fusion (`score = sum(1 / (k + rank))`).
pub fn reciprocal_rank_fusion(lists: &[&[SearchHit]], rrf_k: f32, top_k: usize) -> Vec<SearchHit> {
    if top_k == 0 {
        return Vec::new();
    }

    let mut fused: HashMap<String, f32> = HashMap::new();
    for list in lists {
        for (idx, hit) in list.iter().enumerate() {
            let rank = (idx + 1) as f32;
            let contrib = 1.0 / (rrf_k + rank);
            *fused.entry(hit.id.clone()).or_insert(0.0) += contrib;
        }
    }

    let mut results: Vec<SearchHit> = fused
        .into_iter()
        .map(|(id, score)| SearchHit { id, score })
        .collect();

    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    results.truncate(top_k);
    results
}

/// Unified search entry point supporting `Vector`, `Bm25`, and `Hybrid` (RRF) modes.
pub fn hybrid_search(
    query: &str,
    embedder: Option<&dyn Embedder>,
    vector_store: &dyn VectorStore,
    bm25: &Bm25Index,
    config: &SearchConfig,
) -> Result<Vec<SearchHit>, SearchError> {
    if config.top_k == 0 {
        return Ok(Vec::new());
    }

    match config.mode {
        SearchMode::Bm25 => Ok(bm25.search(query, config.top_k)),
        SearchMode::Vector => {
            let embedder = embedder.ok_or(SearchError::MissingEmbedder(SearchMode::Vector))?;
            let q_vec = embed_query(query, embedder, config.query_prefix.as_deref())?;
            Ok(vector_store.search(&q_vec, config.top_k)?)
        }
        SearchMode::Hybrid => {
            let embedder = embedder.ok_or(SearchError::MissingEmbedder(SearchMode::Hybrid))?;
            let q_vec = embed_query(query, embedder, config.query_prefix.as_deref())?;
            let fetch_k = config.candidate_k.max(config.top_k);
            let vec_hits = vector_store.search(&q_vec, fetch_k)?;
            let bm25_hits = bm25.search(query, fetch_k);
            Ok(reciprocal_rank_fusion(
                &[&vec_hits, &bm25_hits],
                config.rrf_k,
                config.top_k,
            ))
        }
    }
}

fn embed_query(
    query: &str,
    embedder: &dyn Embedder,
    prefix: Option<&str>,
) -> Result<Vec<f32>, EmbedError> {
    let text = match prefix {
        Some(p) if !p.is_empty() => format!("{p}{query}"),
        _ => query.to_string(),
    };
    let mut vecs = embedder.embed(&[text])?;
    Ok(vecs.pop().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::{chunk_source, ChunkerConfig};
    use crate::vector_store::FlatVectorStore;
    use crate::walker::Language;

    struct MockEmbedder;

    impl Embedder for MockEmbedder {
        fn model_name(&self) -> &str {
            "mock"
        }
        fn dim(&self) -> usize {
            2
        }
        fn max_tokens(&self) -> usize {
            128
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError> {
            Ok(texts
                .iter()
                .map(|t| {
                    if t.contains("alpha") {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    }
                })
                .collect())
        }
    }

    #[test]
    fn rrf_merges_and_boosts_items_in_both_lists() {
        let list_a = vec![
            SearchHit { id: "a".into(), score: 0.9 },
            SearchHit { id: "shared".into(), score: 0.8 },
        ];
        let list_b = vec![
            SearchHit { id: "b".into(), score: 12.0 },
            SearchHit { id: "shared".into(), score: 10.0 },
        ];

        // "shared" is rank 2 in both => 2 / (60 + 2) > 1 / (60 + 1)
        let fused = reciprocal_rank_fusion(&[&list_a, &list_b], 60.0, 3);
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].id, "shared");
        assert!((fused[0].score - 2.0 / 62.0).abs() < 1e-6);
    }

    #[test]
    fn hybrid_search_switches_modes_cleanly() {
        let src = r#"
pub fn alpha_fn() {
    println!("first");
}

pub fn beta_fn() {
    println!("second");
}
"#;
        let chunks = chunk_source("src/lib.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        let mut bm25 = Bm25Index::new();
        let mut vs = FlatVectorStore::new(2).unwrap();
        let embedder = MockEmbedder;

        for c in &chunks {
            bm25.insert_chunk(c);
            let vec = embedder.embed(std::slice::from_ref(&c.embed_text)).unwrap();
            vs.insert(c.id.clone(), &vec[0]).unwrap();
        }

        // Vector-only mode
        let vec_cfg = SearchConfig {
            mode: SearchMode::Vector,
            top_k: 1,
            ..Default::default()
        };
        let v_hits = hybrid_search("alpha", Some(&embedder), &vs, &bm25, &vec_cfg).unwrap();
        assert_eq!(v_hits[0].id, chunks[0].id);

        // BM25-only mode (doesn't even need an embedder)
        let bm25_cfg = SearchConfig {
            mode: SearchMode::Bm25,
            top_k: 1,
            ..Default::default()
        };
        let b_hits = hybrid_search("beta_fn", None, &vs, &bm25, &bm25_cfg).unwrap();
        assert_eq!(b_hits[0].id, chunks[1].id);

        // Hybrid mode
        let hyb_cfg = SearchConfig {
            mode: SearchMode::Hybrid,
            top_k: 2,
            ..Default::default()
        };
        let h_hits = hybrid_search("alpha", Some(&embedder), &vs, &bm25, &hyb_cfg).unwrap();
        assert_eq!(h_hits.len(), 2);
        assert_eq!(h_hits[0].id, chunks[0].id);
    }
}