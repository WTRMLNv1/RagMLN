use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use thiserror::Error;

/// Identifier of an indexed code chunk.
pub type ChunkId = String;

const MAGIC: &[u8; 4] = b"CSVS";
const FORMAT_VERSION: u32 = 1;

/// A single vector search result.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub id: ChunkId,
    pub score: f32,
}

/// Errors produced by [`VectorStore`] operations and persistence.
#[derive(Debug, Error)]
pub enum VectorStoreError {
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("vector store must have non-zero dimension")]
    ZeroDimension,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid vector store file format: {0}")]
    InvalidFileFormat(String),
}

/// Storage and similarity search abstraction so flat and HNSW backends are interchangeable.
pub trait VectorStore: Send + Sync {
    fn dim(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn insert(&mut self, id: ChunkId, vector: &[f32]) -> Result<(), VectorStoreError>;
    fn remove(&mut self, id: &str) -> bool;
    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, VectorStoreError>;
}

/// Contiguous flat vector index (`Vec<f32>` of `n * dim`) with brute-force dot-product search
/// and a bounded top-k min-heap.
#[derive(Debug, Clone)]
pub struct FlatVectorStore {
    dim: usize,
    vectors: Vec<f32>,
    ids: Vec<ChunkId>,
    id_to_index: HashMap<ChunkId, usize>,
}

impl FlatVectorStore {
    /// Creates an empty flat vector store with the given embedding dimension.
    pub fn new(dim: usize) -> Result<Self, VectorStoreError> {
        if dim == 0 {
            return Err(VectorStoreError::ZeroDimension);
        }
        Ok(Self {
            dim,
            vectors: Vec::new(),
            ids: Vec::new(),
            id_to_index: HashMap::new(),
        })
    }

    /// Saves the vector store to a single binary file with a header.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), VectorStoreError> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);

        w.write_all(MAGIC)?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())?;
        w.write_all(&(self.dim as u64).to_le_bytes())?;
        w.write_all(&(self.ids.len() as u64).to_le_bytes())?;

        for id in &self.ids {
            let bytes = id.as_bytes();
            w.write_all(&(bytes.len() as u32).to_le_bytes())?;
            w.write_all(bytes)?;
        }

        for &val in &self.vectors {
            w.write_all(&val.to_le_bytes())?;
        }

        w.flush()?;
        Ok(())
    }

    /// Loads a flat vector store from a binary file written by [`FlatVectorStore::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, VectorStoreError> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(VectorStoreError::InvalidFileFormat(
                "bad magic bytes".to_string(),
            ));
        }

        let version = read_u32(&mut r)?;
        if version != FORMAT_VERSION {
            return Err(VectorStoreError::InvalidFileFormat(format!(
                "unsupported format version {version}"
            )));
        }

        let dim = read_u64(&mut r)? as usize;
        if dim == 0 {
            return Err(VectorStoreError::ZeroDimension);
        }
        let count = read_u64(&mut r)? as usize;

        let mut ids = Vec::with_capacity(count);
        let mut id_to_index = HashMap::with_capacity(count);
        for idx in 0..count {
            let len = read_u32(&mut r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)?;
            let id = String::from_utf8(buf).map_err(|e| {
                VectorStoreError::InvalidFileFormat(format!("invalid UTF-8 chunk id: {e}"))
            })?;
            id_to_index.insert(id.clone(), idx);
            ids.push(id);
        }

        let total_floats = count.checked_mul(dim).ok_or_else(|| {
            VectorStoreError::InvalidFileFormat("vector count * dim overflow".to_string())
        })?;
        let mut vectors = Vec::with_capacity(total_floats);
        let mut f_buf = [0u8; 4];
        for _ in 0..total_floats {
            r.read_exact(&mut f_buf)?;
            vectors.push(f32::from_le_bytes(f_buf));
        }

        Ok(Self {
            dim,
            vectors,
            ids,
            id_to_index,
        })
    }
}

impl VectorStore for FlatVectorStore {
    fn dim(&self) -> usize {
        self.dim
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn insert(&mut self, id: ChunkId, vector: &[f32]) -> Result<(), VectorStoreError> {
        if vector.len() != self.dim {
            return Err(VectorStoreError::DimensionMismatch {
                expected: self.dim,
                actual: vector.len(),
            });
        }

        if let Some(&idx) = self.id_to_index.get(&id) {
            let start = idx * self.dim;
            self.vectors[start..start + self.dim].copy_from_slice(vector);
            return Ok(());
        }

        let idx = self.ids.len();
        self.ids.push(id.clone());
        self.id_to_index.insert(id, idx);
        self.vectors.extend_from_slice(vector);
        Ok(())
    }

    fn remove(&mut self, id: &str) -> bool {
        let Some(idx) = self.id_to_index.remove(id) else {
            return false;
        };

        let last_idx = self.ids.len() - 1;
        self.ids.swap_remove(idx);

        if idx != last_idx {
            let moved_id = self.ids[idx].clone();
            self.id_to_index.insert(moved_id, idx);

            let dst_start = idx * self.dim;
            let src_start = last_idx * self.dim;
            for d in 0..self.dim {
                self.vectors[dst_start + d] = self.vectors[src_start + d];
            }
        }
        self.vectors.truncate(last_idx * self.dim);
        true
    }

    fn search(&self, query: &[f32], top_k: usize) -> Result<Vec<SearchHit>, VectorStoreError> {
        if query.len() != self.dim {
            return Err(VectorStoreError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        if top_k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut heap: BinaryHeap<Reverse<ScoredIndex>> = BinaryHeap::with_capacity(top_k + 1);

        for (idx, vec_slice) in self.vectors.chunks_exact(self.dim).enumerate() {
            let score = dot_product(query, vec_slice);
            let item = Reverse(ScoredIndex { score, idx });
            if heap.len() < top_k {
                heap.push(item);
            } else if let Some(min_top) = heap.peek() {
                if item.0 > min_top.0 {
                    heap.pop();
                    heap.push(item);
                }
            }
        }

        let mut results: Vec<SearchHit> = heap
            .into_iter()
            .map(|Reverse(s)| SearchHit {
                id: self.ids[s.idx].clone(),
                score: s.score,
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });

        Ok(results)
    }
}

#[derive(Debug, Clone, Copy)]
struct ScoredIndex {
    score: f32,
    idx: usize,
}

impl PartialEq for ScoredIndex {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.idx == other.idx
    }
}

impl Eq for ScoredIndex {}

impl PartialOrd for ScoredIndex {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredIndex {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn read_u32(r: &mut impl Read) -> Result<u32, VectorStoreError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64, VectorStoreError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::TempDir;

    #[test]
    fn insert_update_remove_and_search_top_k() {
        let mut store = FlatVectorStore::new(3).unwrap();
        store.insert("a".into(), &[1.0, 0.0, 0.0]).unwrap();
        store.insert("b".into(), &[0.0, 1.0, 0.0]).unwrap();
        store.insert("c".into(), &[0.7, 0.7, 0.0]).unwrap();

        let hits = store.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "a");
        assert!((hits[0].score - 1.0).abs() < 1e-6);
        assert_eq!(hits[1].id, "c");

        // Update existing ID in place.
        store.insert("b".into(), &[0.9, 0.1, 0.0]).unwrap();
        assert_eq!(store.len(), 3);
        let hits = store.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(hits[1].id, "b");

        // Remove first element (triggers swap_remove) and verify remaining IDs stay aligned.
        assert!(store.remove("a"));
        assert!(!store.remove("a"));
        assert_eq!(store.len(), 2);

        let hits = store.search(&[1.0, 0.0, 0.0], 5).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "b");
        assert_eq!(hits[1].id, "c");
    }

    #[test]
    fn dimension_mismatch_returns_error() {
        let mut store = FlatVectorStore::new(4).unwrap();
        let err = store.insert("x".into(), &[1.0, 2.0]).unwrap_err();
        assert!(matches!(
            err,
            VectorStoreError::DimensionMismatch {
                expected: 4,
                actual: 2
            }
        ));

        let err = store.search(&[1.0], 1).unwrap_err();
        assert!(matches!(
            err,
            VectorStoreError::DimensionMismatch {
                expected: 4,
                actual: 1
            }
        ));
    }

    #[test]
    fn save_and_load_roundtrip() {
        let tmp = TempDir::new().unwrap();
        let file_path = tmp.path().join("vectors.bin");

        let mut store = FlatVectorStore::new(4).unwrap();
        store.insert("chunk_1".into(), &[1.0, 0.0, 0.0, 0.0]).unwrap();
        store.insert("chunk_2".into(), &[0.0, 1.0, 0.0, 0.0]).unwrap();
        store.insert("chunk_3".into(), &[0.5, 0.5, 0.0, 0.0]).unwrap();
        store.save(&file_path).unwrap();

        let reloaded = FlatVectorStore::load(&file_path).unwrap();
        assert_eq!(reloaded.dim(), 4);
        assert_eq!(reloaded.len(), 3);

        let orig_hits = store.search(&[0.8, 0.2, 0.0, 0.0], 3).unwrap();
        let load_hits = reloaded.search(&[0.8, 0.2, 0.0, 0.0], 3).unwrap();
        assert_eq!(orig_hits, load_hits);

        // Corrupt magic bytes -> InvalidFileFormat
        std::fs::write(&file_path, b"BAD!").unwrap();
        let err = FlatVectorStore::load(&file_path).unwrap_err();
        assert!(matches!(err, VectorStoreError::InvalidFileFormat(_)));
    }

    #[test]
    fn search_5000_vectors_is_millisecond_fast() {
        let dim = 384;
        let n = 5_000;
        let mut store = FlatVectorStore::new(dim).unwrap();
        for i in 0..n {
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            v[(i * 7) % dim] += 0.5;
            store.insert(format!("chunk_{i}"), &v).unwrap();
        }

        let mut query = vec![0.0f32; dim];
        query[42] = 1.0;

        let start = Instant::now();
        let hits = store.search(&query, 10).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(hits.len(), 10);
        println!("5000x384 flat search elapsed: {elapsed:?}");
        assert!(
            elapsed.as_millis() < 100,
            "expected fast search, took {elapsed:?}"
        );
    }
}
