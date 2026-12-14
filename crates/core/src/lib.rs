pub mod bm25;
pub mod chunker;
pub mod embedder;
pub mod search;
pub mod vector_store;
pub mod walker;

pub use bm25::{tokenize_code, Bm25Error, Bm25Index};
pub use chunker::{chunk_file, chunk_source, Chunk, ChunkError, ChunkKind, ChunkerConfig};
pub use embedder::{
    EmbedError, EmbedStats, Embedder, OnnxEmbedder, OnnxEmbedderConfig, PoolingStrategy,
};
pub use search::{
    hybrid_search, reciprocal_rank_fusion, SearchConfig, SearchError, SearchMode,
};
pub use vector_store::{ChunkId, FlatVectorStore, SearchHit, VectorStore, VectorStoreError};
pub use walker::{walk_files, Language, WalkError, WalkedFile, WalkerConfig};
