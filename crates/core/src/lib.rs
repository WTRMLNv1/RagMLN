pub mod chunker;
pub mod embedder;
pub mod vector_store;
pub mod walker;

pub use chunker::{chunk_file, chunk_source, Chunk, ChunkError, ChunkKind, ChunkerConfig};
pub use embedder::{
    EmbedError, EmbedStats, Embedder, OnnxEmbedder, OnnxEmbedderConfig, PoolingStrategy,
};
pub use vector_store::{ChunkId, FlatVectorStore, SearchHit, VectorStore, VectorStoreError};
pub use walker::{walk_files, Language, WalkError, WalkedFile, WalkerConfig};
