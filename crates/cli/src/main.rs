use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use codesearch_core::{
    chunk_file, walk_files, Bm25Index, ChunkerConfig, Embedder, OnnxEmbedder, OnnxEmbedderConfig,
    WalkerConfig,
};

#[derive(Parser)]
#[command(name = "codesearch", about = "Local code RAG and search CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Walk a repository and print discovered (path, language, content_hash) entries.
    Walk {
        /// Root directory to walk.
        path: PathBuf,

        /// Maximum file size in bytes (files larger than this are skipped).
        #[arg(long, default_value_t = WalkerConfig::default().max_file_size)]
        max_size: u64,
    },

    /// Walk and chunk a repository, emitting one JSON object per line (JSONL).
    Chunk {
        /// Root directory to walk and chunk.
        path: PathBuf,

        /// Maximum file size in bytes.
        #[arg(long, default_value_t = WalkerConfig::default().max_file_size)]
        max_size: u64,

        /// Approximate maximum tokens per chunk before splitting large functions.
        #[arg(long, default_value_t = ChunkerConfig::default().max_tokens)]
        max_tokens: usize,

        /// Approximate token threshold below which consts/statics/type aliases merge into misc.
        #[arg(long, default_value_t = ChunkerConfig::default().min_tiny_tokens)]
        min_tiny_tokens: usize,
    },

    /// Walk, chunk, and embed a repository, reporting baseline timing and determinism check.
    Embed {
        /// Root directory to walk, chunk, and embed.
        path: PathBuf,

        /// Hugging Face model ID (ONNX).
        #[arg(long, default_value = "Xenova/bge-small-en-v1.5")]
        model: String,

        /// Model file path inside the Hugging Face repo.
        #[arg(long, default_value = "onnx/model_quantized.onnx")]
        model_file: String,

        /// Batch size for embedding inference.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,

        /// Maximum token length per input before truncation.
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,

        /// Maximum padded tokens (`batch * seq_len`) per inference batch.
        #[arg(long, default_value_t = 4096)]
        max_batch_tokens: usize,

        /// ONNX Runtime intra-op thread count (defaults to physical cores).
        #[arg(long)]
        threads: Option<usize>,

        /// Maximum file size in bytes.
        #[arg(long, default_value_t = WalkerConfig::default().max_file_size)]
        max_size: u64,
    },

    /// Walk, chunk, and search a repository with BM25.
    Bm25 {
        /// Root directory to index and search.
        path: PathBuf,

        /// Query string.
        query: String,

        /// Number of top results to return.
        #[arg(short = 'k', long, default_value_t = 5)]
        top_k: usize,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Walk { path, max_size } => {
            let config = WalkerConfig {
                max_file_size: max_size,
            };
            match walk_files(&path, &config) {
                Ok(files) => {
                    for file in &files {
                        println!(
                            "{}\t{:?}\t{}",
                            file.path.display(),
                            file.language,
                            file.content_hash
                        );
                    }
                    eprintln!("Total files: {}", files.len());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("Error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Chunk {
            path,
            max_size,
            max_tokens,
            min_tiny_tokens,
        } => {
            let walk_cfg = WalkerConfig {
                max_file_size: max_size,
            };
            let chunk_cfg = ChunkerConfig {
                max_tokens,
                min_tiny_tokens,
            };
            let files = match walk_files(&path, &walk_cfg) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Error walking {}: {err}", path.display());
                    return ExitCode::FAILURE;
                }
            };

            let stdout = io::stdout();
            let mut out = BufWriter::new(stdout.lock());
            let mut total_chunks = 0usize;
            let mut files_with_chunks = 0usize;

            for file in &files {
                match chunk_file(&path, &file.path, file.language, &chunk_cfg) {
                    Ok(chunks) => {
                        if !chunks.is_empty() {
                            files_with_chunks += 1;
                        }
                        for chunk in chunks {
                            if let Err(err) = serde_json::to_writer(&mut out, &chunk)
                                .and_then(|_| writeln!(out).map_err(serde_json::Error::io))
                            {
                                eprintln!("Error writing JSONL: {err}");
                                return ExitCode::FAILURE;
                            }
                            total_chunks += 1;
                        }
                    }
                    Err(err) => {
                        eprintln!("Error chunking {}: {err}", file.path.display());
                        return ExitCode::FAILURE;
                    }
                }
            }

            if let Err(err) = out.flush() {
                eprintln!("Error flushing stdout: {err}");
                return ExitCode::FAILURE;
            }
            eprintln!(
                "Total chunks: {} (from {}/{} files)",
                total_chunks,
                files_with_chunks,
                files.len()
            );
            ExitCode::SUCCESS
        }
        Commands::Embed {
            path,
            model,
            model_file,
            batch_size,
            max_tokens,
            max_batch_tokens,
            threads,
            max_size,
        } => {
            let walk_start = Instant::now();
            let files = match walk_files(
                &path,
                &WalkerConfig {
                    max_file_size: max_size,
                },
            ) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Error walking {}: {err}", path.display());
                    return ExitCode::FAILURE;
                }
            };

            let chunk_cfg = ChunkerConfig::default();
            let mut texts = Vec::new();
            let mut zero_chunk_files = Vec::new();
            for file in &files {
                match chunk_file(&path, &file.path, file.language, &chunk_cfg) {
                    Ok(chunks) => {
                        if chunks.is_empty() {
                            zero_chunk_files.push(file.path.display().to_string());
                        }
                        for chunk in chunks {
                            texts.push(chunk.embed_text);
                        }
                    }
                    Err(err) => {
                        eprintln!("Error chunking {}: {err}", file.path.display());
                        return ExitCode::FAILURE;
                    }
                }
            }
            let prep_elapsed = walk_start.elapsed();

            let load_start = Instant::now();
            eprintln!("Loading model {model} ({model_file})...");
            let mut embed_cfg = OnnxEmbedderConfig {
                model_id: model,
                model_file,
                batch_size,
                max_tokens,
                max_batch_tokens,
                ..Default::default()
            };
            if let Some(t) = threads {
                embed_cfg.intra_threads = t.max(1);
            }
            let used_threads = embed_cfg.intra_threads;
            let embedder = match OnnxEmbedder::from_hf(embed_cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("Error loading embedder: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let load_elapsed = load_start.elapsed();

            let embed_start = Instant::now();
            let (vectors, stats) = match embedder.embed_with_stats(&texts) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Error embedding chunks: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let embed_elapsed = embed_start.elapsed();

            if let (Some(first_text), Some(first_vec)) = (texts.first(), vectors.first()) {
                let single_a = match embedder.embed(std::slice::from_ref(first_text)) {
                    Ok(v) => v,
                    Err(err) => {
                        eprintln!("Error re-embedding sample: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let single_b = match embedder.embed(std::slice::from_ref(first_text)) {
                    Ok(v) => v,
                    Err(err) => {
                        eprintln!("Error re-embedding sample: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let same_call_diff = single_a[0]
                    .iter()
                    .zip(single_b[0].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let batch_vs_single_cosine: f32 = first_vec
                    .iter()
                    .zip(single_a[0].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let norm: f32 = first_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
                println!(
                    "Determinism same-input max_diff: {same_call_diff:.2e}, batch-vs-single cosine: {batch_vs_single_cosine:.6}, L2 norm: {norm:.6}"
                );
            }

            // Measure warm single-query latency (20 iterations).
            let query = vec!["Represent this sentence for searching relevant passages: find order execution risk check".to_string()];
            let _ = embedder.embed(&query); // warmup
            let mut q_times_ms = Vec::with_capacity(20);
            for _ in 0..20 {
                let t0 = Instant::now();
                if let Err(err) = embedder.embed(&query) {
                    eprintln!("Error benchmarking query: {err}");
                    return ExitCode::FAILURE;
                }
                q_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            q_times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q_p50 = q_times_ms[q_times_ms.len() / 2];
            let q_p95 = q_times_ms[((q_times_ms.len() as f64 * 0.95) as usize).min(q_times_ms.len() - 1)];

            let chunks_per_sec = if embed_elapsed.as_secs_f64() > 0.0 {
                vectors.len() as f64 / embed_elapsed.as_secs_f64()
            } else {
                0.0
            };
            let cap_pct = if stats.count > 0 {
                (stats.truncated_count as f64 / stats.count as f64) * 100.0
            } else {
                0.0
            };

            println!(
                "Model: {} (dim={}, max_tokens={}, threads={})",
                embedder.model_name(),
                embedder.dim(),
                embedder.max_tokens(),
                used_threads
            );
            println!("Chunks embedded: {} (from {}/{} files)", vectors.len(), files.len() - zero_chunk_files.len(), files.len());
            println!(
                "Token lengths: p50={}, p95={}, max={}, at_cap={} ({:.1}%)",
                stats.p50_tokens, stats.p95_tokens, stats.max_tokens_seen, stats.truncated_count, cap_pct
            );
            println!("Walk + chunk time: {:.2?}", prep_elapsed);
            println!("Model load time:   {:.2?}", load_elapsed);
            println!(
                "Embed time:        {:.2?} ({:.1} chunks/s)",
                embed_elapsed, chunks_per_sec
            );
            println!("Warm query latency (20 runs): p50={q_p50:.2}ms, p95={q_p95:.2}ms");
            if !zero_chunk_files.is_empty() {
                println!("Zero-chunk files ({}): {}", zero_chunk_files.len(), zero_chunk_files.join(", "));
            }
            ExitCode::SUCCESS
        }
        Commands::Bm25 { path, query, top_k } => {
            let t0 = Instant::now();
            let files = match walk_files(&path, &WalkerConfig::default()) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Error walking {}: {err}", path.display());
                    return ExitCode::FAILURE;
                }
            };
            let chunk_cfg = ChunkerConfig::default();
            let mut chunks = std::collections::HashMap::new();
            let mut index = Bm25Index::new();
            for file in &files {
                match chunk_file(&path, &file.path, file.language, &chunk_cfg) {
                    Ok(file_chunks) => {
                        for chunk in file_chunks {
                            index.insert_chunk(&chunk);
                            chunks.insert(chunk.id.clone(), chunk);
                        }
                    }
                    Err(err) => {
                        eprintln!("Error chunking {}: {err}", file.path.display());
                        return ExitCode::FAILURE;
                    }
                }
            }
            let index_elapsed = t0.elapsed();

            let search_t0 = Instant::now();
            let hits = index.search(&query, top_k);
            let search_elapsed = search_t0.elapsed();

            println!(
                "Indexed {} chunks in {:.2?}; BM25 search in {:.2?}:",
                index.len(),
                index_elapsed,
                search_elapsed
            );
            for (rank, hit) in hits.iter().enumerate() {
                if let Some(c) = chunks.get(&hit.id) {
                    println!(
                        "{}. [{:.3}] {}:{} {:?} `{}` ({})",
                        rank + 1,
                        hit.score,
                        c.path.display(),
                        c.start_line,
                        c.kind,
                        c.name,
                        c.signature
                    );
                }
            }
            ExitCode::SUCCESS
        }
    }
}
