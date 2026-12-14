use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use codesearch_core::{chunk_file, walk_files, ChunkerConfig, WalkerConfig};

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
    }
}
