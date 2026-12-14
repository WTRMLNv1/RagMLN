use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use codesearch_core::{walk_files, WalkerConfig};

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
    }
}
