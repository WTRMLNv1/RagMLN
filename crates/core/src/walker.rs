use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use ignore::{DirEntry, WalkBuilder};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Supported source code languages for indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Language {
    Rust,
}

impl Language {
    /// Detects the language of a file from its path extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        Self::from_extension(ext)
    }

    /// Detects the language from a file extension (without the leading dot).
    pub fn from_extension(ext: &str) -> Option<Self> {
        if ext.eq_ignore_ascii_case("rs") {
            Some(Self::Rust)
        } else {
            None
        }
    }
}

/// A source file discovered by the walker along with its language and content hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalkedFile {
    /// Path relative to the walked root directory.
    pub path: PathBuf,
    pub language: Language,
    /// Hex-encoded BLAKE3 hash of the file's contents.
    pub content_hash: String,
}

/// Configuration for the repository file walker.
#[derive(Debug, Clone, Copy)]
pub struct WalkerConfig {
    /// Maximum file size in bytes. Files larger than this are skipped.
    pub max_file_size: u64,
}

impl Default for WalkerConfig {
    fn default() -> Self {
        Self {
            max_file_size: 1024 * 1024, // 1 MiB
        }
    }
}

/// Errors that can occur while walking a repository.
#[derive(Debug, Error)]
pub enum WalkError {
    #[error("root path does not exist or is not a directory: {0}")]
    InvalidRoot(PathBuf),

    #[error("walk error: {0}")]
    Walk(#[from] ignore::Error),

    #[error("failed to read file {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

const LOCKFILE_NAMES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lock",
    "bun.lockb",
    "poetry.lock",
    "uv.lock",
    "Gemfile.lock",
    "composer.lock",
    "flake.lock",
];

fn is_lockfile(name: &OsStr) -> bool {
    let Some(name_str) = name.to_str() else {
        return false;
    };
    LOCKFILE_NAMES.contains(&name_str)
        || Path::new(name_str)
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
}

fn should_visit(entry: &DirEntry) -> bool {
    let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
    if is_dir && entry.file_name() == "target" {
        return false;
    }

    let is_file = entry.file_type().is_some_and(|ft| ft.is_file());
    if is_file && is_lockfile(entry.file_name()) {
        return false;
    }

    true
}

/// Walks `root` respecting `.gitignore`, skipping `target/`, lockfiles, and files
/// exceeding `config.max_file_size`. Returns a deterministically sorted list of
/// `(path, language, content_hash)` entries for supported languages.
pub fn walk_files(
    root: impl AsRef<Path>,
    config: &WalkerConfig,
) -> Result<Vec<WalkedFile>, WalkError> {
    let root = root.as_ref();
    if !root.is_dir() {
        return Err(WalkError::InvalidRoot(root.to_path_buf()));
    }

    let mut files = Vec::new();
    let walker = WalkBuilder::new(root)
        .max_filesize(Some(config.max_file_size))
        .filter_entry(should_visit)
        .build();

    for result in walker {
        let entry = result?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }

        let abs_path = entry.path();
        let Some(language) = Language::from_path(abs_path) else {
            continue;
        };

        let bytes = fs::read(abs_path).map_err(|source| WalkError::ReadFile {
            path: abs_path.to_path_buf(),
            source,
        })?;
        let content_hash = blake3::hash(&bytes).to_hex().to_string();

        let rel_path = abs_path
            .strip_prefix(root)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| abs_path.to_path_buf());

        files.push(WalkedFile {
            path: rel_path,
            language,
            content_hash,
        });
    }

    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn write(dir: &Path, rel: &str, content: &[u8]) {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }

    #[test]
    fn walks_rust_files_and_respects_exclusions() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        // Initialize a git repo so ignore crate reads .gitignore reliably.
        fs::create_dir(root.join(".git")).unwrap();
        write(root, ".gitignore", b"ignored_dir/\nignored.rs\n");

        write(root, "src/main.rs", b"fn main() {}");
        write(root, "src/lib.rs", b"pub fn add(a: i32, b: i32) -> i32 { a + b }");
        write(root, "README.md", b"# readme");
        write(root, "Cargo.lock", b"lock");
        write(root, "custom.lock", b"lock");
        write(root, "target/debug/build.rs", b"fn main() {}");
        write(root, "ignored_dir/foo.rs", b"fn foo() {}");
        write(root, "ignored.rs", b"fn ignored() {}");
        write(root, "src/too_big.rs", &[b'a'; 200]);

        let cfg = WalkerConfig { max_file_size: 100 };
        let first = walk_files(root, &cfg).unwrap();
        let second = walk_files(root, &cfg).unwrap();

        assert_eq!(first, second, "running twice must yield identical results and hashes");

        let paths: Vec<_> = first.iter().map(|f| f.path.to_string_lossy().replace('\\', "/")).collect();
        assert_eq!(paths, vec!["src/lib.rs", "src/main.rs"]);
        assert!(first.iter().all(|f| f.language == Language::Rust));
        assert!(first.iter().all(|f| f.content_hash.len() == 64));
    }

    #[test]
    fn invalid_root_returns_error() {
        let tmp = TempDir::new().unwrap();
        let missing = tmp.path().join("does_not_exist");
        let err = walk_files(&missing, &WalkerConfig::default()).unwrap_err();
        assert!(matches!(err, WalkError::InvalidRoot(_)));
    }
}
