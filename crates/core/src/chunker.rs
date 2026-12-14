use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tree_sitter::{Node, Parser};

use crate::walker::Language;

/// Semantic kind of a code chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkKind {
    Function,
    Method,
    Struct,
    Enum,
    Trait,
    Const,
    Static,
    TypeAlias,
    Macro,
    Misc,
}

/// A single indexable unit of source code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub path: PathBuf,
    pub start_line: usize,
    pub end_line: usize,
    pub kind: ChunkKind,
    pub name: String,
    pub parent: Option<String>,
    pub signature: String,
    pub doc_comment: Option<String>,
    pub body_text: String,
    pub embed_text: String,
    pub content_hash: String,
}

/// Configuration for AST-based code chunking.
#[derive(Debug, Clone, Copy)]
pub struct ChunkerConfig {
    /// Approximate token limit per chunk before splitting large functions at statement boundaries.
    pub max_tokens: usize,
    /// Approximate token threshold below which consts, statics, and type aliases are merged
    /// into a single per-file `misc` chunk.
    pub min_tiny_tokens: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            min_tiny_tokens: 40,
        }
    }
}

/// Errors that can occur while chunking a source file.
#[derive(Debug, Error)]
pub enum ChunkError {
    #[error("failed to read file {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to initialize tree-sitter parser for {0:?}")]
    ParserInit(Language),

    #[error("failed to parse source file: {0}")]
    ParseFailed(PathBuf),
}

/// Rough token count estimator (~4 characters per token).
pub fn approx_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Reads a file from disk and chunks it according to `language` and `config`.
pub fn chunk_file(
    root: impl AsRef<Path>,
    rel_path: impl AsRef<Path>,
    language: Language,
    config: &ChunkerConfig,
) -> Result<Vec<Chunk>, ChunkError> {
    let rel_path = rel_path.as_ref();
    let abs_path = root.as_ref().join(rel_path);
    let source = fs::read_to_string(&abs_path).map_err(|source| ChunkError::ReadFile {
        path: abs_path,
        source,
    })?;
    chunk_source(rel_path, &source, language, config)
}

/// Chunks an in-memory source string for `rel_path`.
pub fn chunk_source(
    rel_path: impl AsRef<Path>,
    source: &str,
    language: Language,
    config: &ChunkerConfig,
) -> Result<Vec<Chunk>, ChunkError> {
    let rel_path = rel_path.as_ref();
    let mut parser = Parser::new();
    match language {
        Language::Rust => {
            parser
                .set_language(&tree_sitter_rust::LANGUAGE.into())
                .map_err(|_| ChunkError::ParserInit(language))?;
        }
    }

    let tree = parser
        .parse(source, None)
        .ok_or_else(|| ChunkError::ParseFailed(rel_path.to_path_buf()))?;

    let mut ctx = ExtractContext {
        path: rel_path,
        source,
        config,
        chunks: Vec::new(),
        tiny_items: Vec::new(),
    };

    ctx.visit_container(tree.root_node(), &[]);
    ctx.flush_tiny_items();

    Ok(ctx.chunks)
}

struct TinyItem {
    start_line: usize,
    end_line: usize,
    parent: Option<String>,
    text: String,
}

struct ExtractContext<'a> {
    path: &'a Path,
    source: &'a str,
    config: &'a ChunkerConfig,
    chunks: Vec<Chunk>,
    tiny_items: Vec<TinyItem>,
}

impl<'a> ExtractContext<'a> {
    fn slice(&self, node: Node<'_>) -> &'a str {
        &self.source[node.start_byte()..node.end_byte()]
    }

    fn visit_container(&mut self, container: Node<'_>, scope: &[String]) {
        let mut cursor = container.walk();
        for child in container.named_children(&mut cursor) {
            match child.kind() {
                "function_item" => self.emit_function(child, scope, ChunkKind::Function),
                "struct_item" => self.emit_named_item(child, scope, ChunkKind::Struct),
                "enum_item" => self.emit_named_item(child, scope, ChunkKind::Enum),
                "trait_item" => self.emit_named_item(child, scope, ChunkKind::Trait),
                "macro_definition" => self.emit_macro(child, scope),
                "const_item" => self.handle_small_or_normal(child, scope, ChunkKind::Const),
                "static_item" => self.handle_small_or_normal(child, scope, ChunkKind::Static),
                "type_item" => self.handle_small_or_normal(child, scope, ChunkKind::TypeAlias),
                "impl_item" => self.visit_impl(child, scope),
                "mod_item" => self.visit_mod(child, scope),
                _ => {}
            }
        }
    }

    fn visit_mod(&mut self, mod_node: Node<'_>, scope: &[String]) {
        let Some(body) = mod_node.child_by_field_name("body") else {
            return;
        };
        let name = node_name(mod_node, self.source).unwrap_or_else(|| "mod".to_string());
        let mut next_scope = scope.to_vec();
        next_scope.push(format!("mod {name}"));
        self.visit_container(body, &next_scope);
    }

    fn visit_impl(&mut self, impl_node: Node<'_>, scope: &[String]) {
        let Some(body) = impl_node.child_by_field_name("body") else {
            return;
        };
        let header = self.source[impl_node.start_byte()..body.start_byte()]
            .trim()
            .to_string();
        let mut next_scope = scope.to_vec();
        next_scope.push(header);

        let mut cursor = body.walk();
        for child in body.named_children(&mut cursor) {
            match child.kind() {
                "function_item" => self.emit_function(child, &next_scope, ChunkKind::Method),
                "const_item" => self.handle_small_or_normal(child, &next_scope, ChunkKind::Const),
                "type_item" => {
                    self.handle_small_or_normal(child, &next_scope, ChunkKind::TypeAlias)
                }
                "macro_definition" => self.emit_macro(child, &next_scope),
                _ => {}
            }
        }
    }

    fn emit_named_item(&mut self, node: Node<'_>, scope: &[String], kind: ChunkKind) {
        let body_text = self.slice(node).trim().to_string();
        if body_text.is_empty() {
            return;
        }
        let name = node_name(node, self.source).unwrap_or_else(|| "anonymous".to_string());
        let signature = extract_item_signature(node, self.source);
        let doc_comment = extract_doc_comment(node, self.source);
        let parent = format_parent(scope);

        self.push_chunk(
            node.start_position().row + 1,
            node.end_position().row + 1,
            kind,
            name,
            parent,
            signature,
            doc_comment,
            body_text,
        );
    }

    fn emit_macro(&mut self, node: Node<'_>, scope: &[String]) {
        let body_text = self.slice(node).trim().to_string();
        if body_text.is_empty() {
            return;
        }
        let name = node_name(node, self.source).unwrap_or_else(|| "macro".to_string());
        let signature = format!("macro_rules! {name}");
        let doc_comment = extract_doc_comment(node, self.source);
        let parent = format_parent(scope);

        self.push_chunk(
            node.start_position().row + 1,
            node.end_position().row + 1,
            ChunkKind::Macro,
            name,
            parent,
            signature,
            doc_comment,
            body_text,
        );
    }

    fn handle_small_or_normal(&mut self, node: Node<'_>, scope: &[String], kind: ChunkKind) {
        let text = self.slice(node).trim().to_string();
        if text.is_empty() {
            return;
        }

        if approx_tokens(&text) < self.config.min_tiny_tokens {
            self.tiny_items.push(TinyItem {
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                parent: format_parent(scope),
                text,
            });
            return;
        }

        let name = node_name(node, self.source).unwrap_or_else(|| "item".to_string());
        let signature = extract_const_or_type_signature(node, self.source);
        let doc_comment = extract_doc_comment(node, self.source);
        let parent = format_parent(scope);

        self.push_chunk(
            node.start_position().row + 1,
            node.end_position().row + 1,
            kind,
            name,
            parent,
            signature,
            doc_comment,
            text,
        );
    }

    fn emit_function(&mut self, node: Node<'_>, scope: &[String], kind: ChunkKind) {
        let full_text = self.slice(node).trim().to_string();
        if full_text.is_empty() {
            return;
        }

        let base_name = node_name(node, self.source).unwrap_or_else(|| "fn".to_string());
        let doc_comment = extract_doc_comment(node, self.source);
        let parent = format_parent(scope);

        let Some(body_node) = node.child_by_field_name("body") else {
            // Function declaration without a body (e.g. extern or trait signature).
            let signature = full_text.clone();
            self.push_chunk(
                node.start_position().row + 1,
                node.end_position().row + 1,
                kind,
                base_name,
                parent,
                signature,
                doc_comment,
                full_text,
            );
            return;
        };

        let signature = self.source[node.start_byte()..body_node.start_byte()]
            .trim()
            .to_string();

        if approx_tokens(&full_text) <= self.config.max_tokens {
            self.push_chunk(
                node.start_position().row + 1,
                node.end_position().row + 1,
                kind,
                base_name,
                parent,
                signature,
                doc_comment,
                full_text,
            );
            return;
        }

        // Split oversized function at statement boundaries inside the body block.
        let mut cursor = body_node.walk();
        let stmts: Vec<Node<'_>> = body_node.named_children(&mut cursor).collect();
        if stmts.len() <= 1 {
            self.push_chunk(
                node.start_position().row + 1,
                node.end_position().row + 1,
                kind,
                base_name,
                parent,
                signature,
                doc_comment,
                full_text,
            );
            return;
        }

        let sig_tokens = approx_tokens(&signature) + 4;
        let stmt_budget = self
            .config
            .max_tokens
            .saturating_sub(sig_tokens)
            .max(self.config.max_tokens / 4)
            .max(1);

        let mut parts: Vec<(usize, usize, String)> = Vec::new();
        let mut group_start_idx = 0usize;

        while group_start_idx < stmts.len() {
            let mut group_end_idx = group_start_idx;
            let start_byte = stmts[group_start_idx].start_byte();
            let mut end_byte = stmts[group_end_idx].end_byte();

            while group_end_idx + 1 < stmts.len() {
                let candidate_end = stmts[group_end_idx + 1].end_byte();
                let candidate_slice = self.source[start_byte..candidate_end].trim();
                if approx_tokens(candidate_slice) <= stmt_budget {
                    group_end_idx += 1;
                    end_byte = candidate_end;
                } else {
                    break;
                }
            }

            let inner = self.source[start_byte..end_byte].trim();
            if !inner.is_empty() {
                let start_line = if parts.is_empty() {
                    node.start_position().row + 1
                } else {
                    stmts[group_start_idx].start_position().row + 1
                };
                let end_line = stmts[group_end_idx].end_position().row + 1;
                let part_body = format!("{signature} {{\n{inner}\n}}");
                parts.push((start_line, end_line, part_body));
            }

            group_start_idx = group_end_idx + 1;
        }

        if parts.is_empty() {
            self.push_chunk(
                node.start_position().row + 1,
                node.end_position().row + 1,
                kind,
                base_name,
                parent,
                signature,
                doc_comment,
                full_text,
            );
            return;
        }

        let total = parts.len();
        for (idx, (start_line, end_line, part_body)) in parts.into_iter().enumerate() {
            let name = if total > 1 {
                format!("{base_name} (part {}/{total})", idx + 1)
            } else {
                base_name.clone()
            };
            self.push_chunk(
                start_line,
                end_line,
                kind,
                name,
                parent.clone(),
                signature.clone(),
                if idx == 0 { doc_comment.clone() } else { None },
                part_body,
            );
        }
    }

    fn flush_tiny_items(&mut self) {
        if self.tiny_items.is_empty() {
            return;
        }

        let items = std::mem::take(&mut self.tiny_items);
        let start_line = items.iter().map(|i| i.start_line).min().unwrap_or(1);
        let end_line = items.iter().map(|i| i.end_line).max().unwrap_or(1);

        let mut body_parts = Vec::with_capacity(items.len());
        for item in &items {
            if let Some(parent) = &item.parent {
                body_parts.push(format!("// {parent}\n{}", item.text));
            } else {
                body_parts.push(item.text.clone());
            }
        }
        let body_text = body_parts.join("\n");

        self.push_chunk(
            start_line,
            end_line,
            ChunkKind::Misc,
            "misc".to_string(),
            None,
            "misc constants and type aliases".to_string(),
            None,
            body_text,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_chunk(
        &mut self,
        start_line: usize,
        end_line: usize,
        kind: ChunkKind,
        name: String,
        parent: Option<String>,
        signature: String,
        doc_comment: Option<String>,
        body_text: String,
    ) {
        let embed_text = build_embed_text(
            self.path,
            parent.as_deref(),
            &signature,
            doc_comment.as_deref(),
            &body_text,
        );
        let content_hash = blake3::hash(body_text.as_bytes()).to_hex().to_string();
        let norm_path = self.path.display().to_string().replace('\\', "/");
        let id = format!(
            "{}:{}:{}:{}",
            norm_path,
            start_line,
            end_line,
            &content_hash[..12]
        );

        self.chunks.push(Chunk {
            id,
            path: self.path.to_path_buf(),
            start_line,
            end_line,
            kind,
            name,
            parent,
            signature,
            doc_comment,
            body_text,
            embed_text,
            content_hash,
        });
    }
}

fn format_parent(scope: &[String]) -> Option<String> {
    if scope.is_empty() {
        None
    } else {
        Some(scope.join(" > "))
    }
}

fn node_name(node: Node<'_>, source: &str) -> Option<String> {
    node.child_by_field_name("name")
        .map(|n| source[n.start_byte()..n.end_byte()].trim().to_string())
}

fn extract_item_signature(node: Node<'_>, source: &str) -> String {
    if let Some(body) = node.child_by_field_name("body") {
        return source[node.start_byte()..body.start_byte()]
            .trim()
            .to_string();
    }
    let raw = &source[node.start_byte()..node.end_byte()];
    if let Some(idx) = raw.find('{').or_else(|| raw.find(';')) {
        raw[..idx].trim().to_string()
    } else {
        raw.trim().to_string()
    }
}

fn extract_const_or_type_signature(node: Node<'_>, source: &str) -> String {
    let raw = &source[node.start_byte()..node.end_byte()];
    if let Some(idx) = raw.find('=').or_else(|| raw.find(';')) {
        raw[..idx].trim().to_string()
    } else {
        raw.trim().to_string()
    }
}

fn extract_doc_comment(node: Node<'_>, source: &str) -> Option<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut prev = node.prev_sibling();

    while let Some(sib) = prev {
        match sib.kind() {
            "line_comment" => {
                let text = source[sib.start_byte()..sib.end_byte()].trim();
                if text.starts_with("///") && !text.starts_with("////") {
                    let cleaned = text.trim_start_matches("///").trim_start();
                    lines.push(cleaned.to_string());
                } else {
                    break;
                }
            }
            "block_comment" => {
                let text = source[sib.start_byte()..sib.end_byte()].trim();
                if text.starts_with("/**") && !text.starts_with("/***") {
                    let inner = text
                        .trim_start_matches("/**")
                        .trim_end_matches("*/")
                        .lines()
                        .map(|l| l.trim().trim_start_matches('*').trim_start())
                        .collect::<Vec<_>>()
                        .join("\n")
                        .trim()
                        .to_string();
                    if !inner.is_empty() {
                        lines.push(inner);
                    }
                } else {
                    break;
                }
            }
            "attribute_item" => {
                // Skip attributes like #[derive(...)] or #[inline] between doc comment and item.
            }
            _ => break,
        }
        prev = sib.prev_sibling();
    }

    if lines.is_empty() {
        None
    } else {
        lines.reverse();
        Some(lines.join("\n"))
    }
}

fn build_embed_text(
    path: &Path,
    parent: Option<&str>,
    signature: &str,
    doc_comment: Option<&str>,
    body_text: &str,
) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "file: {}",
        path.display().to_string().replace('\\', "/")
    ));
    if let Some(p) = parent {
        if !p.is_empty() {
            parts.push(format!("parent: {p}"));
        }
    }
    if !signature.is_empty() {
        parts.push(format!("signature: {signature}"));
    }
    if let Some(doc) = doc_comment {
        if !doc.is_empty() {
            parts.push(format!("doc:\n{doc}"));
        }
    }
    parts.push(format!("code:\n{body_text}"));
    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_items_and_impl_methods_with_parent_context() {
        let src = r#"
/// A point in 2D space.
#[derive(Debug, Clone)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

pub enum Color {
    Red,
    Blue,
}

pub trait Drawable {
    fn draw(&self);
}

impl Drawable for Point {
    /// Draws the point.
    fn draw(&self) {
        println!("{}, {}", self.x, self.y);
    }

    fn helper(&self) -> i32 {
        self.x + self.y
    }
}

macro_rules! make_point {
    ($x:expr, $y:expr) => {
        Point { x: $x, y: $y }
    };
}
"#;
        let chunks = chunk_source("src/lib.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        let kinds_and_names: Vec<_> = chunks.iter().map(|c| (c.kind, c.name.as_str())).collect();
        assert_eq!(
            kinds_and_names,
            vec![
                (ChunkKind::Struct, "Point"),
                (ChunkKind::Enum, "Color"),
                (ChunkKind::Trait, "Drawable"),
                (ChunkKind::Method, "draw"),
                (ChunkKind::Method, "helper"),
                (ChunkKind::Macro, "make_point"),
            ]
        );

        assert_eq!(chunks[0].doc_comment.as_deref(), Some("A point in 2D space."));
        assert_eq!(chunks[3].parent.as_deref(), Some("impl Drawable for Point"));
        assert_eq!(chunks[3].doc_comment.as_deref(), Some("Draws the point."));
        assert_eq!(chunks[4].parent.as_deref(), Some("impl Drawable for Point"));
        assert!(chunks[3].embed_text.contains("impl Drawable for Point"));
    }

    #[test]
    fn merges_tiny_consts_and_types_into_misc() {
        let src = r#"
const A: i32 = 1;
static B: &str = "hi";
type MyInt = i32;

pub fn work() -> MyInt {
    A
}
"#;
        let chunks = chunk_source("src/const_only.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].kind, ChunkKind::Function);
        assert_eq!(chunks[1].kind, ChunkKind::Misc);
        assert_eq!(chunks[1].name, "misc");
        assert!(chunks[1].body_text.contains("const A: i32 = 1;"));
        assert!(chunks[1].body_text.contains("static B: &str = \"hi\";"));
        assert!(chunks[1].body_text.contains("type MyInt = i32;"));
    }

    #[test]
    fn splits_oversized_function_at_statement_boundaries() {
        let src = r#"
pub fn big_fn(x: i32) -> i32 {
    let a = x + 1;
    let b = a * 2;
    let c = b + 3;
    let d = c * 4;
    let e = d + 5;
    let f = e * 6;
    f
}
"#;
        let cfg = ChunkerConfig {
            max_tokens: 25,
            min_tiny_tokens: 40,
        };
        let chunks = chunk_source("src/big.rs", src, Language::Rust, &cfg).unwrap();
        assert!(chunks.len() >= 2, "expected function to split into multiple parts");
        for chunk in &chunks {
            assert_eq!(chunk.kind, ChunkKind::Function);
            assert_eq!(chunk.signature, "pub fn big_fn(x: i32) -> i32");
            assert!(chunk.body_text.starts_with("pub fn big_fn(x: i32) -> i32 {"));
            assert!(chunk.body_text.ends_with('}'));
        }
    }

    #[test]
    fn skips_files_with_no_items() {
        let src = r#"
// Just comments and use statements.
use std::collections::HashMap;
mod submodule;
"#;
        let chunks = chunk_source("src/empty.rs", src, Language::Rust, &ChunkerConfig::default()).unwrap();
        assert!(chunks.is_empty());
    }
}
