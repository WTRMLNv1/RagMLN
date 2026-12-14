use std::path::Path;
use std::sync::Mutex;

use hf_hub::api::sync::Api;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use thiserror::Error;
use tokenizers::{Tokenizer, TruncationParams};

/// Errors produced during embedder initialization or inference.
#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("failed to fetch model from Hugging Face Hub: {0}")]
    Hub(#[from] hf_hub::api::sync::ApiError),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("unexpected ONNX output shape: expected 3D [batch, seq, dim], got {0:?}")]
    UnexpectedOutputShape(Vec<i64>),
}

impl<R> From<ort::Error<R>> for EmbedError {
    fn from(err: ort::Error<R>) -> Self {
        Self::Ort(err.to_string())
    }
}

/// Trait for text embedding models so different backends/models can be swapped and compared.
pub trait Embedder: Send + Sync {
    /// Human-readable model identifier.
    fn model_name(&self) -> &str;

    /// Output vector dimensionality.
    fn dim(&self) -> usize;

    /// Maximum number of tokens per input before truncation.
    fn max_tokens(&self) -> usize;

    /// Embeds a slice of texts into L2-normalized vectors in the same order.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError>;
}

/// Token pooling strategy over the final hidden state `[batch, seq_len, hidden_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingStrategy {
    /// Use the `[CLS]` token (index 0), e.g. for `BAAI/bge-*` models.
    Cls,
    /// Attention-masked mean pooling over all non-padding tokens, e.g. for `all-MiniLM-*`.
    Mean,
}

/// Token-length statistics collected during embedding.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbedStats {
    pub count: usize,
    pub p50_tokens: usize,
    pub p95_tokens: usize,
    pub max_tokens_seen: usize,
    pub truncated_count: usize,
}

/// Configuration for [`OnnxEmbedder`].
#[derive(Debug, Clone)]
pub struct OnnxEmbedderConfig {
    pub model_id: String,
    pub model_file: String,
    pub tokenizer_file: String,
    pub max_tokens: usize,
    pub batch_size: usize,
    /// Maximum padded tokens (`batch_len * seq_len`) per inference batch.
    pub max_batch_tokens: usize,
    pub pooling: PoolingStrategy,
    pub intra_threads: usize,
}

impl Default for OnnxEmbedderConfig {
    fn default() -> Self {
        let physical_cores = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(4);
        Self {
            model_id: "Xenova/bge-small-en-v1.5".to_string(),
            model_file: "onnx/model_quantized.onnx".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            max_tokens: 512,
            batch_size: 32,
            max_batch_tokens: 4096,
            pooling: PoolingStrategy::Cls,
            intra_threads: physical_cores,
        }
    }
}

/// Local CPU embedder backed by ONNX Runtime (`ort`) and Hugging Face `tokenizers`.
pub struct OnnxEmbedder {
    model_name: String,
    dim: usize,
    config: OnnxEmbedderConfig,
    has_token_type_ids: bool,
    tokenizer: Tokenizer,
    session: Mutex<Session>,
}

impl OnnxEmbedder {
    /// Downloads (or loads from HF cache) the model and tokenizer specified in `config`.
    pub fn from_hf(config: OnnxEmbedderConfig) -> Result<Self, EmbedError> {
        let api = Api::new()?;
        let repo = api.model(config.model_id.clone());
        let model_path = repo.get(&config.model_file)?;
        let tokenizer_path = repo.get(&config.tokenizer_file)?;
        Self::from_files(&model_path, &tokenizer_path, config)
    }

    /// Loads an ONNX model and `tokenizer.json` from local filesystem paths.
    pub fn from_files(
        model_path: &Path,
        tokenizer_path: &Path,
        config: OnnxEmbedderConfig,
    ) -> Result<Self, EmbedError> {
        let mut tokenizer =
            Tokenizer::from_file(tokenizer_path).map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: config.max_tokens,
                ..Default::default()
            }))
            .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

        let env = ort::init().build()?;
        let mut session = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(config.intra_threads)?
            .commit_from_file(model_path)?;

        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|input| input.name() == "token_type_ids");

        // Probe output dimension using a minimal dummy input.
        let dummy_ids = Tensor::from_array(([1usize, 1usize], vec![0i64]))?;
        let dummy_mask = Tensor::from_array(([1usize, 1usize], vec![1i64]))?;
        let dim = {
            let outputs = if has_token_type_ids {
                let dummy_types = Tensor::from_array(([1usize, 1usize], vec![0i64]))?;
                session.run(ort::inputs![
                    "input_ids" => dummy_ids,
                    "attention_mask" => dummy_mask,
                    "token_type_ids" => dummy_types,
                ])?
            } else {
                session.run(ort::inputs![
                    "input_ids" => dummy_ids,
                    "attention_mask" => dummy_mask,
                ])?
            };
            let (shape, _) = outputs[0].try_extract_tensor::<f32>()?;
            if shape.len() != 3 {
                return Err(EmbedError::UnexpectedOutputShape(shape.to_vec()));
            }
            shape[2] as usize
        };

        Ok(Self {
            model_name: config.model_id.clone(),
            dim,
            config,
            has_token_type_ids,
            tokenizer,
            session: Mutex::new(session),
        })
    }

    /// Embeds `texts` and also returns token-length distribution statistics.
    pub fn embed_with_stats(
        &self,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, EmbedStats), EmbedError> {
        if texts.is_empty() {
            return Ok((Vec::new(), EmbedStats::default()));
        }

        // Tokenize all inputs in parallel without padding first so we get exact token lengths
        // for stats and length-sorted adaptive batching.
        let mut raw_encodings: Vec<(usize, Vec<u32>, Vec<u32>, Vec<u32>)> = texts
            .par_iter()
            .enumerate()
            .map(|(idx, text)| {
                let enc = self
                    .tokenizer
                    .encode(text.as_str(), true)
                    .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;
                Ok((
                    idx,
                    enc.get_ids().to_vec(),
                    enc.get_attention_mask().to_vec(),
                    enc.get_type_ids().to_vec(),
                ))
            })
            .collect::<Result<Vec<_>, EmbedError>>()?;

        // Sort by token length ascending.
        raw_encodings.sort_unstable_by_key(|(_, ids, _, _)| ids.len());

        let n = raw_encodings.len();
        let lengths: Vec<usize> = raw_encodings.iter().map(|(_, ids, _, _)| ids.len()).collect();
        let stats = EmbedStats {
            count: n,
            p50_tokens: lengths[n / 2],
            p95_tokens: lengths[((n as f64 * 0.95) as usize).min(n - 1)],
            max_tokens_seen: *lengths.last().unwrap_or(&0),
            truncated_count: lengths
                .iter()
                .filter(|&&len| len >= self.config.max_tokens)
                .count(),
        };

        let max_batch_size = self.config.batch_size.max(1);
        let max_batch_tokens = self.config.max_batch_tokens.max(self.config.max_tokens);

        let mut all_embeddings = vec![Vec::new(); n];
        let mut session = self.session.lock().expect("ONNX session mutex poisoned");

        let mut start = 0usize;
        while start < n {
            let mut end = start + 1;
            while end < n && (end - start) < max_batch_size {
                let next_seq_len = raw_encodings[end].1.len();
                let next_batch_len = end - start + 1;
                if next_batch_len * next_seq_len > max_batch_tokens {
                    break;
                }
                end += 1;
            }

            let slice = &raw_encodings[start..end];
            let batch_size = slice.len();
            let seq_len = slice.last().map(|(_, ids, _, _)| ids.len()).unwrap_or(0);
            let total = batch_size * seq_len;

            let mut input_ids = vec![0i64; total];
            let mut attention_mask = vec![0i64; total];
            let mut token_type_ids = vec![0i64; total];

            for (b, (_, ids, mask, types)) in slice.iter().enumerate() {
                let offset = b * seq_len;
                for (i, &id) in ids.iter().enumerate() {
                    input_ids[offset + i] = id as i64;
                }
                for (i, &m) in mask.iter().enumerate() {
                    attention_mask[offset + i] = m as i64;
                }
                for (i, &t) in types.iter().enumerate() {
                    token_type_ids[offset + i] = t as i64;
                }
            }

            let shape = [batch_size, seq_len];
            let ids_tensor = Tensor::from_array((shape, input_ids))?;
            let mask_tensor = Tensor::from_array((shape, attention_mask.clone()))?;

            let outputs = if self.has_token_type_ids {
                let types_tensor = Tensor::from_array((shape, token_type_ids))?;
                session.run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                    "token_type_ids" => types_tensor,
                ])?
            } else {
                session.run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                ])?
            };

            let (out_shape, hidden_states) = outputs[0].try_extract_tensor::<f32>()?;
            if out_shape.len() != 3 {
                return Err(EmbedError::UnexpectedOutputShape(out_shape.to_vec()));
            }

            let pooled = pool_and_normalize(
                hidden_states,
                &attention_mask,
                batch_size,
                seq_len,
                self.dim,
                self.config.pooling,
            );
            for ((orig_idx, _, _, _), vec) in slice.iter().zip(pooled) {
                all_embeddings[*orig_idx] = vec;
            }

            start = end;
        }

        Ok((all_embeddings, stats))
    }
}

impl Embedder for OnnxEmbedder {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn max_tokens(&self) -> usize {
        self.config.max_tokens
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let (vecs, _) = self.embed_with_stats(texts)?;
        Ok(vecs)
    }
}

fn pool_and_normalize(
    hidden_states: &[f32],
    attention_mask: &[i64],
    batch_size: usize,
    seq_len: usize,
    dim: usize,
    pooling: PoolingStrategy,
) -> Vec<Vec<f32>> {
    (0..batch_size)
        .into_par_iter()
        .map(|b| {
            let mut vec = vec![0.0f32; dim];
            let batch_offset = b * seq_len * dim;

            match pooling {
                PoolingStrategy::Cls => {
                    vec.copy_from_slice(&hidden_states[batch_offset..batch_offset + dim]);
                }
                PoolingStrategy::Mean => {
                    let mask_offset = b * seq_len;
                    let mut token_count = 0.0f32;
                    for s in 0..seq_len {
                        if attention_mask[mask_offset + s] > 0 {
                            token_count += 1.0;
                            let tok_offset = batch_offset + s * dim;
                            for d in 0..dim {
                                vec[d] += hidden_states[tok_offset + d];
                            }
                        }
                    }
                    if token_count > 0.0 {
                        for v in &mut vec {
                            *v /= token_count;
                        }
                    }
                }
            }

            l2_normalize(&mut vec);
            vec
        })
        .collect()
}

/// L2-normalizes a vector in place. Leaves a zero vector unchanged.
pub fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 {
        let inv_norm = norm_sq.sqrt().recip();
        for x in vec {
            *x *= inv_norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_produces_unit_norm_and_handles_zero() {
        let mut v = vec![3.0f32, 4.0f32];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        let mut zero = vec![0.0f32, 0.0f32];
        l2_normalize(&mut zero);
        assert_eq!(zero, vec![0.0, 0.0]);
    }

    #[test]
    fn pool_and_normalize_supports_cls_and_mean() {
        // batch=1, seq=2, dim=2
        let hidden = vec![1.0f32, 0.0, 0.0, 3.0];
        let mask = vec![1i64, 1];

        let cls = pool_and_normalize(&hidden, &mask, 1, 2, 2, PoolingStrategy::Cls);
        assert_eq!(cls.len(), 1);
        assert!((cls[0][0] - 1.0).abs() < 1e-6);
        assert!((cls[0][1] - 0.0).abs() < 1e-6);

        let mean = pool_and_normalize(&hidden, &mask, 1, 2, 2, PoolingStrategy::Mean);
        assert_eq!(mean.len(), 1);
        // Mean of [1, 0] and [0, 3] is [0.5, 1.5], normalized => [0.5/sqrt(2.5), 1.5/sqrt(2.5)]
        let denom = (0.5f32 * 0.5 + 1.5 * 1.5).sqrt();
        assert!((mean[0][0] - 0.5 / denom).abs() < 1e-6);
        assert!((mean[0][1] - 1.5 / denom).abs() < 1e-6);
    }
}
