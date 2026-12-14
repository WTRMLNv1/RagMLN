use std::path::Path;
use std::sync::Mutex;

use hf_hub::api::sync::Api;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use thiserror::Error;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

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

/// Configuration for [`OnnxEmbedder`].
#[derive(Debug, Clone)]
pub struct OnnxEmbedderConfig {
    pub model_id: String,
    pub model_file: String,
    pub tokenizer_file: String,
    pub max_tokens: usize,
    pub batch_size: usize,
    pub pooling: PoolingStrategy,
    pub intra_threads: usize,
}

impl Default for OnnxEmbedderConfig {
    fn default() -> Self {
        Self {
            model_id: "Xenova/bge-small-en-v1.5".to_string(),
            model_file: "onnx/model_quantized.onnx".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            max_tokens: 512,
            batch_size: 32,
            pooling: PoolingStrategy::Cls,
            intra_threads: rayon::current_num_threads().max(1),
        }
    }
}

struct TokenizedBatch {
    batch_size: usize,
    seq_len: usize,
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
    token_type_ids: Vec<i64>,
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

        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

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

    fn tokenize_batch(&self, batch: &[String]) -> Result<TokenizedBatch, EmbedError> {
        let encodings = self
            .tokenizer
            .encode_batch(batch.to_vec(), true)
            .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

        let batch_size = encodings.len();
        let seq_len = encodings.first().map(|e| e.len()).unwrap_or(0);
        let total = batch_size * seq_len;

        let mut input_ids = Vec::with_capacity(total);
        let mut attention_mask = Vec::with_capacity(total);
        let mut token_type_ids = Vec::with_capacity(total);

        for enc in &encodings {
            input_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
            token_type_ids.extend(enc.get_type_ids().iter().map(|&t| t as i64));
        }

        Ok(TokenizedBatch {
            batch_size,
            seq_len,
            input_ids,
            attention_mask,
            token_type_ids,
        })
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
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let batch_size = self.config.batch_size.max(1);

        // Sort indices by text length so batches pad to similar lengths instead of
        // padding short chunks to 512 tokens whenever one long chunk is present.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_unstable_by_key(|&i| texts[i].len());

        // Tokenize all length-sorted batches in parallel using rayon.
        let batches: Vec<(&[usize], TokenizedBatch)> = order
            .par_chunks(batch_size)
            .map(|idx_chunk| {
                let batch_texts: Vec<String> =
                    idx_chunk.iter().map(|&i| texts[i].clone()).collect();
                let tokenized = self.tokenize_batch(&batch_texts)?;
                Ok((idx_chunk, tokenized))
            })
            .collect::<Result<Vec<_>, EmbedError>>()?;

        let mut all_embeddings = vec![Vec::new(); texts.len()];
        let mut session = self.session.lock().expect("ONNX session mutex poisoned");

        for (idx_chunk, batch) in batches {
            let shape = [batch.batch_size, batch.seq_len];
            let ids_tensor = Tensor::from_array((shape, batch.input_ids))?;
            let mask_tensor = Tensor::from_array((shape, batch.attention_mask.clone()))?;

            let outputs = if self.has_token_type_ids {
                let types_tensor = Tensor::from_array((shape, batch.token_type_ids))?;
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
                &batch.attention_mask,
                batch.batch_size,
                batch.seq_len,
                self.dim,
                self.config.pooling,
            );
            for (&orig_idx, vec) in idx_chunk.iter().zip(pooled) {
                all_embeddings[orig_idx] = vec;
            }
        }

        Ok(all_embeddings)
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
