# Embedding & Indexing Baselines

## Embedder Baseline (Step 3)

- **Backend**: `OnnxEmbedder` (`ort` / ONNX Runtime + Hugging Face `tokenizers` + `rayon`)
- **Model**: `Xenova/bge-small-en-v1.5` (`onnx/model_quantized.onnx`, INT8 quantized)
- **Dimension**: `384`
- **Pooling**: `CLS` + L2 normalization
- **Max tokens**: `512` (truncated)
- **Batching**: `batch_size = 32`, length-sorted before batching to minimize padding

### Results

| Repository | Files (with chunks / total) | Chunks | Walk + Chunk | Model Load | Embed Time | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `../Ascii Minecraft` | 8 / 10 | 139 | 184.43ms | 7.50s (cold) | 15.83s | 8.8 chunks/s |
| `../AlgoMLN` | 190 / 205 | 3,434 | 822.28ms | 441.88ms (cached) | 316.48s | 10.9 chunks/s |

### Determinism & Normalization (`../AlgoMLN`)

- **Same-input repeatability** (`embed(&[text])` twice): `max_diff = 0.00e0`
- **Batch-vs-single difference** (INT8 dynamic quantization scaling across different batch shapes): `max_diff = 1.19e-2`
- **L2 norm**: `1.000000`
