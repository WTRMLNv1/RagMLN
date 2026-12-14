# Embedding & Indexing Baselines

## Embedder Baseline (Step 3)

- **Backend**: `OnnxEmbedder` (`ort` / ONNX Runtime + Hugging Face `tokenizers` + `rayon`)
- **Model**: `Xenova/bge-small-en-v1.5` (`onnx/model_quantized.onnx`, INT8 quantized)
- **Dimension**: `384`
- **Pooling**: `CLS` + L2 normalization
- **Max tokens**: `512` (default) vs `256` (experiment)
- **Batching**: `batch_size <= 32`, `max_batch_tokens = 4096`, length-sorted before batching
- **Threads**: `intra_threads = 4` (physical cores)

### Results

| Repository | Max Tokens | Chunks | Token Lengths (p50 / p95 / at cap) | Embed Time | Throughput | Peak RAM |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `../Ascii Minecraft` | 512 | 139 | — | 15.83s | 8.8 chunks/s | — |
| `../AlgoMLN` (threads=8, fixed batch=32) | 512 | 3,434 | — | 316.48s | 10.9 chunks/s | — |
| `../AlgoMLN` (threads=4, adaptive batch) | 512 | 3,434 | `p50=181`, `p95=512`, `550 (16.0%)` | 315.37s | 10.9 chunks/s | 447.9 MB |
| `../AlgoMLN` (threads=4, adaptive batch) | 256 | 3,434 | `p50=181`, `p95=256`, `1274 (37.1%)` | 189.15s | 18.2 chunks/s | 394.2 MB |

### Diagnostics (`../AlgoMLN`)

- **Warm single-query latency (20 runs)**:
  - `max_tokens=512`: `p50 = 10.31ms`, `p95 = 13.63ms`
  - `max_tokens=256`: `p50 = 8.31ms`, `p95 = 15.36ms`
- **Determinism & Normalization**:
  - Same-input repeatability (`embed(&[text])` twice): `max_diff = 0.00e0`
  - Batch-vs-single cosine similarity (INT8 dynamic quantization): `0.996984` (`max_tokens=512`), `0.997347` (`max_tokens=256`)
  - L2 norm: `1.000000`
- **Zero-chunk files (15 / 205)**:
  - 14 `lib.rs` / `mod.rs` re-export files (`algomln-plugin\src\lib.rs`, `data\src\indices\mod.rs`, `data\src\lib.rs`, `dhan-api\src\feed\mod.rs`, `dhan-api\src\lib.rs`, `mln-check\src\lib.rs`, `mln-exec\src\lib.rs`, `mln-ir\src\lib.rs`, `mln-lang\src\lib.rs`, `mln-plugin\src\lib.rs`, `mln-std\src\lib.rs`, `src\indicators\mod.rs`, `src\sim\mod.rs`, `viewer\src\lib.rs`)
  - 1 fuzz target (`fuzz\fuzz_targets\lexer.rs`, `fuzz_target!` macro invocation)

## Vector Store Baseline (Step 4)

- **Backend**: `FlatVectorStore` (contiguous `Vec<f32>` + dot product + top-$k$ min-heap)
- **5,000 × 384-dim top-10 search (release)**: **`2.30ms`**
