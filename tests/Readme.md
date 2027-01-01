# Transformer Decoder Performance Benchmarks

This folder contains two benchmark implementations for evaluating the custom **Transformer Decoder** library against a standalone **PyTorch** implementation:

- `benchmark_transformer.py` — Python/PyTorch decoder benchmark.
- `main.cpp` — C++ benchmark that calls the public API of the custom LibTorch Transformer Decoder library.
- `CMakeLists.txt` — CMake project for building the C++ benchmark and fetching the Transformer Decoder dependency.
- `torch_embedding_smoke.cpp` — optional diagnostic program used to test basic LibTorch embedding execution independently of the custom Transformer.

The benchmarks cover forward inference, training, and autoregressive decoding with a KV cache. The C++ benchmark additionally exercises the library's public `generate()` method.

> **Important:** These programs are performance-test utilities, not model-quality evaluations. They use randomly generated token IDs and targets; they do not train or evaluate a language model on a real dataset.

---

## 1. Model configuration

Both benchmarks use the following default configuration to mirror the public `TransformerConfig` values:

| Parameter | CLI option | Default |
|---|---|---:|
| Vocabulary size | `--vocab-size` | 1,000 |
| Embedding dimension | `--embedding-dim` | 128 |
| Attention heads | `--heads` | 4 |
| Decoder blocks | `--layers` | 2 |
| FFN hidden dimension | `--ffn-dim` | 512 |
| Maximum context length | `--max-seq-len` | 1,024 |
| Dropout | `--dropout` | 0.0 |
| KV cache | `--disable-kv-cache` | Enabled by default |

The default benchmark workload is:

| Workload parameter | CLI option | Default |
|---|---|---:|
| Batch size | `--batch-size` | 8 |
| Forward/training sequence length | `--seq-len` | 128 |
| Decode prompt length | `--prompt-len` | 128 |
| New tokens | `--new-tokens` | 64 |
| Warmup calls | `--warmup` | 10 |
| Timed iterations | `--iterations` | 50 |

The model input is a tensor of token IDs with shape `[batch_size, sequence_length]`. The model's forward output has shape `[batch_size, sequence_length, vocabulary_size]`.

---

## 2. Python benchmark (PyTorch)

### Requirements

- Python 3.9 or later is recommended.
- PyTorch.
- A CUDA-enabled PyTorch build is required to benchmark an NVIDIA GPU.

Install PyTorch using the command recommended by the official selector for your operating system and CUDA environment:

<https://pytorch.org/get-started/locally/>

For a CPU-only installation, install the CPU build. To check the active installation:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Run the benchmark

Run these commands from the directory containing `benchmark_transformer.py`.

```powershell
# Automatically choose CUDA when available, otherwise CPU
python benchmark_transformer.py --device auto

# CPU only
python benchmark_transformer.py --device cpu --mode forward

# CUDA only (requires CUDA-enabled PyTorch)
python benchmark_transformer.py --device cuda --mode forward

# Run on CPU and CUDA when CUDA is available
python benchmark_transformer.py --device both --mode forward
```

If `--device both` is selected but the installed PyTorch build has no CUDA support, the script reports that CUDA is unavailable and runs the CPU test only.

### Benchmark modes

**Forward inference** — measures a forward pass without gradient tracking:

```powershell
python benchmark_transformer.py --device cpu --mode forward
```

**Training step** — measures forward propagation, cross-entropy loss, backward propagation, and an AdamW optimizer step:

```powershell
python benchmark_transformer.py --device cpu --mode train
```

**KV-cache decoding** — prefills the prompt, then generates tokens greedily while reusing cached keys and values:

```powershell
python benchmark_transformer.py --device cpu --mode decode --prompt-len 128 --new-tokens 64
```

The Python command-line benchmark exposes `forward`, `train`, and `decode` modes. The Python `Transformer` class also contains a `generate()` method, but the script does not currently expose a separate `generate` benchmark mode.

### Attention implementations

The Python benchmark supports two attention paths:

```powershell
# PyTorch scaled_dot_product_attention (default)
python benchmark_transformer.py --device cpu --attention sdpa --mode forward

# Explicit QK^T, causal mask, softmax, and attention-value multiplication
python benchmark_transformer.py --device cpu --attention manual --mode forward
```

`sdpa` delegates attention to `torch.nn.functional.scaled_dot_product_attention`. PyTorch selects an eligible implementation for the installed build and device. `manual` executes the attention operations explicitly. The C++ benchmark does not expose an equivalent attention-backend switch; it uses the attention implementation supplied by the custom Transformer Decoder library.

### Python command-line options

| Option | Description | Default |
|---|---|---:|
| `--device auto\|cpu\|cuda\|both` | Select execution device | `auto` |
| `--attention sdpa\|manual` | Python attention implementation | `sdpa` |
| `--mode forward\|train\|decode` | Benchmark workload | `forward` |
| `--vocab-size N` | Vocabulary size | `1000` |
| `--embedding-dim N` | Model width | `128` |
| `--heads N` | Number of attention heads | `4` |
| `--layers N` | Number of decoder blocks | `2` |
| `--ffn-dim N` | FFN hidden width | `512` |
| `--max-seq-len N` | Maximum supported context length | `1024` |
| `--dropout FLOAT` | Dropout probability | `0.0` |
| `--disable-kv-cache` | Disable the model's KV cache | Off |
| `--batch-size N` | Batch size | `8` |
| `--seq-len N` | Forward/training sequence length | `128` |
| `--prompt-len N` | Decode prompt length | `128` |
| `--new-tokens N` | Number of decode steps | `64` |
| `--warmup N` | Warmup calls | `10` |
| `--iterations N` | Timed calls | `50` |
| `--cpu-threads N` | Set PyTorch CPU intra-op threads | PyTorch default |

---

## 3. C++ benchmark (LibTorch + custom Transformer Decoder)

The C++ program benchmarks the public API of the custom library rather than reimplementing the Transformer in the benchmark executable. It uses the library's `TransformerConfig`, `Transformer` module, `forward()`, `reset_cache()`, and `generate()` interfaces.

### Requirements

- CMake 3.20 or later.
- A C++17 compiler.
- Git and network access for the first CMake configure, because the project retrieves the Transformer Decoder dependency using FetchContent.
- A LibTorch distribution compatible with the dependency and the installed CUDA runtime/driver if using CUDA.

On Windows, use the same LibTorch installation for configuration, compilation, and runtime DLL loading. The example below uses `D:/Library/libtorch`; replace it with your actual LibTorch path.

### Configure and build (Windows / PowerShell)

Run these commands from the C++ benchmark project directory (the directory containing `CMakeLists.txt` and `main.cpp`):

```powershell
cmake -S . -B build `
    -DCMAKE_PREFIX_PATH="D:/Library/libtorch" `
    -DTorch_DIR="D:/Library/libtorch/share/cmake/Torch"

cmake --build build --config Release
```

The executable is normally created at:

```text
build/Release/transformer_benchmark.exe
```

Use **Release** builds for performance measurements. Debug builds introduce substantial overhead and should not be compared with optimized Python or C++ runs.

### Run the benchmark

```powershell
# CPU and CUDA, when the LibTorch runtime reports CUDA available
.\build\Release\transformer_benchmark.exe --device both --mode forward

# CPU only
.\build\Release\transformer_benchmark.exe --device cpu --mode forward

# CUDA only
.\build\Release\transformer_benchmark.exe --device cuda --mode forward
```

### C++ benchmark modes

**Forward inference** — calls the library's `forward(tokens)` method:

```powershell
.\build\Release\transformer_benchmark.exe --device cpu --mode forward
```

**Training step** — measures forward propagation, cross-entropy loss, backward propagation, and an AdamW optimizer step:

```powershell
.\build\Release\transformer_benchmark.exe --device cpu --mode train
```

**KV-cache decoding** — resets the cache, processes the prompt, then repeatedly calls `forward(next_token, true)` to reuse cached keys and values:

```powershell
.\build\Release\transformer_benchmark.exe --device cpu --mode decode --prompt-len 128 --new-tokens 64
```

**Library generation** — measures the custom library's public `model->generate()` API. By default, temperature is zero (greedy decoding) and top-k filtering is disabled:

```powershell
.\build\Release\transformer_benchmark.exe --device cpu --mode generate --prompt-len 128 --new-tokens 64
```

To enable sampling and top-k filtering:

```powershell
.\build\Release\transformer_benchmark.exe --device cuda --mode generate `
    --prompt-len 128 --new-tokens 64 --temperature 0.8 --top-k 40
```

### C++ command-line options

| Option | Description | Default |
|---|---|---:|
| `--device auto\|cpu\|cuda\|both` | Select execution device | `auto` |
| `--mode forward\|train\|decode\|generate` | Benchmark workload | `forward` |
| `--vocab-size N` | Vocabulary size | `1000` |
| `--embedding-dim N` | Model width | `128` |
| `--heads N` | Number of attention heads | `4` |
| `--layers N` | Number of decoder blocks | `2` |
| `--ffn-dim N` | FFN hidden width | `512` |
| `--max-seq-len N` | Maximum supported context length | `1024` |
| `--dropout FLOAT` | Dropout probability | `0.0` |
| `--disable-kv-cache` | Disable KV cache in the config | Off |
| `--batch-size N` | Batch size | `8` |
| `--seq-len N` | Forward/training sequence length | `128` |
| `--prompt-len N` | Decode/generation prompt length | `128` |
| `--new-tokens N` | Number of decode/generation steps | `64` |
| `--temperature FLOAT` | Generation sampling temperature; `0` means greedy | `0.0` |
| `--top-k N` | Restrict generation sampling to top-k; `0` disables it | `0` |
| `--warmup N` | Warmup calls | `10` |
| `--iterations N` | Timed calls | `50` |
| `--cpu-threads N` | Set LibTorch CPU intra-op threads; `0` uses its default | `0` |

Show the executable's built-in help at any time:

```powershell
.\build\Release\transformer_benchmark.exe --help
```

### Optional LibTorch embedding smoke test

`torch_embedding_smoke.cpp` is a small diagnostic source used to verify that a plain `torch::nn::Embedding` runs on CPU and CUDA without involving the custom Transformer. If you have added it as a CMake executable target, run:

```powershell
.\build\Release\torch_embedding_smoke.exe cpu
.\build\Release\torch_embedding_smoke.exe cuda
.\build\Release\torch_embedding_smoke.exe both
```

The smoke test reports the LibTorch header version, CUDA availability, input/output shapes, and loaded Torch DLL paths on Windows. It is a diagnostic helper, not part of the performance measurements.

---

## 4. Understanding the output

Both benchmark programs report:

- **Mean latency:** arithmetic mean across timed calls.
- **Median latency:** median of the individual timed calls.
- **Throughput:** the script's token-count convention divided by mean latency.

The benchmark performs warmup calls before collecting timed samples. On CUDA, the scripts synchronize around timed work so that asynchronous GPU execution is included in the measured duration.

### Throughput convention

For forward inference and training, the reported token count per call is:

```text
batch_size * sequence_length
```

For decode/generate, the current scripts count both prompt and generated tokens:

```text
batch_size * (prompt_length + new_tokens)
```

Therefore, the displayed decode throughput is **total prompt-plus-generated tokens per second**, not generated tokens per second alone. To calculate generated-token throughput from a decode result, use:

```text
(batch_size * new_tokens) / (mean_latency_ms / 1000)
```

This end-to-end rate still includes prompt prefill time. To measure steady-state token generation separately, the benchmark would need to time only the incremental decode loop after prefill.

The Python benchmark reports peak allocated CUDA memory when running on CUDA. The C++ benchmark currently reports latency and throughput, but not peak CUDA memory.

---

## 5. Making a fair Python-versus-LibTorch comparison

Matching the configuration values is necessary, but it does not by itself guarantee that the two models perform identical computations.

### Match the workload

Use the same values for:

- Vocabulary size, embedding dimension, head count, decoder count, and FFN width.
- Batch size and sequence length for forward/training tests.
- Prompt length and generated-token count for decoding tests.
- Dropout, floating-point precision, and KV-cache behavior.
- Warmup count and timed iteration count.
- CPU thread count, where possible.

For example, run both with batch size 8, sequence length 128, 20 warmup calls, and 100 timed calls:

```powershell
# Python
python benchmark_transformer.py --device cpu --mode forward `
    --batch-size 8 --seq-len 128 --warmup 20 --iterations 100

# C++
.\build\Release\transformer_benchmark.exe --device cpu --mode forward `
    --batch-size 8 --seq-len 128 --warmup 20 --iterations 100
```

### Match the architecture

The Python script contains its own decoder implementation. In particular, its source defines post-LayerNorm blocks and a fused QKV projection. The C++ benchmark calls the implementation supplied by the custom Transformer Decoder library. Confirm that layer-normalization placement, Q/K/V projections, final normalization, positional encoding, activation, masking, and cache semantics are identical before interpreting the result as a direct implementation-language comparison.

The observed default parameter counts from the earlier runs were:

| Implementation | Parameters |
|---|---:|
| Python | 653,544 |
| C++ | 653,800 |

The difference is 256 parameters. This should be reconciled before a strict apples-to-apples comparison; a matching parameter count alone is not proof that the forward computation is identical.

### Match software builds

The previously observed local environments were:

| Runtime | Reported version/build | CUDA status |
|---|---|---|
| Python | PyTorch 2.13.0+cpu | Unavailable in that Python environment |
| C++ | LibTorch 2.12.0 | CUDA available |

Those results do not provide a CPU/GPU cross-framework comparison on matching software builds. The Python installation used for those tests was CPU-only, even though the machine had an NVIDIA GPU. Install a CUDA-enabled PyTorch build to benchmark its GPU path, then record the PyTorch, LibTorch, CUDA, driver, and compiler versions with the results.

### Repeat and report results

- Run each benchmark several times and compare medians as well as means.
- Keep the machine idle and use the same power mode for all runs.
- Use Release mode for C++.
- Keep thread counts consistent; CPU thread scheduling can materially change latency.
- Do not compare a Python SDPA run directly with a C++ implementation using a different attention algorithm and call it a language-only comparison.
- Treat small differences close to run-to-run variation as ties rather than definitive wins.

---

## 6. Previously observed benchmark results

The following values are included as a record of the test session, not as universal performance claims. Results depend on hardware, runtime versions, build flags, thread settings, and system load.

### Forward inference (CPU; batch 8, sequence 128)

| Implementation/run | Mean latency |
|---|---:|
| C++ LibTorch | 2.797 ms |
| Python PyTorch run 1 | 2.733 ms |
| Python PyTorch run 2 | 2.401 ms |
| Python PyTorch run 3 | 2.629 ms |

### Training (CPU; batch 8, sequence 128)

| Implementation | Mean latency |
|---|---:|
| Python PyTorch | 11.451 ms |
| C++ LibTorch | 12.886 ms |

### Cached decoding (CPU; batch 8, prompt 128, new tokens 64)

| Implementation | Mean latency |
|---|---:|
| C++ LibTorch | 30.141 ms |
| Python PyTorch | 32.029 ms |

The C++ `generate()` API was also measured at 39.101 ms, but this exercises a different public generation path from the custom cached-decode loop and should be treated as a separate measurement.

---

## 7. Troubleshooting

### Python says CUDA is unavailable

Check the active PyTorch build:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

A version suffix such as `+cpu` indicates a CPU-only package. Install a CUDA-enabled build using the official PyTorch installation selector.

### C++ says CUDA is unavailable

Check that the selected LibTorch distribution has CUDA support and that the NVIDIA driver/runtime requirements are satisfied. Verify that the executable loads DLLs from the intended LibTorch installation rather than from a different Torch directory on `PATH`.

### `tokens must be [batch, seq] with seq > 0`

This validation error originates from the custom Transformer's `forward()` input checks. Confirm that the benchmark creates a non-empty two-dimensional `torch::kLong` token tensor and that it remains alive until the deferred benchmark workload finishes.

### LibTorch reports `NYI` inside embedding or symbolic-shape code

Run the independent embedding smoke test first. If the smoke test passes on both CPU and CUDA, basic LibTorch embedding execution works; investigate the custom model path, its inputs, and the exact LibTorch build/runtime combination rather than assuming that CUDA itself is broken.

---

## 8. Project dependency

The C++ project retrieves the custom Transformer Decoder library through CMake FetchContent using the `v1.0.0` tag:

```cmake
FetchContent_Declare(
    TransformerDecoder
    GIT_REPOSITORY https://github.com/Jinoasbel/Transformer-Decoder.git
    GIT_TAG v1.0.0
)

FetchContent_MakeAvailable(TransformerDecoder)
```

The benchmark links against the exported target:

```cmake
target_link_libraries(transformer_benchmark PRIVATE
    TransformerDecoder::TransformerDecoder
)
```

For the library's public API and configuration details, see the project repository:

<https://github.com/Jinoasbel/Transformer-Decoder>

---

## License and attribution

The Python benchmark is a standalone test implementation intended for comparison with the custom C++ library. The C++ benchmark consumes the Transformer Decoder library as a CMake dependency. Refer to the library repository for its license and distribution terms.
