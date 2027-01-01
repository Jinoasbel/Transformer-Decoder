<h1 align="center">Transformer Decoder</h1>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17%2B-blue?logo=cplusplus">
  <img src="https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-ee4c2c?logo=pytorch">
  <img src="https://img.shields.io/badge/CMake-3.20%2B-064F8C?logo=cmake">
  <img src="https://img.shields.io/badge/CUDA-Supported-76B900?logo=nvidia">
  <img src="https://img.shields.io/badge/Windows-Supported-0078D4?logo=windows">
  <img src="https://img.shields.io/badge/Linux-Supported-FCC624?logo=linux">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

A decoder-only (GPT-style) Transformer implemented in C++ using [LibTorch](https://pytorch.org/cppdocs/). The library provides the core components required to build, train, and run autoregressive language models without relying on Python at runtime.

## Contents

- [How the Model Works](#how-the-model-works)
- [Requirements](#requirements)
- [Building the Library](#building-the-library)
- [Integrating Into Your Projects](#integrating-into-your-projects)
- [Configuration](#configuration)
- [Using the Library](#using-the-library)
- [Performance](#performance)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Features

- **Decoder-only architecture:** GPT-style Transformer with pre-normalization and feed-forward blocks.
- **Multi-head causal attention:** Prevents tokens from attending to future positions.
- **KV caching:** Reuses previously computed keys and values during autoregressive generation.
- **Positional encoding:** Sinusoidal positional embeddings.
- **Text generation:** Supports greedy decoding, temperature sampling, and top-k sampling.
- **GPU acceleration:** Supports CUDA when available, with CPU fallback.
- **C++ integration:** Designed to be integrated into other CMake-based C++ projects.
- **Library formats:** Supports both static (`.lib`) and shared (`.dll`) builds on Windows.
- **CMake package support:** Can be installed and consumed through `find_package()`.
- **Training support:** Exposes the model through LibTorch's tensor and autograd infrastructure.

---

## How the Model Works

```text
token ids [batch, seq]
  -> token embedding + sinusoidal position -> dropout
  -> N decoder blocks:
        x = x + dropout(attention(LayerNorm(x)))
        x = x + dropout(feed_forward(LayerNorm(x)))     # Linear -> GELU -> Linear
  -> final LayerNorm -> linear head
  -> logits [batch, seq, vocabulary]
```

Attention is multi-head and causal: position `t` can only see positions `0..t`.

---

## Requirements

| Dependency | Requirement |
|---|---|
| CMake | 3.20 or newer |
| C++ compiler | C++17 or newer (LibTorch 2.16 needs C++20, which CMake selects automatically) |
| LibTorch | Compatible LibTorch distribution |
| Git | Required for FetchContent integration |
| CUDA | Optional, for GPU acceleration |

**Important:** The LibTorch distribution must be compatible with your compiler, operating system, and build configuration. On Windows, match the Debug/Release configuration with the LibTorch distribution.

**Compiling device must have a libtorch installed**

### CUDA

Any LibTorch build runs on the CPU. GPU execution needs a CUDA build of LibTorch and a matching NVIDIA driver and GPU.

- CUDA 13 builds of LibTorch (they ship files such as `cudart64_13.dll`) need NVIDIA driver 580 or newer and a Turing or newer GPU (GTX 16 series, RTX 20 series or later). Other CUDA versions have other requirements.
- Run `nvidia-smi` to see your GPU and driver version.
- Run the test executable. It prints `=== CUDA (n GPU) ===` before the GPU checks, or `CUDA not available: GPU checks skipped`.

---

## Building the Library

Clone the repository:

```powershell
git clone https://github.com/Jinoasbel/Transformer-Decoder.git
cd Transformer-Decoder
```

Configure the project:

```powershell
cmake -S . -B build `
    -DCMAKE_PREFIX_PATH=D:/Library/libtorch
```

Build:

```powershell
cmake --build build --config Release
```

By default, this produces a static library:

```text
build/
└── Release/
    ├── TRANSFORMER_DECODER.lib
    ├── decoder_tests.exe
    └── decoder_example.exe
```

### Building a Shared Library

To build a DLL instead:

```powershell
cmake -S . -B build-shared `
    -DCMAKE_PREFIX_PATH=D:/Library/libtorch `
    -DBUILD_SHARED_LIBS=ON
```

```powershell
cmake --build build-shared --config Release
```

This produces:

- `TRANSFORMER_DECODER.dll`
- `TRANSFORMER_DECODER.lib` (import library)

The import library is required when linking against the DLL on Windows.

---

### CMake Options

| Option | Default | Meaning |
|---|---|---|
| `CMAKE_PREFIX_PATH` | none | Where LibTorch (and an installed decoder) can be found. Separate several paths with `;` and quote the whole argument. |
| `BUILD_SHARED_LIBS` | `OFF` | `ON` builds a DLL / `.so` instead of a static library |
| `TRANSFORMER_DECODER_BUILD_APPS` | `ON` standalone, `OFF` when included in another project | Builds the tests and the example |
| `TRANSFORMER_DECODER_BUILD_BENCHMARKS` | `OFF` | Builds `bench_custom` (see [Performance](#performance)) |
| `CMAKE_BUILD_TYPE` | none | `Release` or `Debug` for single-configuration generators (Make, Ninja). With Visual Studio use `--config` instead. |

### Building on Linux

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -V
```

This produces `build/libTRANSFORMER_DECODER.a`, or `.so` with `-DBUILD_SHARED_LIBS=ON`.

---

## Integrating Into Your Projects

The library supports multiple integration approaches depending on how you manage dependencies in your project.

### Windows: Copy the DLLs Next to Your Program

A Windows program needs the LibTorch DLLs (and the decoder DLL, for a shared build) in its own folder. Add this to your `CMakeLists.txt` after `add_executable`, whichever approach below you use:

```cmake
if(MSVC)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET my_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${TORCH_DLLS}
            $<TARGET_FILE:TransformerDecoder::TransformerDecoder>
            $<TARGET_FILE_DIR:my_app>)
endif()
```

`TORCH_INSTALL_PREFIX` is set by `find_package(Torch)`. With `add_subdirectory()` or `FetchContent`, call it in your own `CMakeLists.txt`, otherwise the variable is empty there. If several executables share one output folder, copy the DLLs from a single custom target so that parallel builds do not collide.

### 1. Using an Installed CMake Package (Recommended)

This approach is suitable when you want to reuse the compiled library across multiple projects without including its source code in each project.

**Step 1 — Install the library**

```powershell
cmake --install build --config Release `
    --prefix D:/Library/transformer_decoder
```

To install the DLL version, run the same command on `build-shared`.

**Step 2 — Configure your project**

Example project structure:

```text
MyProject/
├── CMakeLists.txt
└── main.cpp
```

Your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

find_package(TransformerDecoder REQUIRED)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE
    TransformerDecoder::TransformerDecoder
)
```

**Step 3 — Configure and build**

```powershell
cmake -S . -B build `
    "-DCMAKE_PREFIX_PATH=D:/Library/libtorch;D:/Library/transformer_decoder"

cmake --build build --config Release
```

CMake automatically locates the installed package, its exported target, and its include directories.

### 2. Using add_subdirectory()

If you prefer to keep the library's source code inside your project, you can include it directly using CMake's `add_subdirectory()`.

Example structure:

```text
MyProject/
├── CMakeLists.txt
├── main.cpp
└── dependencies/
    └── TRANSFORMER_DECODER/
        ├── CMakeLists.txt
        ├── cmake/
        ├── include/
        └── src/
```

Your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

find_package(Torch REQUIRED)   # needed for the DLL copy step
add_subdirectory(dependencies/TRANSFORMER_DECODER)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE
    TransformerDecoder::TransformerDecoder
)
```

Configure using the LibTorch installation:

```powershell
cmake -S . -B build `
    -DCMAKE_PREFIX_PATH=D:/Library/libtorch

cmake --build build --config Release
```

The library is compiled as part of your project, so you do not need to install it separately.

### 3. Using FetchContent

Instead of downloading manually, you can let CMake fetch the repository.

Your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

find_package(Torch REQUIRED)   # needed for the DLL copy step
include(FetchContent)

FetchContent_Declare(
    TransformerDecoder
    GIT_REPOSITORY https://github.com/Jinoasbel/Transformer-Decoder.git
    GIT_TAG main        # pin a commit hash or release tag for repeatable builds
)

FetchContent_MakeAvailable(TransformerDecoder)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE
    TransformerDecoder::TransformerDecoder
)
```

Configure and build:

```powershell
cmake -S . -B build `
    -DCMAKE_PREFIX_PATH=D:/Library/libtorch

cmake --build build --config Release
```

CMake downloads the specified version of the repository and incorporates it into the build.

### 4. Linking a Prebuilt Library Manually

For projects that do not use the exported CMake package, you can also link the compiled library manually.

You will need:

- The compiled `.lib` file.
- The library's public header files.
- The LibTorch include directories and libraries.
- The appropriate DLL files when using a shared build.

- `transformer_decoder_export.h`, which CMake generates in the build folder (`cmake --install` places it with the other headers).
- For the static library only, the definition `TRANSFORMER_DECODER_STATIC_DEFINE`.

Example for the static library, with the headers (including the generated one) in `decoder/include` and the library in `decoder/lib`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

find_package(Torch REQUIRED)
add_executable(my_app main.cpp)

target_include_directories(my_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/decoder/include)
target_link_libraries(my_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/decoder/lib/${CMAKE_STATIC_LIBRARY_PREFIX}TRANSFORMER_DECODER${CMAKE_STATIC_LIBRARY_SUFFIX}
    ${TORCH_LIBRARIES})
target_compile_features(my_app PRIVATE cxx_std_17)
target_compile_definitions(my_app PRIVATE TRANSFORMER_DECODER_STATIC_DEFINE)
```

In the DLL copy step, remove the `$<TARGET_FILE:...>` line, and for a shared build copy `TRANSFORMER_DECODER.dll` yourself.

This approach requires configuring include directories, linker directories, and dependencies manually.

For most CMake projects, the previous three approaches are preferable.

---

## Configuration

All model settings live in `TransformerConfig` (`transformerConfig.h`).

| Field | Type | Default | Rules | What it controls |
|---|---|---|---|---|
| `no_of_embeddings` | `int64_t` | 1000 | > 0 | Vocabulary size. Token ids run from 0 to this value minus 1. |
| `embedding_dim` | `int64_t` | 128 | > 0, even, divisible by `num_heads` | Width of the model |
| `num_heads` | `int64_t` | 4 | > 0 | Attention heads per block. Each is `embedding_dim / num_heads` wide. |
| `number_of_decoders` | `int64_t` | 2 | > 0 | Number of stacked decoder blocks |
| `ffnn_hidden_layer_dim` | `int64_t` | 512 | > 0 | Hidden width of the feed-forward layer, commonly 4 x `embedding_dim` |
| `maximum_expected_range` | `int64_t` | 1024 | > 0 | Context window: longest sequence, including generated tokens |
| `dropout` | `double` | 0.0 | 0 <= value < 1 | Dropout rate, active only in `train()` mode |
| `use_kv_cache` | `bool` | `true` | none | Whether `generate()` uses the KV cache. It does not change `forward()`. |

### Setting Values

```cpp
auto config = std::make_shared<TransformerConfig>();
config->no_of_embeddings       = 8000;
config->embedding_dim          = 256;
config->num_heads              = 8;
config->number_of_decoders     = 6;
config->ffnn_hidden_layer_dim  = 1024;
config->maximum_expected_range = 512;
config->dropout                = 0.1;

Transformer model(config);   // calls config->validate()
```

- Set every value **before** creating the model. Changing the config object afterwards has no effect on that model.
- Any field you do not set keeps its default.
- Invalid settings make the constructor throw `c10::Error` (a `std::exception`) with a message naming the problem.

### Example Sizes

These are starting points, not tuned recommendations.

| Preset | Vocabulary | `embedding_dim` | Heads | Blocks | Feed-forward | Parameters | Weights (float32) |
|---|---|---|---|---|---|---|---|
| Default | 1,000 | 128 | 4 | 2 | 512 | 653,800 | about 2.6 MB |
| Character level | 128 | 128 | 4 | 4 | 512 | 826,240 | about 3.3 MB |
| Medium | 8,000 | 256 | 8 | 6 | 1024 | 8,843,072 | about 35 MB |
| Large | 32,000 | 512 | 8 | 8 | 2048 | 58,020,096 | about 232 MB |

Training needs several times the weight size, plus memory that grows with batch size and sequence length.

### Estimating Size and Memory

With `V` = vocabulary, `D` = `embedding_dim`, `N` = blocks and `H` = feed-forward width:

```text
parameters        = 2*V*D + V + 2*D + N * (4*D*D + 2*D*H + H + 9*D)
weight bytes      = 4 * parameters
KV cache bytes    = 8 * N * batch * D * cached_tokens
```

### Saving the Configuration With the Weights

`torch::save` stores the weights but **not** the configuration. Loading weights into a differently configured model does not always fail:

| Setting that differs from the saved model | Result of `torch::load` |
|---|---|
| `embedding_dim` | Throws |
| More decoder blocks than saved | Throws |
| Fewer decoder blocks than saved | **Loads silently**; the extra saved blocks are ignored |
| `num_heads` | **Loads silently**; the output is wrong |
| Vocabulary, feed-forward width, context window | **Loads silently**; saved tensor shapes replace the model's, so it no longer matches its config |

Always keep the two files together. The library has no config file format, so copy these two helpers into your project:

```cpp
#include <fstream>
#include <stdexcept>
#include <string>

void save_config(const TransformerConfig& c, const std::string& path) {
    std::ofstream out(path);
    out << "no_of_embeddings "       << c.no_of_embeddings       << '\n'
        << "embedding_dim "          << c.embedding_dim          << '\n'
        << "num_heads "              << c.num_heads              << '\n'
        << "number_of_decoders "     << c.number_of_decoders     << '\n'
        << "ffnn_hidden_layer_dim "  << c.ffnn_hidden_layer_dim  << '\n'
        << "maximum_expected_range " << c.maximum_expected_range << '\n'
        << "dropout "                << c.dropout                << '\n'
        << "use_kv_cache "           << c.use_kv_cache           << '\n';
    if (!out) throw std::runtime_error("cannot write " + path);
}

// Settings missing from the file keep their defaults.
std::shared_ptr<TransformerConfig> load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    auto c = std::make_shared<TransformerConfig>();
    std::string key;
    while (in >> key) {
        if      (key == "no_of_embeddings")       in >> c->no_of_embeddings;
        else if (key == "embedding_dim")          in >> c->embedding_dim;
        else if (key == "num_heads")              in >> c->num_heads;
        else if (key == "number_of_decoders")     in >> c->number_of_decoders;
        else if (key == "ffnn_hidden_layer_dim")  in >> c->ffnn_hidden_layer_dim;
        else if (key == "maximum_expected_range") in >> c->maximum_expected_range;
        else if (key == "dropout")                in >> c->dropout;
        else if (key == "use_kv_cache")           in >> c->use_kv_cache;
        else throw std::runtime_error("unknown setting: " + key);
        if (!in) throw std::runtime_error("bad value for " + key);
    }
    c->validate();
    return c;
}
```

The file is plain text, one `name value` pair per line, so you can edit it by hand:

```text
no_of_embeddings 8000
embedding_dim 256
num_heads 8
number_of_decoders 6
ffnn_hidden_layer_dim 1024
maximum_expected_range 512
dropout 0.1
use_kv_cache 1
```

Only `dropout` and `use_kv_cache` are safe to change after training.

---

## Using the Library

Once integrated, include the public Transformer header:

```cpp
#include <transformer.h>
```

### 1. Creating a Transformer Model

Create a configuration and initialize the model:

```cpp
auto config = std::make_shared<TransformerConfig>();

Transformer model(config);
```

The configuration controls the model architecture. Refer to `transformerConfig.h` for the available configuration parameters.

See [Configuration](#configuration) for every field, its default and its limits.

### 2. CPU and GPU Execution

The library supports both CPU and CUDA execution.

```cpp
torch::Device device(
    torch::cuda::is_available() ? torch::kCUDA : torch::kCPU
);

model->to(device);
```

Ensure that input tensors and the model are placed on the same device.

### 3. Forward Pass and Inference

Pass token IDs to the model to obtain vocabulary logits.

```cpp
auto tokens = /* your input tensor */;

auto logits = model->forward(tokens.to(device));
```

The output has the shape:

```text
[batch_size, sequence_length, vocabulary_size]
```

This interface can be used for inference or as part of a training pipeline.

Input rules:

- `tokens` has shape `[batch, seq]`, type `int64` (`int32` also works), with values from 0 to `no_of_embeddings - 1`.
- `seq` must not exceed `maximum_expected_range`.
- The tensor must be on the same device as the model.

`forward()` does not switch off dropout or gradient tracking by itself. For inference:

```cpp
model->eval();
torch::NoGradGuard no_grad;
auto logits = model->forward(tokens.to(device));
auto probabilities = torch::softmax(logits, -1);
```

### 4. Autoregressive Text Generation

Generate tokens from an input prompt:

```cpp
auto output = model->generate(
    prompt.to(device),
    50,     // Maximum new tokens
    0.8,    // Temperature
    40      // Top-k
);
```

The generation interface supports:

| Parameter | Description |
|---|---|
| Prompt | Input token tensor |
| Max tokens | Maximum number of tokens to generate |
| Temperature | Controls sampling randomness |
| Top-k | Restricts sampling to the highest-probability tokens |

The library provides greedy decoding, temperature sampling, and top-k sampling.

Behaviour of `generate(prompt, max_new_tokens, temperature = 1.0, top_k = 0)`:

- Returns `[batch, prompt_length + max_new_tokens]`, including the prompt.
- `temperature <= 0` means greedy decoding. `top_k = 0` turns top-k off.
- It does **not** stop at an end-of-sequence token. Cut the output yourself, or use the loop in the next section.
- It runs in evaluation mode without gradients, restores your previous mode and clears the KV cache.
- It throws if `prompt_length + max_new_tokens - 1` exceeds `maximum_expected_range`. There is no sliding window, so trim long prompts first:

  ```cpp
  prompt = prompt.slice(1, std::max<int64_t>(0, prompt.size(1) - keep));  // keep the last `keep` tokens
  ```

- All prompts in one batch must have the same length.
- Call `torch::manual_seed(n)` beforehand to repeat a sampled result.

### 5. Using the KV Cache

For custom autoregressive decoding loops, the library exposes KV-cache functionality.

Instead of repeatedly processing the complete sequence, previously computed attention keys and values can be reused.

```cpp
model->reset_cache();

auto logits = model->forward(new_tokens, true);
```

This is particularly useful when implementing custom generation strategies, streaming inference, or other decoding workflows.

Rules for the cache:

- Call `reset_cache()` before each new sequence.
- With `use_cache = true`, pass only the **new** tokens. Positions are tracked for you.
- Keep the batch size the same until the next reset.
- `cached_length()` returns the number of cached tokens. The total cannot exceed `maximum_expected_range`.
- One model object holds one cache, so do not share it between threads or interleave unrelated requests.

A complete greedy loop that stops at an end-of-sequence token:

```cpp
// prompt: [1, seq]. Stops at eos_id or after max_new tokens.
std::vector<int64_t> generate_until(Transformer& model, const torch::Tensor& prompt,
                                    int64_t eos_id, int64_t max_new) {
    torch::NoGradGuard no_grad;
    model->eval();
    model->reset_cache();

    std::vector<int64_t> produced;
    auto logits = model->forward(prompt, /*use_cache=*/true);
    for (int64_t i = 0; i < max_new; ++i) {
        auto next = logits.select(1, -1).argmax(-1, /*keepdim=*/true);  // [1, 1]
        const auto id = next.item<int64_t>();
        if (id == eos_id) break;
        produced.push_back(id);                   // stream the token to the user here
        if (i + 1 < max_new) logits = model->forward(next, true);
    }
    model->reset_cache();
    return produced;
}
```

This leaves the model in evaluation mode. Call `model->train()` if you continue training.

### 6. Training and Fine-tuning

The model's forward pass returns logits as LibTorch tensors, allowing you to integrate it with LibTorch's autograd and optimization facilities.

A typical training workflow consists of:

1. Preparing tokenized training sequences.
2. Performing a forward pass.
3. Computing a suitable language-model loss.
4. Calculating gradients through backpropagation.
5. Updating model parameters using a LibTorch optimizer.

The library provides the Transformer architecture; dataset processing, tokenization, loss selection, and the training loop are responsibilities of the consuming application.

A training loop with random batches, gradient clipping and checkpoints:

```cpp
// data: 1-D int64 tensor holding your whole tokenized corpus
void train(Transformer& model, const torch::Tensor& data, int64_t vocab,
           int64_t block, int64_t batch, int steps, torch::Device device) {
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-4));
    model->train();

    for (int step = 1; step <= steps; ++step) {
        // random windows; the target is the input shifted by one token
        auto starts = torch::randint(0, data.size(0) - block, {batch}, torch::kLong);
        std::vector<torch::Tensor> xs, ys;
        for (int64_t b = 0; b < batch; ++b) {
            const auto s = starts[b].item<int64_t>();
            xs.push_back(data.slice(0, s, s + block));
            ys.push_back(data.slice(0, s + 1, s + block + 1));
        }
        auto x = torch::stack(xs).to(device);
        auto y = torch::stack(ys).to(device);

        optimizer.zero_grad();
        auto logits = model->forward(x);                       // [batch, block, vocab]
        auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, vocab}), y.reshape({-1}));
        loss.backward();
        torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
        optimizer.step();

        if (step % 100 == 0) {
            std::cout << "step " << step << "  loss " << loss.item<double>() << std::endl;
            torch::save(model, "model.pt");                    // checkpoint
            torch::save(optimizer, "optimizer.pt");            // needed to resume training
        }
    }
}
```

To resume, create the model and optimizer the same way, then load both:

```cpp
model->to(device);
torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-4));
torch::load(model, "model.pt", device);
torch::load(optimizer, "optimizer.pt");
```

### 7. Batches With Different Lengths

For training, pad on the **right** and exclude the padded targets from the loss. Because attention is causal, right padding does not change the outputs before it.

```cpp
// x: [batch, seq], padded on the RIGHT with any valid token id
// y: [batch, seq], the next tokens, with -100 at every padded position
torch::Tensor padded_loss(Transformer& model, const torch::Tensor& x,
                          const torch::Tensor& y, int64_t vocab) {
    auto logits = model->forward(x);
    return torch::nn::functional::cross_entropy(
        logits.reshape({-1, vocab}), y.reshape({-1}),
        torch::nn::functional::CrossEntropyFuncOptions().ignore_index(-100));
}
```

Do not pad on the left: there is no padding mask, so the model would attend to the padding. For generation, run prompts of different lengths one at a time.

### 8. Saving and Loading a Model

Using the helpers from [Configuration](#saving-the-configuration-with-the-weights):

```cpp
// save
save_config(*config, "model.cfg");
torch::save(model, "model.pt");

// load, for example in another program
auto config = load_config("model.cfg");
Transformer model(config);
model->to(device);
torch::load(model, "model.pt", device);
model->eval();
```

### 9. Complete Example: Character-Level Model

This program includes a small tokenizer, trains on a short text and generates it back:

```cpp
#include <transformer.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>

int main() {
    torch::manual_seed(0);
    const std::string text = "hello world. hello transformer. hello decoder. ";

    // 1. Tokenizer: one id per distinct character
    std::map<char, int64_t> to_id;
    for (char ch : text) to_id[ch] = 0;
    std::vector<char> to_char;
    for (auto& [ch, id] : to_id) {
        id = static_cast<int64_t>(to_char.size());
        to_char.push_back(ch);
    }
    auto encode = [&](const std::string& s) {
        std::vector<int64_t> ids;
        for (char ch : s) ids.push_back(to_id.at(ch));  // throws on an unknown character
        return torch::tensor(ids);
    };

    // 2. Configuration
    auto config = std::make_shared<TransformerConfig>();
    config->no_of_embeddings = static_cast<int64_t>(to_char.size());
    config->embedding_dim = 64;
    config->num_heads = 4;
    config->number_of_decoders = 2;
    config->ffnn_hidden_layer_dim = 128;
    config->maximum_expected_range = 128;

    const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    Transformer model(config);
    model->to(device);

    // 3. Train: every position predicts the next character
    auto data = encode(text).to(device);
    auto inputs = data.slice(0, 0, -1).unsqueeze(0);
    auto targets = data.slice(0, 1);
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-3));
    model->train();
    for (int step = 0; step < 300; ++step) {
        optimizer.zero_grad();
        auto logits = model->forward(inputs);
        auto loss = torch::nn::functional::cross_entropy(logits.squeeze(0), targets);
        loss.backward();
        optimizer.step();
    }

    // 4. Generate and decode back to text
    auto prompt = encode("hello ").unsqueeze(0).to(device);
    auto output = model->generate(prompt, 40, /*temperature=*/0.0);
    auto ids = output[0].to(torch::kCPU);
    for (int64_t i = 0; i < ids.size(0); ++i) std::cout << to_char[ids[i].item<int64_t>()];
    std::cout << std::endl;
}
```

Expected output:

```text
hello world. hello transformer. hello decoder.
```

For real data, replace the tokenizer and use the training loop from section 6.

### 10. API Reference

| Call | Purpose |
|---|---|
| `Transformer model(config)` | Build a model from a `std::shared_ptr<TransformerConfig>` |
| `model->forward(tokens, use_cache = false)` | Logits `[batch, seq, vocabulary]` |
| `model->generate(prompt, max_new_tokens, temperature = 1.0, top_k = 0)` | Prompt plus generated tokens |
| `model->reset_cache()` | Empty the KV cache |
| `model->cached_length()` | Number of cached tokens |
| `model->train()` / `model->eval()` | Turn dropout on / off |
| `model->to(device)` | Move weights to CPU or GPU |
| `model->parameters()` / `named_parameters()` | Weights, for optimizers and inspection |
| `torch::save(model, file)` / `torch::load(model, file, device)` | Write / read weights |

The building blocks (`Embedding`, `Attention`, `Decoder`, `FeedForwardNeuralNetwork`, `Heads` and `PositionalEncoder::EncodePosition`) have their own headers if you want to assemble a different model.

---

## Performance

There are two sets of measurements, taken on **different machines** against **different PyTorch models**. Compare numbers within a set, never across sets.

PyTorch's Python API runs the same C++ kernels as LibTorch, so a well-matched comparison mostly shows which operations each model performs and what each call costs on top of them.

*lower = better performance*

| Compared against | Forward pass | Training step | Generation |
|---|---|---|---|
| PyTorch built-in transformer layers, no KV cache | This library 5% to 16% lower latency | This library 4% lower | This library 15% lower |
| Hand-written PyTorch decoder with KV cache | PyTorch 7.5% lower | PyTorch 11% lower | C++ 5.9% lower by mean, tied by median |

### This Library vs PyTorch's Built-in Transformer (No KV Cache)

The PyTorch model is `nn.TransformerEncoder` with `norm_first=True`, GELU and a causal mask, which is PyTorch's built-in form of a decoder-only model. `nn.TransformerDecoder` adds cross-attention, so it would be a different architecture.

Setup:

- Linux, 1 CPU core, no GPU. LibTorch and PyTorch 2.16.0, loading the same `libtorch_cpu` binary.
- Same weights in both models: 653,800 parameters each. With the same input, logits differ by at most 8.3e-07 and 16 greedy tokens are identical.
- Vocabulary 1,000, dimension 128, 4 heads, 2 blocks, feed-forward 512, batch 8, dropout 0, 1 thread.
- Three rounds, alternating which implementation ran first. 90 samples per forward and training figure, 30 per generation figure.

<p align="center">

<img src="docs/builtin_comparison.png">
<img src="docs/builtin_scaling.png">

</p>


Median latency in ms, with the interquartile range in brackets:

| Workload | This library (C++) | PyTorch built-in | This library's latency |
|---|---|---|---|
| Forward [8, 32] | 2.85 (2.82 to 2.88) | 3.19 (3.12 to 3.32) | 10.4% lower |
| Forward [8, 64] | 5.75 (5.72 to 5.80) | 6.48 (6.40 to 6.54) | 11.2% lower |
| Forward [8, 128] | 13.12 (12.84 to 13.31) | 15.34 (15.15 to 15.59) | 14.5% lower |
| Forward [8, 256] | 37.69 (36.63 to 38.87) | 45.05 (44.24 to 46.59) | 16.4% lower |
| Forward [8, 512] | 151.05 (147.13 to 154.03) | 158.48 (156.42 to 161.76) | 4.7% lower |
| Training step [8, 128] | 42.15 (40.80 to 43.25) | 43.94 (43.39 to 45.05) | 4.1% lower |
| Generate 64 tokens, no KV cache | 1,151.84 (1,132.74 to 1,160.49) | 1,348.92 (1,338.98 to 1,370.40) | 14.6% lower |

- With its KV cache, this library generates the same 64 tokens in 63.2 ms, about 18 times faster than without it.

- The cause of the differences was not profiled, and results on a multi-core CPU or a GPU may differ.

### This Library vs a Hand-Written PyTorch Decoder (With KV Cache)

Report dated 1 January 2027. The PyTorch model is built from low-level components with its own KV cache.

| Item | PyTorch (Python) | LibTorch (C++) |
|---|---|---|
| Framework version | 2.13.0+cpu | 2.12.0 |
| CUDA available | No | Yes |
| Parameters | 653,544 | 653,800 |
| Device for the CPU results | CPU | CPU |
| Batch size / sequence length | 8 / 128 | 8 / 128 |
| Warmup / measured iterations | 10 / 50 for most runs, 20 / 100 in one additional forward run | 10 / 50 |

Workload: vocabulary 1,000, dimension 128, 4 heads, 2 blocks, feed-forward 512, dropout 0.

<p align="center">
<img src="docs/reported_forward_training.png">
</p>

**Forward pass**, one [8, 128] batch (1,024 tokens):

| Implementation / run | Mean (ms) | Median (ms) |
|---|---|---|
| LibTorch C++ | 2.797 | 2.703 |
| PyTorch, run 1 | 2.733 | 2.651 |
| PyTorch, run 2 (SDPA) | 2.401 | 2.304 |
| PyTorch, run 3 | 2.629 | 2.615 |
| PyTorch, mean of three runs | 2.588 | not reported |

PyTorch's mean latency is about 7.5% lower. The three-run mean is used rather than the best single run.

**Training step** (forward, loss, backward, optimizer), [8, 128]:

| Implementation | Mean (ms) | Median (ms) | Throughput (tokens/s) |
|---|---|---|---|
| PyTorch | 11.451 | 11.387 | 89,421 |
| LibTorch C++ | 12.886 | 12.911 | 79,466 |

PyTorch's step is about 11.1% faster by mean latency (about 12.5% more throughput).

<p align="center">
<img src="docs/reported_decode.png">
</p>


**KV-cache decoding**, batch 8, prompt 128, 64 new tokens:

| Implementation | Mean (ms) | Median (ms) | Prompt + new tokens/s | New tokens/s |
|---|---|---|---|---|
| LibTorch C++ | 30.141 | 30.493 | 50,961 | 16,987 |
| PyTorch | 32.029 | 30.184 | 47,956 | 15,986 |

C++ is 5.9% lower by mean, while PyTorch is 0.309 ms (about 1.0%) lower by median, so treat this as a tie. Both tokens/s figures use the total time, which includes processing the prompt.

<p align="center">
<img src="docs/reported_attention.png">
</p>


**Attention paths**, forward pass:

| Implementation / path | Mean (ms) | Median (ms) |
|---|---|---|
| LibTorch C++ | 2.797 | 2.703 |
| PyTorch, manual attention | 3.166 | 3.188 |
| PyTorch, SDPA (run 2) | 2.401 | 2.304 |

The C++ model is faster than the manual-attention PyTorch run and slower than the SDPA run. The models are not fully matched, so neither is a definitive result.

**Built-in `generate()` (C++ only):** mean 39.101 ms, median 36.524 ms for a 128-token prompt and 64 new tokens. The report says this path ran on `cuda:0`, so do not compare it with the CPU figures. There is no Python equivalent.

**CUDA:** no comparison is available, because the Python installation was CPU-only.

**Limitations of this set:**

- Parameter counts differ by 256, the size of one LayerNorm at dimension 128. The likely cause is the final LayerNorm, but this should be confirmed by comparing parameter names.
- The architectures differ: this library uses pre-LayerNorm and separate Q/K/V projections, the Python model used post-LayerNorm and a fused QKV projection.
- Framework versions differ (2.12.0 and 2.13.0+cpu).
- SDPA may use optimized kernels, so manual attention is reported separately.
- One Python forward run used 20 / 100 iterations and is not part of the three-run mean.
- Inference mode and per-iteration work should be matched more strictly.

**Conclusion of the report:** on CPU, PyTorch leads in forward inference and training, cached decoding is close, and CUDA performance is undetermined. The custom C++ decoder is competitive for this small model. A firm claim needs matching architecture, parameter count, attention path, framework version and benchmark rules, with more iterations and reported variability.

### Running the Benchmarks

`benchmarks/bench_custom.cpp` times this library and writes the weights. `benchmarks/bench_builtin.py` loads them into PyTorch's built-in layers, checks that the outputs match, and runs the same workloads.

```powershell
cmake -S . -B build -DCMAKE_PREFIX_PATH=D:/Library/libtorch -DTRANSFORMER_DECODER_BUILD_BENCHMARKS=ON
cmake --build build --config Release
pip install torch matplotlib        # use the same version as your LibTorch

cd build\Release
.\bench_custom.exe cpu custom_1.csv weights.pt
python ..\..\benchmarks\bench_builtin.py cpu builtin_1.csv weights.pt
python ..\..\benchmarks\make_charts.py . charts "describe your machine"
```

Replace `cpu` with `cuda` in both commands for a GPU run. This needs a CUDA build of PyTorch as well. Both programs use one CPU thread; change `set_num_threads` in both to compare with more. Repeat with `_2`, `_3` file names for more rounds.

---

## Testing

The project includes a test executable that validates the decoder implementation.

Run the tests:

```powershell
.\build\Release\decoder_tests.exe
```

Alternatively, use CTest:

```powershell
ctest --test-dir build -C Release -V
```

The tests execute on CPU and additionally test CUDA when `torch::cuda::is_available()` returns true.

They check output shapes, causality, positional information, KV-cache equivalence with a full pass, attention against `torch::nn::MultiheadAttention`, gradient flow, learning a short sequence, generation, save/load, and rejection of invalid input.

## Example Application

An example application is included to demonstrate how to initialize and use the Transformer Decoder.

Run:

```powershell
.\build\Release\decoder_example.exe
```

---

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Could not find a package configuration file provided by "Torch"` | Set `CMAKE_PREFIX_PATH` to the LibTorch folder. |
| `Could not find a package configuration file provided by "TransformerDecoder"` | Run `cmake --install` and add the install folder to `CMAKE_PREFIX_PATH`. |
| Program reports a missing DLL | Copy the DLLs next to the executable (see the Windows DLL section). |
| Unresolved `__imp_` symbols when linking the static library manually | Define `TRANSFORMER_DECODER_STATIC_DEFINE`. |
| Cannot open `transformer_decoder_export.h` | Add the build folder (or installed include folder) to your include paths. |
| Crashes or link errors in only one configuration | Match Debug/Release between LibTorch, the decoder and your program. |
| `embedding_dim must be divisible by num_heads` | Change one of the two values. |
| `tokens must be [batch, seq] with seq > 0` | Add a batch dimension, for example `tokens.unsqueeze(0)`. |
| `index out of range in self` | A token id is negative or not below `no_of_embeddings`. |
| `sequence of N tokens exceeds maximum_expected_range` | Shorten the input, call `reset_cache()`, or use a larger context window. |
| `prompt + max_new_tokens does not fit in maximum_expected_range` | Lower `max_new_tokens` or trim the prompt. |
| `batch size changed: call reset_cache() first` | Reset the cache before switching batch size. |
| `Expected all tensors to be on the same device` | Move the inputs with `.to(device)`. |
| `No such serialized submodule` while loading | The config has more blocks than the saved model. Load the saved config. |

---

## Project Structure

```text
TRANSFORMER_DECODER/
│
├── include/
│   ├── transformer.h
│   ├── transformerConfig.h
│   └── ...
│
├── src/
│   ├── transformer.cpp
│   ├── embedding.cpp
│   ├── positionalEncoder.cpp
│   ├── decoder.cpp
│   ├── feedForwardNN.cpp
│   ├── attention.cpp
│   └── heads.cpp
│
├── tests/
│   └── test_decoder.cpp
│
├── examples/
│   └── main.cpp
│
├── benchmarks/
│   ├── bench_custom.cpp
│   ├── bench_builtin.py
│   ├── make_charts.py
│   ├── reported_results.csv
│   └── results/
│
├── docs/
│   ├── QKV.md
│   └── benchmarks/          (charts)
│
├── cmake/
│   └── TransformerDecoderConfig.cmake
│
└── CMakeLists.txt
```

## License

This project is distributed under the MIT License.