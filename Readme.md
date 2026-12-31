<h1 align="center">Transformer Decoder</h1>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-blue?logo=cplusplus">
  <img src="https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-ee4c2c?logo=pytorch">
  <img src="https://img.shields.io/badge/CMake-3.20%2B-064F8C?logo=cmake">
  <img src="https://img.shields.io/badge/CUDA-Supported-76B900?logo=nvidia">
  <img src="https://img.shields.io/badge/Windows-Supported-0078D4?logo=windows">
  <img src="https://img.shields.io/badge/Linux-Supported-FCC624?logo=linux">
  <img src="https://img.shields.io/badge/License-MIT-green">
</p>

A decoder-only (GPT-style) Transformer implemented in C++ using [LibTorch](https://pytorch.org/cppdocs/). The library provides the core components required to build, train, and run autoregressive language models without relying on Python at runtime.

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

## Requirements

| Dependency | Requirement |
|---|---|
| CMake | 3.20 or newer |
| C++ compiler | C++17 or newer |
| LibTorch | Compatible LibTorch distribution |
| Git | Required for FetchContent integration |
| CUDA | Optional, for GPU acceleration |

**Important:** The LibTorch distribution must be compatible with your compiler, operating system, and build configuration. On Windows, match the Debug/Release configuration with the LibTorch distribution.

**Compiling device must have a libtorch installed**

## Building the Library

Clone the repository:

```powershell
git clone <repository-url>
cd TRANSFORMER_DECODER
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

## Integrating Into Your Projects

The library supports multiple integration approaches depending on how you manage dependencies in your project.

### 1. Using an Installed CMake Package (Recommended)

This approach is suitable when you want to reuse the compiled library across multiple projects without including its source code in each project.

**Step 1 — Install the library**

```powershell
cmake --install build --config Release `
    --prefix D:/Library/transformer_decoder
```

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
        ├── include/
        └── src/
```

Your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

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

instead of manually downloading you can do

Your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyProject LANGUAGES CXX)

include(FetchContent)

FetchContent_Declare(
    TransformerDecoder
    GIT_REPOSITORY <transformer_decoder url>
    GIT_TAG <>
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

This approach requires configuring include directories, linker directories, and dependencies manually.

For most CMake projects, the previous three approaches are preferable.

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

### 5. Using the KV Cache

For custom autoregressive decoding loops, the library exposes KV-cache functionality.

Instead of repeatedly processing the complete sequence, previously computed attention keys and values can be reused.

```cpp
model->reset_cache();

auto logits = model->forward(new_tokens, true);
```

This is particularly useful when implementing custom generation strategies, streaming inference, or other decoding workflows.

### 6. Training and Fine-tuning

The model's forward pass returns logits as LibTorch tensors, allowing you to integrate it with LibTorch's autograd and optimization facilities.

A typical training workflow consists of:

1. Preparing tokenized training sequences.
2. Performing a forward pass.
3. Computing a suitable language-model loss.
4. Calculating gradients through backpropagation.
5. Updating model parameters using a LibTorch optimizer.

The library provides the Transformer architecture; dataset processing, tokenization, loss selection, and the training loop are responsibilities of the consuming application.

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

## Example Application

An example application is included to demonstrate how to initialize and use the Transformer Decoder.

Run:

```powershell
.\build\Release\decoder_example.exe
```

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
├── cmake/
│   └── TransformerDecoderConfig.cmake
│
└── CMakeLists.txt
```

## Limitations

The current implementation focuses on decoder-only Transformer architecture and autoregressive generation.

The following are not included:

- Tokenizer should be externally integrated
- Encoder-decoder cross-attention.
- Padding support for different-length prompts within the same batch.
- Pretrained model weights or pretrained checkpoints.

## License

This project is distributed under the MIT License.