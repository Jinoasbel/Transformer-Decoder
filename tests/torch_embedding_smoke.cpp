#include <torch/torch.h>
#include <torch/cuda.h>
#include <torch/version.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace {
void print_loaded_dll(const wchar_t* dll_name) {
#ifdef _WIN32
    const HMODULE module = GetModuleHandleW(dll_name);
    if (!module) {
        std::wcout << L"  " << dll_name << L": not loaded\n";
        return;
    }

    wchar_t path[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
    if (length > 0 && length < MAX_PATH) {
        std::wcout << L"  " << dll_name << L": " << path << L"\n";
    } else {
        std::wcout << L"  " << dll_name << L": loaded (path unavailable)\n";
    }
#else
    (void)dll_name;
#endif
}

void print_loaded_torch_dlls() {
#ifdef _WIN32
    std::cout << "  Loaded LibTorch DLLs:\n";
    print_loaded_dll(L"c10.dll");
    print_loaded_dll(L"torch_cpu.dll");
    print_loaded_dll(L"torch_cuda.dll");
    print_loaded_dll(L"torch.dll");
#endif
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string requested = argc > 1 ? argv[1] : "both";
        const bool cuda_available = torch::cuda::is_available();

        std::cout << "LibTorch header version: " << TORCH_VERSION << '\n';
        std::cout << "CUDA available         : " << (cuda_available ? "yes" : "no") << '\n';

        auto run = [](const torch::Device& device) {
            std::cout << "\nTesting nn::Embedding on " << device << " ...\n";

            torch::nn::Embedding embedding(/*num_embeddings=*/1000, /*embedding_dim=*/128);
            embedding->to(device);
            embedding->eval();

            auto indices = torch::randint(
                /*high=*/1000,
                /*size=*/{8, 128},
                torch::TensorOptions().dtype(torch::kLong).device(device)
            ).contiguous();

            torch::NoGradGuard no_grad;
            auto output = embedding->forward(indices);

            if (device.is_cuda()) {
                torch::cuda::synchronize(device.index());
            }

            std::cout << "  input device : " << indices.device() << '\n';
            std::cout << "  input dtype  : " << indices.dtype() << '\n';
            std::cout << "  input shape  : " << indices.sizes() << '\n';
            std::cout << "  output device: " << output.device() << '\n';
            std::cout << "  output shape : " << output.sizes() << '\n';
            std::cout << "  result       : PASS\n";
            print_loaded_torch_dlls();
        };

        if (requested == "cpu") {
            run(torch::Device(torch::kCPU));
        } else if (requested == "cuda") {
            if (!cuda_available) {
                std::cerr << "CUDA was requested, but this LibTorch runtime reports no CUDA device.\n";
                return EXIT_FAILURE;
            }
            run(torch::Device(torch::kCUDA));
        } else if (requested == "both") {
            run(torch::Device(torch::kCPU));
            if (cuda_available) {
                run(torch::Device(torch::kCUDA));
            } else {
                std::cout << "\nSkipping CUDA test: CUDA is unavailable in this LibTorch runtime.\n";
            }
        } else {
            std::cerr << "Usage: torch_embedding_smoke [cpu|cuda|both]\n";
            return EXIT_FAILURE;
        }

        return EXIT_SUCCESS;
    } catch (const c10::Error& error) {
        std::cerr << "LibTorch smoke-test failure:\n" << error.what() << '\n';
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Smoke-test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
