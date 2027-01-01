#include <transformer.h>
#include <torch/torch.h>
#include <torch/cuda.h>
#include <torch/version.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <cstdlib>
#include <memory>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string device = "auto";       // auto | cpu | cuda | both
    std::string mode = "forward";      // forward | train | decode | generate

    int64_t vocab_size = 1000;
    int64_t embedding_dim = 128;
    int64_t heads = 4;
    int64_t layers = 2;
    int64_t ffn_dim = 512;
    int64_t max_seq_len = 1024;
    double dropout = 0.0;
    bool disable_kv_cache = false;

    int64_t batch_size = 8;
    int64_t seq_len = 128;
    int64_t prompt_len = 128;
    int64_t new_tokens = 64;
    double temperature = 0.0;
    int64_t top_k = 0;
    int64_t warmup = 10;
    int64_t iterations = 50;
    int64_t cpu_threads = 0; // 0 = LibTorch default
};

struct BenchmarkResult {
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double tokens_per_second = 0.0;
};

void print_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " [options]\n\n"
        << "Options:\n"
        << "  --device auto|cpu|cuda|both   Device selection (default: auto)\n"
        << "  --mode forward|train|decode|generate  Workload (default: forward)\n"
        << "  --vocab-size N                Vocabulary size (default: 1000)\n"
        << "  --embedding-dim N             Model width (default: 128)\n"
        << "  --heads N                     Attention heads (default: 4)\n"
        << "  --layers N                    Decoder blocks (default: 2)\n"
        << "  --ffn-dim N                   FFN hidden width (default: 512)\n"
        << "  --max-seq-len N               Context length (default: 1024)\n"
        << "  --dropout FLOAT               Dropout probability (default: 0.0)\n"
        << "  --disable-kv-cache            Set config.use_kv_cache=false\n"
        << "  --batch-size N                Batch size (default: 8)\n"
        << "  --seq-len N                   Forward/train sequence length (default: 128)\n"
        << "  --prompt-len N                Decode prompt length (default: 128)\n"
        << "  --new-tokens N                Decode/generation steps (default: 64)\n"
        << "  --temperature FLOAT           generate sampling temperature (default: 0 = greedy)\n"
        << "  --top-k N                     generate top-k sampling (default: 0 = disabled)\n"
        << "  --warmup N                    Warmup iterations (default: 10)\n"
        << "  --iterations N                Timed iterations (default: 50)\n"
        << "  --cpu-threads N               CPU intra-op threads (default: LibTorch setting)\n"
        << "  --help                        Show this help\n\n"
        << "Examples:\n"
        << "  " << executable << " --device both --mode forward\n"
        << "  " << executable << " --device cuda --mode train\n"
        << "  " << executable << " --device cuda --mode decode --prompt-len 128 --new-tokens 64\n"
        << "  " << executable << " --device cuda --mode generate --prompt-len 128 --new-tokens 64\n";
}

int64_t parse_int64(const std::string& flag, const std::string& value) {
    try {
        std::size_t parsed = 0;
        const long long result = std::stoll(value, &parsed);
        if (parsed != value.size()) {
            throw std::invalid_argument("extra characters");
        }
        return static_cast<int64_t>(result);
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid integer for " + flag + ": " + value);
    }
}

double parse_double(const std::string& flag, const std::string& value) {
    try {
        std::size_t parsed = 0;
        const double result = std::stod(value, &parsed);
        if (parsed != value.size()) {
            throw std::invalid_argument("extra characters");
        }
        return result;
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid number for " + flag + ": " + value);
    }
}

Options parse_arguments(int argc, char** argv) {
    Options options;

    auto next_value = [&](int& index, const std::string& flag) -> std::string {
        if (index + 1 >= argc) {
            throw std::runtime_error("Missing value after " + flag);
        }
        return argv[++index];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (arg == "--disable-kv-cache") {
            options.disable_kv_cache = true;
        } else if (arg == "--device") {
            options.device = next_value(i, arg);
        } else if (arg == "--mode") {
            options.mode = next_value(i, arg);
        } else if (arg == "--vocab-size") {
            options.vocab_size = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--embedding-dim") {
            options.embedding_dim = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--heads") {
            options.heads = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--layers") {
            options.layers = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--ffn-dim") {
            options.ffn_dim = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--max-seq-len") {
            options.max_seq_len = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--dropout") {
            options.dropout = parse_double(arg, next_value(i, arg));
        } else if (arg == "--batch-size") {
            options.batch_size = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--seq-len") {
            options.seq_len = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--prompt-len") {
            options.prompt_len = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--new-tokens") {
            options.new_tokens = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--temperature") {
            options.temperature = parse_double(arg, next_value(i, arg));
        } else if (arg == "--top-k") {
            options.top_k = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--warmup") {
            options.warmup = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--iterations") {
            options.iterations = parse_int64(arg, next_value(i, arg));
        } else if (arg == "--cpu-threads") {
            options.cpu_threads = parse_int64(arg, next_value(i, arg));
        } else {
            throw std::runtime_error("Unknown option: " + arg + " (use --help)");
        }
    }

    return options;
}

void validate_options(const Options& options) {
    if (options.device != "auto" && options.device != "cpu" &&
        options.device != "cuda" && options.device != "both") {
        throw std::runtime_error("--device must be auto, cpu, cuda, or both");
    }
    if (options.mode != "forward" && options.mode != "train" &&
        options.mode != "decode" && options.mode != "generate") {
        throw std::runtime_error("--mode must be forward, train, decode, or generate");
    }
    if (options.batch_size <= 0 || options.seq_len <= 0 || options.prompt_len <= 0) {
        throw std::runtime_error("batch-size, seq-len, and prompt-len must be > 0");
    }
    if (options.new_tokens < 0 || options.warmup < 0 || options.iterations <= 0) {
        throw std::runtime_error("new-tokens and warmup must be >= 0; iterations must be > 0");
    }
    if (options.temperature < 0.0 || options.top_k < 0) {
        throw std::runtime_error("temperature and top-k must be >= 0");
    }
    if (options.cpu_threads < 0) {
        throw std::runtime_error("cpu-threads must be >= 0");
    }
    if (options.mode == "decode" && options.disable_kv_cache) {
        throw std::runtime_error("decode mode requires KV caching; remove --disable-kv-cache");
    }
}

void synchronize_if_cuda(const torch::Device& device) {
    if (device.is_cuda()) {
        torch::cuda::synchronize(device.index());
    }
}

int64_t count_parameters(const Transformer& model) {
    int64_t count = 0;
    for (const auto& parameter : model->parameters()) {
        count += parameter.numel();
    }
    return count;
}

BenchmarkResult benchmark_callable(
    const std::function<void()>& workload,
    const torch::Device& device,
    int64_t warmup,
    int64_t iterations,
    int64_t tokens_per_call) {

    for (int64_t i = 0; i < warmup; ++i) {
        workload();
    }
    synchronize_if_cuda(device);

    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(iterations));

    for (int64_t i = 0; i < iterations; ++i) {
        synchronize_if_cuda(device);
        const auto start = std::chrono::steady_clock::now();
        workload();
        synchronize_if_cuda(device);
        const auto stop = std::chrono::steady_clock::now();

        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        samples_ms.push_back(elapsed.count());
    }

    const double mean_ms =
        std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) /
        static_cast<double>(samples_ms.size());

    std::sort(samples_ms.begin(), samples_ms.end());
    double median_ms = 0.0;
    const std::size_t middle = samples_ms.size() / 2;
    if (samples_ms.size() % 2 == 0) {
        median_ms = (samples_ms[middle - 1] + samples_ms[middle]) / 2.0;
    } else {
        median_ms = samples_ms[middle];
    }

    BenchmarkResult result;
    result.mean_ms = mean_ms;
    result.median_ms = median_ms;
    result.tokens_per_second =
        static_cast<double>(tokens_per_call) / (mean_ms / 1000.0);
    return result;
}

std::shared_ptr<TransformerConfig> make_config(const Options& options) {
    auto config = std::make_shared<TransformerConfig>();
    config->no_of_embeddings = options.vocab_size;
    config->embedding_dim = options.embedding_dim;
    config->num_heads = options.heads;
    config->number_of_decoders = options.layers;
    config->ffnn_hidden_layer_dim = options.ffn_dim;
    config->maximum_expected_range = options.max_seq_len;
    config->dropout = options.dropout;
    config->use_kv_cache = !options.disable_kv_cache;
    config->validate();
    return config;
}

void run_on_device(const Options& options, const torch::Device& device) {
    auto config = make_config(options);

    // Each device gets a separately initialized model with a reproducible seed.
    torch::manual_seed(1234);
    if (device.is_cuda()) {
        torch::cuda::manual_seed_all(1234);
    }

    Transformer model(config);
    model->to(device);

    std::cout << "\n============================================================\n";
    std::cout << "Device       : " << device << "\n";
    std::cout << "Mode         : " << options.mode << "\n";
    std::cout << "Parameters   : " << count_parameters(model) << "\n";
    std::cout << "Config       : vocab=" << config->no_of_embeddings
              << ", dim=" << config->embedding_dim
              << ", heads=" << config->num_heads
              << ", layers=" << config->number_of_decoders
              << ", ffn=" << config->ffnn_hidden_layer_dim
              << ", max_seq=" << config->maximum_expected_range
              << ", dropout=" << config->dropout
              << ", kv_cache=" << (config->use_kv_cache ? "on" : "off") << "\n";
    std::cout << "Timing       : warmup=" << options.warmup
              << ", iterations=" << options.iterations << "\n";

    const auto token_options = torch::TensorOptions()
        .dtype(torch::kLong)
        .device(device);

    std::function<void()> workload;
    int64_t tokens_per_call = 0;
    std::string workload_description;

    if (options.mode == "forward") {
        if (options.seq_len > config->maximum_expected_range) {
            throw std::runtime_error("seq-len exceeds max-seq-len");
        }

        const auto tokens = torch::randint(
            config->no_of_embeddings,
            {options.batch_size, options.seq_len},
            token_options);

        // Capture tensors by value: this workload is executed after this branch
        // exits, so capturing the branch-local Tensor by reference would dangle.
        model->eval();
        std::cout << "Input tensor : shape=" << tokens.sizes()
                  << ", dtype=" << tokens.dtype()
                  << ", device=" << tokens.device() << "\n";
        workload = [&, tokens]() {
            model->reset_cache();
            const auto logits = model->forward(tokens);
            (void)logits;
        };
        tokens_per_call = options.batch_size * options.seq_len;
        workload_description = "forward inference";

    } else if (options.mode == "train") {
        if (options.seq_len > config->maximum_expected_range) {
            throw std::runtime_error("seq-len exceeds max-seq-len");
        }

        const auto tokens = torch::randint(
            config->no_of_embeddings,
            {options.batch_size, options.seq_len},
            token_options);
        const auto targets = torch::randint(
            config->no_of_embeddings,
            {options.batch_size, options.seq_len},
            token_options);

        model->train();
        // Keep the optimizer alive for all warmup and timed iterations.
        // The tensors are also captured by value to preserve their storage.
        auto optimizer = std::make_shared<torch::optim::AdamW>(
            model->parameters(),
            torch::optim::AdamWOptions(1e-4));

        std::cout << "Input tensor : shape=" << tokens.sizes()
                  << ", dtype=" << tokens.dtype()
                  << ", device=" << tokens.device() << "\n";
        workload = [&, tokens, targets, optimizer]() {
            optimizer->zero_grad();
            const auto logits = model->forward(tokens);
            const auto loss = torch::nn::functional::cross_entropy(
                logits.reshape({-1, config->no_of_embeddings}),
                targets.reshape({-1}));
            loss.backward();
            optimizer->step();
        };
        tokens_per_call = options.batch_size * options.seq_len;
        workload_description = "training step (forward + loss + backward + optimizer)";

    } else if (options.mode == "decode") {
        if (options.prompt_len + options.new_tokens > config->maximum_expected_range) {
            throw std::runtime_error("prompt-len + new-tokens exceeds max-seq-len");
        }

        const auto prompt = torch::randint(
            config->no_of_embeddings,
            {options.batch_size, options.prompt_len},
            token_options);

        model->eval();
        std::cout << "Prompt tensor: shape=" << prompt.sizes()
                  << ", dtype=" << prompt.dtype()
                  << ", device=" << prompt.device() << "\n";
        workload = [&, prompt]() {
            model->reset_cache();
            auto logits = model->forward(prompt, /*use_cache=*/true);

            for (int64_t step = 0; step < options.new_tokens; ++step) {
                // Greedy token selection, matching the Python benchmark.
                const auto next_token = logits.select(1, -1).argmax(-1).unsqueeze(1);
                logits = model->forward(next_token, /*use_cache=*/true);
            }

            model->reset_cache();
        };
        tokens_per_call = options.batch_size * (options.prompt_len + options.new_tokens);
        workload_description = "cached decode (" + std::to_string(options.prompt_len) +
            " prompt + " + std::to_string(options.new_tokens) + " generated)";

    } else { // generate: exercise the library's public generate() method
        if (options.prompt_len > config->maximum_expected_range ||
            options.prompt_len + std::max<int64_t>(0, options.new_tokens - 1) > config->maximum_expected_range) {
            throw std::runtime_error("prompt-len + new-tokens does not fit in max-seq-len");
        }

        const auto prompt = torch::randint(
            config->no_of_embeddings,
            {options.batch_size, options.prompt_len},
            token_options);

        model->eval();
        std::cout << "Prompt tensor: shape=" << prompt.sizes()
                  << ", dtype=" << prompt.dtype()
                  << ", device=" << prompt.device() << "\n";
        workload = [&, prompt]() {
            const auto generated = model->generate(
                prompt,
                options.new_tokens,
                options.temperature,
                options.top_k);
            (void)generated;
        };
        tokens_per_call = options.batch_size * (options.prompt_len + options.new_tokens);
        workload_description = "model.generate() (" + std::to_string(options.prompt_len) +
            " prompt + " + std::to_string(options.new_tokens) + " generated, temperature=" +
            std::to_string(options.temperature) + ", top_k=" + std::to_string(options.top_k) + ")";
    }

    BenchmarkResult result;
    if (options.mode == "train") {
        // Keep autograd enabled for the complete training benchmark.
        result = benchmark_callable(
            workload, device, options.warmup, options.iterations, tokens_per_call);
    } else {
        // Inference and decode should not construct an autograd graph.
        torch::NoGradGuard no_grad;
        result = benchmark_callable(
            workload, device, options.warmup, options.iterations, tokens_per_call);
    }

    std::cout << "\n[" << (device.is_cuda() ? "CUDA" : "CPU") << "] "
              << workload_description << "\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Mean latency : " << result.mean_ms << " ms\n";
    std::cout << "  Median       : " << result.median_ms << " ms\n";
    std::cout << "  Throughput   : " << std::setprecision(0)
              << result.tokens_per_second
              << " tokens/s (batch tokens / measured call)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_arguments(argc, argv);
        validate_options(options);

        if (options.cpu_threads > 0) {
            torch::set_num_threads(static_cast<int>(options.cpu_threads));
        }

        const bool cuda_available = torch::cuda::is_available();

        std::cout << "Transformer Decoder C++ benchmark\n";
        std::cout << "LibTorch headers : " << TORCH_VERSION << "\n";
        std::cout << "LibTorch CUDA available: " << (cuda_available ? "yes" : "no") << "\n";
        std::cout << "Requested device       : " << options.device << "\n";

        std::vector<torch::Device> devices;
        if (options.device == "auto") {
            devices.emplace_back(cuda_available ? torch::kCUDA : torch::kCPU);
        } else if (options.device == "cpu") {
            devices.emplace_back(torch::kCPU);
        } else if (options.device == "cuda") {
            if (!cuda_available) {
                throw std::runtime_error("--device cuda requested, but this LibTorch build/runtime has no CUDA device");
            }
            devices.emplace_back(torch::kCUDA);
        } else { // both
            devices.emplace_back(torch::kCPU);
            if (cuda_available) {
                devices.emplace_back(torch::kCUDA);
            } else {
                std::cout << "CUDA unavailable; running the CPU benchmark only.\n";
            }
        }

        for (const auto& device : devices) {
            run_on_device(options, device);
        }

        return EXIT_SUCCESS;
    } catch (const c10::Error& error) {
        std::cerr << "LibTorch error: " << error.what() << '\n';
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
