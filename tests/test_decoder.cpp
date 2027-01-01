#include <transformer.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <vector>

static int failures = 0;
static void check(bool ok, const char* name) {
    std::cout << (ok ? "PASS  " : "FAIL  ") << name << std::endl;
    failures += !ok;
}
static bool same(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes() && torch::allclose(a, b, 1e-4, 1e-4);
}
template <class F> static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static std::shared_ptr<TransformerConfig> small_config() {
    auto c = std::make_shared<TransformerConfig>();
    c->no_of_embeddings = 50;
    c->embedding_dim = 32;
    c->num_heads = 4;
    c->number_of_decoders = 3;
    c->ffnn_hidden_layer_dim = 64;
    c->maximum_expected_range = 64;
    return c;
}

static void run(torch::Device device) {
    const auto ints = torch::TensorOptions().dtype(torch::kLong).device(device);
    const auto floats = torch::TensorOptions().device(device);
    torch::manual_seed(0);
    Transformer model(small_config());
    model->to(device);
    model->eval();
    auto tokens = torch::randint(0, 50, {2, 10}, ints);

    {
        torch::NoGradGuard ng;
        auto full = model->forward(tokens);
        check(full.sizes() == torch::IntArrayRef({2, 10, 50}), "logits are [batch, seq, vocab]");

        auto changed = tokens.clone();
        changed.slice(1, 5).add_(1).remainder_(50);
        auto other = model->forward(changed);
        check(same(full.slice(1, 0, 5), other.slice(1, 0, 5)) && !same(full.select(1, 5), other.select(1, 5)),
              "causal: future tokens cannot affect earlier outputs");

        auto repeated = model->forward(torch::full({1, 6}, 7, ints));
        check(!same(repeated.select(1, 0), repeated.select(1, 4)), "position information changes the output");

        check(same(model->forward(tokens.slice(0, 1, 2)), full.slice(0, 1, 2)), "batched equals single");

        model->reset_cache();
        std::vector<torch::Tensor> steps;
        for (int64_t i = 0; i < 10; ++i) steps.push_back(model->forward(tokens.slice(1, i, i + 1), true));
        check(same(torch::cat(steps, 1), full), "KV cache, one token at a time, equals full pass");

        model->reset_cache();
        steps.clear();
        int64_t at = 0;
        for (int64_t n : {3, 1, 4, 2}) {
            steps.push_back(model->forward(tokens.slice(1, at, at + n), true));
            at += n;
        }
        check(same(torch::cat(steps, 1), full), "KV cache, in chunks, equals full pass");

        check(same(model->forward(tokens), full) && model->cached_length() == 10,
              "a pass without the cache neither reads nor changes it");

        model->reset_cache();
        check(model->cached_length() == 0 && same(model->forward(tokens.slice(0, 0, 1), true), full.slice(0, 0, 1)),
              "reset_cache starts a clean sequence (new batch size is fine)");
        model->reset_cache();
    }

    {   // compare our attention with LibTorch's own MultiheadAttention, using the same weights
        torch::NoGradGuard ng;
        auto config = small_config();
        Attention ours(config);
        torch::nn::MultiheadAttention ref(torch::nn::MultiheadAttentionOptions(32, 4));
        ours->to(device);
        ref->to(device);
        auto p = ours->named_parameters();
        auto r = ref->named_parameters();
        r["in_proj_weight"].copy_(torch::cat({p["wq.weight"], p["wk.weight"], p["wv.weight"]}));
        r["in_proj_bias"].copy_(torch::cat({p["wq.bias"], p["wk.bias"], p["wv.bias"]}));
        r["out_proj.weight"].copy_(p["wo.weight"]);
        r["out_proj.bias"].copy_(p["wo.bias"]);
        auto x = torch::randn({2, 9, 32}, floats);
        auto t = x.transpose(0, 1);  // the reference expects [seq, batch, dim]
        // additive mask: -inf above the diagonal, 0 elsewhere
        auto mask = torch::full({9, 9}, -std::numeric_limits<float>::infinity(), floats).triu(1);
        auto expected = std::get<0>(ref->forward(t, t, t, {}, true, mask)).transpose(0, 1);
        check(same(ours->forward(x), expected), "attention matches torch::nn::MultiheadAttention");
    }

    {
        model->train();
        auto logits = model->forward(tokens);
        torch::nn::functional::cross_entropy(logits.reshape({-1, 50}), torch::randint(0, 50, {20}, ints)).backward();
        bool all = true;
        for (auto& item : model->named_parameters()) {
            if (!item.value().grad().defined() || item.value().grad().abs().sum().item<double>() == 0.0) {
                std::cout << "      no gradient: " << item.key() << std::endl;
                all = false;
            }
        }
        check(all, "every parameter receives a gradient");
    }

    // can it actually learn?
    auto data = torch::tensor(std::vector<int64_t>{3, 14, 15, 9, 2, 6, 5, 35, 8, 9, 7, 9, 32, 38, 46, 26, 43, 38, 32, 7})
                    .unsqueeze(0)
                    .to(device);
    torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(3e-3));
    double loss_value = 0;
    model->train();
    for (int step = 0; step < 300; ++step) {
        optimizer.zero_grad();
        auto logits = model->forward(data.slice(1, 0, 19));
        auto loss = torch::nn::functional::cross_entropy(logits.reshape({-1, 50}), data.slice(1, 1).reshape({-1}));
        loss.backward();
        optimizer.step();
        loss_value = loss.item<double>();
    }
    std::cout << "      final training loss: " << loss_value << std::endl;
    check(loss_value < 0.05, "learns a 20 token sequence");

    auto prompt = data.slice(1, 0, 3);
    auto cached = model->generate(prompt, 17, 0.0);
    check(torch::equal(cached, data), "generate reproduces the learned sequence");
    check(model->is_training() && model->cached_length() == 0, "generate restores train mode and clears the cache");

    {
        auto config = small_config();
        config->use_kv_cache = false;
        Transformer uncached(config);
        Transformer twin(small_config());
        const auto file = (std::filesystem::temp_directory_path() / "decoder_test.pt").string();
        uncached->to(device);
        twin->to(device);
        torch::save(model, file);
        torch::load(uncached, file, device);
        torch::load(twin, file, device);
        std::filesystem::remove(file);
        check(torch::equal(uncached->generate(prompt, 17, 0.0), cached), "generate is the same without the KV cache");

        torch::NoGradGuard ng;
        model->eval();
        twin->eval();
        check(same(twin->forward(data), model->forward(data)), "save and load keep the weights");

        auto sampled = twin->generate(prompt, 10, 0.8, 5);
        check(sampled.size(1) == 13 && sampled.max().item<int64_t>() < 50, "sampling with temperature and top_k runs");

        twin->to(torch::kFloat64);
        check(twin->forward(data).dtype() == torch::kFloat64, "model->to() moves weights and positions");
    }

    auto bad = small_config();
    bad->num_heads = 5;
    check(throws([&] { Transformer m(bad); }), "invalid config is rejected");
    check(throws([&] { model->forward(torch::zeros({1, 65}, ints)); }), "over-long sequence is rejected");
}

static void run_safely(torch::Device device) {
    try {
        run(device);
    } catch (const std::exception& e) {
        std::cout << "FAIL  exception: " << e.what() << std::endl;
        ++failures;
    }
}

int main() {
    std::cout << "=== CPU ===" << std::endl;
    run_safely(torch::kCPU);

    if (torch::cuda::is_available()) {
        std::cout << "\n=== CUDA (" << static_cast<int>(torch::cuda::device_count()) << " GPU) ===" << std::endl;
        run_safely(torch::kCUDA);
    } else {
        std::cout << "\nCUDA not available: GPU checks skipped" << std::endl;
    }

    std::cout << (failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED") << std::endl;
    return failures ? 1 : 0;
}
