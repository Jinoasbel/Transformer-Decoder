#include <transformer.h>
#include <limits>
#include <string>

TransformerImpl::TransformerImpl(const std::shared_ptr<TransformerConfig>& config) {
    config->validate();
    config_ = *config;

    emb_model = register_module("embedding", Embedding(config));
    for (int64_t i = 0; i < config->number_of_decoders; ++i) {
        collection_of_decoders.push_back(register_module("decoder_" + std::to_string(i), Decoder(config)));
    }
    final_norm = register_module("final_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions({config->embedding_dim})));
    prediction_heads = register_module("heads", Heads(config));
    dropout = register_module("dropout", torch::nn::Dropout(config->dropout));
    // a buffer, so model->to(device) moves it along with the weights
    positional_table = register_buffer(
        "positional_table",
        PositionalEncoder::EncodePosition(config->maximum_expected_range, config->embedding_dim));
}

torch::Tensor TransformerImpl::forward(const torch::Tensor& tokens, bool use_cache) {
    TORCH_CHECK(tokens.dim() == 2 && tokens.size(1) > 0, "tokens must be [batch, seq] with seq > 0");

    const int64_t past = use_cache ? cached_length() : 0;
    const int64_t seq = tokens.size(1);
    TORCH_CHECK(past + seq <= config_.maximum_expected_range,
                "sequence of ", past + seq, " tokens exceeds maximum_expected_range");

    auto x = emb_model->forward(tokens) + positional_table.slice(0, past, past + seq);
    x = dropout->forward(x);
    for (auto& decoder : collection_of_decoders) {
        x = decoder->forward(x, use_cache);
    }
    return prediction_heads->forward(final_norm->forward(x));
}

torch::Tensor TransformerImpl::generate(const torch::Tensor& prompt, int64_t max_new_tokens,
                                        double temperature, int64_t top_k) {
    TORCH_CHECK(prompt.dim() == 2 && prompt.size(1) > 0, "prompt must be [batch, seq] with seq > 0");
    TORCH_CHECK(max_new_tokens >= 0, "max_new_tokens must be >= 0");
    TORCH_CHECK(prompt.size(1) + max_new_tokens - 1 <= config_.maximum_expected_range,
                "prompt + max_new_tokens does not fit in maximum_expected_range");

    torch::NoGradGuard no_grad;
    // restores train/eval mode and clears the cache, even if something throws
    struct Restore {
        TransformerImpl* model;
        bool was_training;
        ~Restore() {
            model->reset_cache();
            model->train(was_training);
        }
    } restore{this, is_training()};
    eval();
    reset_cache();

    auto tokens = prompt;
    auto input = prompt;
    for (int64_t step = 0; step < max_new_tokens; ++step) {
        auto logits = forward(input, config_.use_kv_cache).select(1, -1);  // [batch, vocab]

        torch::Tensor next;
        if (temperature <= 0.0) {
            next = logits.argmax(-1, /*keepdim=*/true);
        } else {
            logits = logits / temperature;
            if (top_k > 0 && top_k < logits.size(-1)) {
                auto kth = std::get<0>(logits.topk(top_k, -1)).slice(-1, top_k - 1, top_k);
                logits = logits.masked_fill(logits < kth, -std::numeric_limits<float>::infinity());
            }
            next = torch::multinomial(torch::softmax(logits, -1), 1);
        }

        tokens = torch::cat({tokens, next}, 1);
        input = config_.use_kv_cache ? next : tokens;
    }
    return tokens;
}

void TransformerImpl::reset_cache() {
    for (auto& decoder : collection_of_decoders) decoder->reset_cache();
}

int64_t TransformerImpl::cached_length() const {
    return collection_of_decoders.front()->cached_length();
}
