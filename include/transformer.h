#pragma once
#include <memory>
#include <vector>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <decoder.h>
#include <embedding.h>
#include <heads.h>
#include <positionalEncoder.h>
#include <transformerConfig.h>

// Decoder-only (GPT style) transformer.
// use train() / eval() to switch dropout on and off.
class TRANSFORMER_DECODER_EXPORT TransformerImpl : public torch::nn::Module {
private:
    TransformerConfig config_;
    Embedding emb_model{nullptr};
    std::vector<Decoder> collection_of_decoders;
    torch::nn::LayerNorm final_norm{nullptr};
    Heads prediction_heads{nullptr};
    torch::nn::Dropout dropout{nullptr};
    torch::Tensor positional_table;  // [maximum_expected_range, embedding_dim]

public:
    explicit TransformerImpl(const std::shared_ptr<TransformerConfig>& config);

    // tokens: [batch, seq] int64. Returns logits [batch, seq, vocab].
    // use_cache = false: stateless full pass (training, evaluation).
    // use_cache = true : tokens are only the NEW ones; positions continue from the cache.
    torch::Tensor forward(const torch::Tensor& tokens, bool use_cache = false);

    // Returns prompt + generated tokens. temperature <= 0 is greedy; top_k = 0 disables top-k.
    // All prompts in a batch must have the same length. Clears the KV cache.
    torch::Tensor generate(const torch::Tensor& prompt, int64_t max_new_tokens,
                           double temperature = 1.0, int64_t top_k = 0);

    void reset_cache();              // call before starting a new sequence
    int64_t cached_length() const;   // tokens currently held in the cache
};
TORCH_MODULE(Transformer);
