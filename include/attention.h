#pragma once
#include <memory>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <transformerConfig.h>

// Masked (causal) multi-head self-attention with an optional KV cache.
class TRANSFORMER_DECODER_EXPORT AttentionImpl : public torch::nn::Module {
private:
    torch::nn::Linear wq{nullptr}, wk{nullptr}, wv{nullptr}, wo{nullptr};
    torch::nn::Dropout dropout{nullptr};
    int64_t num_heads;
    int64_t head_dim;
    torch::Tensor k_cache, v_cache;  // [batch, heads, past, head_dim]

public:
    explicit AttentionImpl(const std::shared_ptr<TransformerConfig>& config);

    // x: [batch, seq, embedding_dim]. With use_cache, x holds only the NEW tokens.
    torch::Tensor forward(const torch::Tensor& x, bool use_cache = false);

    void reset_cache();
    int64_t cached_length() const;
};
TORCH_MODULE(Attention);
