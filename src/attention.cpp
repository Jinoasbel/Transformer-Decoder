#include <attention.h>
#include <cmath>
#include <limits>

AttentionImpl::AttentionImpl(const std::shared_ptr<TransformerConfig>& config)
    : num_heads(config->num_heads), head_dim(config->embedding_dim / config->num_heads) {
    const auto dim = config->embedding_dim;
    wq = register_module("wq", torch::nn::Linear(dim, dim));
    wk = register_module("wk", torch::nn::Linear(dim, dim));
    wv = register_module("wv", torch::nn::Linear(dim, dim));
    wo = register_module("wo", torch::nn::Linear(dim, dim));
    dropout = register_module("dropout", torch::nn::Dropout(config->dropout));
}

torch::Tensor AttentionImpl::forward(const torch::Tensor& x, bool use_cache) {
    TORCH_CHECK(x.dim() == 3, "attention input must be [batch, seq, embedding_dim]");
    const int64_t batch = x.size(0), seq = x.size(1), dim = x.size(2);

    // [batch, seq, dim] -> [batch, heads, seq, head_dim]
    auto split = [&](const torch::Tensor& t) {
        return t.view({batch, seq, num_heads, head_dim}).transpose(1, 2);
    };
    auto query = split(wq->forward(x));
    auto key = split(wk->forward(x));
    auto value = split(wv->forward(x));

    if (use_cache) {
        if (k_cache.defined()) {
            TORCH_CHECK(k_cache.size(0) == batch, "batch size changed: call reset_cache() first");
            key = torch::cat({k_cache, key}, 2);
            value = torch::cat({v_cache, value}, 2);
        }
        k_cache = key;
        v_cache = value;
    }

    const int64_t total = key.size(2);  // past + new
    auto scores = torch::matmul(query, key.transpose(-2, -1)) /
                  std::sqrt(static_cast<double>(head_dim));

    // causal mask: new token i sits at position (total - seq + i) and may not look further
    auto future = torch::ones({seq, total}, torch::TensorOptions().dtype(torch::kBool).device(x.device()))
                      .triu(total - seq + 1);
    scores = scores.masked_fill(future, -std::numeric_limits<float>::infinity());

    auto weights = dropout->forward(torch::softmax(scores, -1));
    auto out = torch::matmul(weights, value).transpose(1, 2).contiguous().view({batch, seq, dim});
    return wo->forward(out);
}

void AttentionImpl::reset_cache() {
    k_cache = torch::Tensor();
    v_cache = torch::Tensor();
}

int64_t AttentionImpl::cached_length() const {
    return k_cache.defined() ? k_cache.size(2) : 0;
}
