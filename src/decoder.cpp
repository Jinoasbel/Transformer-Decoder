#include <decoder.h>

DecoderImpl::DecoderImpl(const std::shared_ptr<TransformerConfig>& config) {
    attention_block = register_module("attention", Attention(config));
    ffnn = register_module("ffnn", FeedForwardNeuralNetwork(config));
    norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({config->embedding_dim})));
    norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({config->embedding_dim})));
    dropout = register_module("dropout", torch::nn::Dropout(config->dropout));
}

torch::Tensor DecoderImpl::forward(const torch::Tensor& input_tensor, bool use_cache) {
    auto x = input_tensor + dropout->forward(attention_block->forward(norm1->forward(input_tensor), use_cache));
    return x + dropout->forward(ffnn->forward(norm2->forward(x)));
}

void DecoderImpl::reset_cache() { attention_block->reset_cache(); }

int64_t DecoderImpl::cached_length() const { return attention_block->cached_length(); }
