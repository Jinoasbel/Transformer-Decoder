#pragma once
#include <memory>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <attention.h>
#include <feedForwardNN.h>
#include <transformerConfig.h>

// Pre-norm decoder block:
//   x = x + Attention(LayerNorm(x))
//   x = x + FeedForward(LayerNorm(x))
class TRANSFORMER_DECODER_EXPORT DecoderImpl : public torch::nn::Module {
private:
    Attention attention_block{nullptr};
    FeedForwardNeuralNetwork ffnn{nullptr};
    torch::nn::LayerNorm norm1{nullptr}, norm2{nullptr};
    torch::nn::Dropout dropout{nullptr};

public:
    explicit DecoderImpl(const std::shared_ptr<TransformerConfig>& config);
    torch::Tensor forward(const torch::Tensor& input_tensor, bool use_cache = false);

    void reset_cache();
    int64_t cached_length() const;
};
TORCH_MODULE(Decoder);
