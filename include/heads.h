#pragma once
#include <memory>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <transformerConfig.h>

// Projects to vocabulary size. Returns raw logits (no softmax).
class TRANSFORMER_DECODER_EXPORT HeadsImpl : public torch::nn::Module {
private:
    torch::nn::Linear prediction_heads{nullptr};

public:
    explicit HeadsImpl(const std::shared_ptr<TransformerConfig>& config);
    torch::Tensor forward(const torch::Tensor& input);
};
TORCH_MODULE(Heads);
