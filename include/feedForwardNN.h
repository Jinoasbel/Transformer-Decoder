#pragma once
#include <memory>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <transformerConfig.h>

// Linear -> GELU -> Linear, applied to each position independently.
class TRANSFORMER_DECODER_EXPORT FeedForwardNeuralNetworkImpl : public torch::nn::Module {
private:
    torch::nn::Linear layer1{nullptr};
    torch::nn::Linear layer2{nullptr};

public:
    explicit FeedForwardNeuralNetworkImpl(const std::shared_ptr<TransformerConfig>& config);
    torch::Tensor forward(const torch::Tensor& normalized_input);
};
TORCH_MODULE(FeedForwardNeuralNetwork);
