#pragma once
#include <memory>
#include <torch/torch.h>
#include <transformer_decoder_export.h>
#include <transformerConfig.h>

// Token ids [batch, seq] -> vectors [batch, seq, embedding_dim]
class TRANSFORMER_DECODER_EXPORT EmbeddingImpl : public torch::nn::Module {
private:
    torch::nn::Embedding embedding_model{nullptr};

public:
    explicit EmbeddingImpl(const std::shared_ptr<TransformerConfig>& config);
    torch::Tensor forward(const torch::Tensor& tokens);
};
TORCH_MODULE(Embedding);
