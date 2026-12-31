#include <embedding.h>

EmbeddingImpl::EmbeddingImpl(const std::shared_ptr<TransformerConfig>& config) {
    embedding_model = register_module(
        "embedding_model",
        torch::nn::Embedding(config->no_of_embeddings, config->embedding_dim));
}

torch::Tensor EmbeddingImpl::forward(const torch::Tensor& tokens) {
    return embedding_model->forward(tokens);
}
