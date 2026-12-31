#include <heads.h>

HeadsImpl::HeadsImpl(const std::shared_ptr<TransformerConfig>& config) {
    prediction_heads = register_module(
        "prediction_heads",
        torch::nn::Linear(config->embedding_dim, config->no_of_embeddings));
}

torch::Tensor HeadsImpl::forward(const torch::Tensor& input) {
    return prediction_heads->forward(input);
}
