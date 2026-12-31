#include <feedForwardNN.h>

FeedForwardNeuralNetworkImpl::FeedForwardNeuralNetworkImpl(const std::shared_ptr<TransformerConfig>& config) {
    layer1 = register_module("layer1", torch::nn::Linear(config->embedding_dim, config->ffnn_hidden_layer_dim));
    layer2 = register_module("layer2", torch::nn::Linear(config->ffnn_hidden_layer_dim, config->embedding_dim));
}

torch::Tensor FeedForwardNeuralNetworkImpl::forward(const torch::Tensor& normalized_input) {
    return layer2->forward(torch::gelu(layer1->forward(normalized_input)));
}
