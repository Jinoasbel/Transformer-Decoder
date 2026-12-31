#include <transformer.h>
#include <iostream>
#include <vector>

// Trains a tiny model to continue a repeating pattern, then generates from it.
int main() {
    torch::manual_seed(0);
    const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);

    auto config = std::make_shared<TransformerConfig>();
    config->no_of_embeddings = 10;
    config->embedding_dim = 64;
    config->num_heads = 4;
    config->number_of_decoders = 2;
    config->ffnn_hidden_layer_dim = 128;
    config->maximum_expected_range = 64;

    std::cout << "running on " << device << std::endl;
    Transformer model(config);
    model->to(device);

    auto data = (torch::arange(33, torch::kLong) % 8).unsqueeze(0).to(device);
    auto inputs = data.slice(1, 0, 32);
    auto targets = data.slice(1, 1).reshape({-1});

    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(3e-3));
    model->train();
    for (int step = 1; step <= 200; ++step) {
        optimizer.zero_grad();
        auto logits = model->forward(inputs);
        auto loss = torch::nn::functional::cross_entropy(logits.reshape({-1, config->no_of_embeddings}), targets);
        loss.backward();
        optimizer.step();
        if (step % 50 == 0) std::cout << "step " << step << "  loss " << loss.item<double>() << std::endl;
    }

    auto prompt = data.slice(1, 0, 4);
    std::cout << model->generate(prompt, 12, /*temperature=*/0.0) << std::endl;
}
