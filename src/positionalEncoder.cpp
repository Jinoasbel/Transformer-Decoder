#include <positionalEncoder.h>
#include <cmath>

torch::Tensor PositionalEncoder::EncodePosition(int64_t no_of_tokens, int64_t embedding_dim) {
    TORCH_CHECK(no_of_tokens > 0, "no_of_tokens must be > 0");
    TORCH_CHECK(embedding_dim > 0 && embedding_dim % 2 == 0, "embedding_dim must be positive and even");

    auto position = torch::arange(no_of_tokens, torch::kFloat32).unsqueeze(1);
    auto divisors = torch::exp(
        torch::arange(0, embedding_dim, 2, torch::kFloat32) *
        (-std::log(10000.0) / static_cast<double>(embedding_dim)));
    auto angles = position * divisors;

    // interleave: even columns are sin, odd columns are cos
    return torch::stack({angles.sin(), angles.cos()}, 2).flatten(1);
}
