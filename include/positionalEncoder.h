#pragma once
#include <torch/torch.h>
#include <transformer_decoder_export.h>

// Sinusoidal positional encoding from "Attention Is All You Need".
struct TRANSFORMER_DECODER_EXPORT PositionalEncoder {
    // Returns a [no_of_tokens, embedding_dim] table. embedding_dim must be even.
    static torch::Tensor EncodePosition(int64_t no_of_tokens, int64_t embedding_dim);
};
