#pragma once
#include <cstdint>
#include <torch/torch.h>

struct TransformerConfig {
    int64_t no_of_embeddings = 1000;        // vocabulary size
    int64_t embedding_dim = 128;            // model width: even, and divisible by num_heads
    int64_t num_heads = 4;                  // attention heads per decoder
    int64_t number_of_decoders = 2;         // stacked decoder blocks
    int64_t ffnn_hidden_layer_dim = 512;    // feed forward hidden width
    int64_t maximum_expected_range = 1024;  // longest sequence (context window)
    double dropout = 0.0;                   // only active in train() mode
    bool use_kv_cache = true;               // used by Transformer::generate

    void validate() const {
        TORCH_CHECK(no_of_embeddings > 0, "no_of_embeddings must be > 0");
        TORCH_CHECK(embedding_dim > 0 && embedding_dim % 2 == 0, "embedding_dim must be positive and even");
        TORCH_CHECK(num_heads > 0 && embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads");
        TORCH_CHECK(number_of_decoders > 0, "number_of_decoders must be > 0");
        TORCH_CHECK(ffnn_hidden_layer_dim > 0, "ffnn_hidden_layer_dim must be > 0");
        TORCH_CHECK(maximum_expected_range > 0, "maximum_expected_range must be > 0");
        TORCH_CHECK(dropout >= 0.0 && dropout < 1.0, "dropout must be in [0, 1)");
    }
};
