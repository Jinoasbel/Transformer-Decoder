#!/usr/bin/env python3
"""PyTorch decoder-only Transformer benchmark for comparison with a LibTorch model.

Default architecture (adjust to match the C++ implementation exactly):
  * token embedding + sinusoidal positional encoding
  * post-LayerNorm decoder blocks
  * causal multi-head self-attention (fused QKV projection)
  * GELU feed-forward network
  * untied vocabulary projection

Examples:
  python benchmark_transformer.py --device both
  python benchmark_transformer.py --device cuda --batch-size 8 --seq-len 128
  python benchmark_transformer.py --device cpu --attention manual --mode forward
  python benchmark_transformer.py --device cuda --mode train
  python benchmark_transformer.py --device cuda --mode decode --prompt-len 128 --new-tokens 64
"""

from __future__ import annotations

import argparse
import copy
import math
import statistics
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    # Names intentionally mirror the C++ TransformerConfig.
    no_of_embeddings: int = 1000
    embedding_dim: int = 128
    num_heads: int = 4
    number_of_decoders: int = 2
    ffnn_hidden_layer_dim: int = 512
    maximum_expected_range: int = 1024
    dropout: float = 0.0
    use_kv_cache: bool = True

    def validate(self) -> None:
        if self.no_of_embeddings <= 0:
            raise ValueError("no_of_embeddings must be > 0")
        if self.embedding_dim <= 0 or self.embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be positive and even")
        if self.num_heads <= 0 or self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.number_of_decoders <= 0:
            raise ValueError("number_of_decoders must be > 0")
        if self.ffnn_hidden_layer_dim <= 0:
            raise ValueError("ffnn_hidden_layer_dim must be > 0")
        if self.maximum_expected_range <= 0:
            raise ValueError("maximum_expected_range must be > 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


KV = Tuple[torch.Tensor, torch.Tensor]


class SinusoidalPositionEncoding(nn.Module):
    """Non-trainable sinusoidal position table, shaped [1, max_len, dim]."""

    def __init__(self, embedding_dim: int, max_len: int) -> None:
        super().__init__()
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        even_dims = torch.arange(0, embedding_dim, 2, dtype=torch.float32)
        frequencies = torch.exp(-math.log(10000.0) * even_dims / embedding_dim)

        pe = torch.zeros(max_len, embedding_dim, dtype=torch.float32)
        angles = positions * frequencies.unsqueeze(0)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer("table", pe.unsqueeze(0), persistent=False)

    def forward(self, start: int, length: int, dtype: torch.dtype) -> torch.Tensor:
        return self.table[:, start : start + length, :].to(dtype=dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig, attention_impl: str) -> None:
        super().__init__()
        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.attention_impl = attention_impl
        self.attention_dropout = config.dropout

        # One fused projection instead of three separate Linear modules.
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.output_projection = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.output_dropout = nn.Dropout(config.dropout)

    def _causal_mask(
        self,
        query_length: int,
        key_length: int,
        past_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        # True means that the query is allowed to attend to the key.
        query_positions = past_length + torch.arange(query_length, device=device)
        key_positions = torch.arange(key_length, device=device)
        return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KV] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KV]]:
        batch_size, query_length, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # [B, T, D] -> [B, H, T, Dh]
        q = q.view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)

        past_length = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_length = past_k.size(-2)
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        key_length = k.size(-2)
        present: Optional[KV] = (k, v) if use_cache else None
        dropout_p = self.attention_dropout if self.training else 0.0

        if self.attention_impl == "sdpa":
            # SDPA's is_causal=True uses an upper-left causal bias. That is correct
            # for prefill (Q and K have equal lengths), but not for cached decoding
            # where Q is shorter than K. Build an offset mask for cached chunks.
            if past_length == 0:
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
                )
            elif query_length == 1:
                # Every cached key is in the past or is the current token.
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False
                )
            else:
                mask = self._causal_mask(query_length, key_length, past_length, x.device)
                attended = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask[None, None, :, :],
                    dropout_p=dropout_p,
                    is_causal=False,
                )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = self._causal_mask(query_length, key_length, past_length, x.device)
            scores = scores.masked_fill(~mask[None, None, :, :], torch.finfo(scores.dtype).min)
            probabilities = torch.softmax(scores, dim=-1)
            probabilities = F.dropout(probabilities, p=dropout_p, training=self.training)
            attended = torch.matmul(probabilities, v)

        attended = attended.transpose(1, 2).contiguous().view(batch_size, query_length, self.embedding_dim)
        output = self.output_dropout(self.output_projection(attended))
        return output, present


class DecoderBlock(nn.Module):
    """Post-LN decoder block: LN(x + attention), then LN(x + FFN)."""

    def __init__(self, config: TransformerConfig, attention_impl: str) -> None:
        super().__init__()
        self.self_attention = CausalSelfAttention(config, attention_impl)
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.embedding_dim, config.ffnn_hidden_layer_dim),
            nn.GELU(),
            nn.Linear(config.ffnn_hidden_layer_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )
        self.ffn_norm = nn.LayerNorm(config.embedding_dim)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KV] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KV]]:
        attention, present = self.self_attention(x, past_kv=past_kv, use_cache=use_cache)
        x = self.attention_norm(x + self.residual_dropout(attention))
        x = self.ffn_norm(x + self.ffn(x))
        return x, present


class Transformer(nn.Module):
    """Decoder-only Transformer with a forward(tokens, use_cache=False) API."""

    def __init__(self, config: TransformerConfig, attention_impl: str = "sdpa") -> None:
        super().__init__()
        config.validate()
        if attention_impl not in {"sdpa", "manual"}:
            raise ValueError("attention_impl must be 'sdpa' or 'manual'")

        self.config = config
        self.attention_impl = attention_impl
        self.token_embedding = nn.Embedding(config.no_of_embeddings, config.embedding_dim)
        self.position_encoding = SinusoidalPositionEncoding(
            config.embedding_dim, config.maximum_expected_range
        )
        self.decoders = nn.ModuleList(
            [DecoderBlock(config, attention_impl) for _ in range(config.number_of_decoders)]
        )
        self.vocabulary_projection = nn.Linear(config.embedding_dim, config.no_of_embeddings)
        self._kv_cache: Optional[List[KV]] = None

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reset_cache(self) -> None:
        self._kv_cache = None

    def forward(self, tokens: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        if tokens.ndim != 2:
            raise ValueError(f"tokens must have shape [batch, sequence], got {tuple(tokens.shape)}")
        if tokens.dtype != torch.long:
            tokens = tokens.long()
        if tokens.size(1) == 0:
            raise ValueError("sequence length must be > 0")
        if tokens.device != self.token_embedding.weight.device:
            raise ValueError(
                f"input is on {tokens.device}, but model is on {self.token_embedding.weight.device}"
            )
        if use_cache and not self.config.use_kv_cache:
            raise RuntimeError("KV caching is disabled in TransformerConfig")
        if use_cache and self.training:
            raise RuntimeError("Use model.eval() before using the KV cache")

        if use_cache:
            if self._kv_cache is not None and self._kv_cache[0][0].size(0) != tokens.size(0):
                raise ValueError("batch size changed while a KV cache was active; call reset_cache()")
            past_length = 0 if self._kv_cache is None else self._kv_cache[0][0].size(-2)
        else:
            past_length = 0

        total_length = past_length + tokens.size(1)
        if total_length > self.config.maximum_expected_range:
            raise ValueError(
                f"sequence length {total_length} exceeds maximum_expected_range "
                f"({self.config.maximum_expected_range})"
            )

        x = self.token_embedding(tokens)
        x = x + self.position_encoding(past_length, tokens.size(1), x.dtype)

        next_cache: List[KV] = []
        for index, decoder in enumerate(self.decoders):
            past_kv = self._kv_cache[index] if (use_cache and self._kv_cache is not None) else None
            x, present = decoder(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                assert present is not None
                next_cache.append(present)

        if use_cache:
            self._kv_cache = next_cache

        return self.vocabulary_projection(x)  # [batch, sequence, vocabulary]

    @torch.inference_mode()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if prompt.ndim != 2:
            raise ValueError("prompt must have shape [batch, sequence]")

        was_training = self.training
        self.eval()
        self.reset_cache()
        output = prompt
        try:
            if output.size(1) == 0:
                raise ValueError("prompt must contain at least one token")
            if use_cache:
                logits = self(output, use_cache=True)
            else:
                logits = self(output)

            for _ in range(max_new_tokens):
                next_logits = logits[:, -1, :]
                if temperature == 0:
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if 0 < top_k < next_logits.size(-1):
                        values, _ = torch.topk(next_logits, top_k, dim=-1)
                        cutoff = values[:, -1].unsqueeze(-1)
                        next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                    probabilities = torch.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)

                output = torch.cat((output, next_token), dim=1)
                if use_cache:
                    logits = self(next_token, use_cache=True)
                else:
                    logits = self(output)

            return output
        finally:
            self.reset_cache()
            self.train(was_training)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_callable(
    fn,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> Tuple[float, List[float]]:
    for _ in range(warmup):
        fn()
    synchronize(device)

    samples_ms: List[float] = []
    # Measure each call separately. Synchronization ensures CUDA work is complete
    # before the timer is stopped; warmup excludes one-time kernel/setup costs.
    for _ in range(iterations):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        samples_ms.append((time.perf_counter() - start) * 1000.0)

    return statistics.mean(samples_ms), samples_ms


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def run_benchmark(
    base_model: Transformer,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    cfg = model.config

    if args.mode == "forward":
        tokens = torch.randint(
            0, cfg.no_of_embeddings, (args.batch_size, args.seq_len),
            dtype=torch.long, device=device,
        )

        @torch.inference_mode()
        def workload() -> None:
            model.reset_cache()
            model(tokens)

        token_count = args.batch_size * args.seq_len
        label = "forward inference"

    elif args.mode == "train":
        model.train()
        tokens = torch.randint(
            0, cfg.no_of_embeddings, (args.batch_size, args.seq_len),
            dtype=torch.long, device=device,
        )
        targets = torch.randint(
            0, cfg.no_of_embeddings, (args.batch_size, args.seq_len),
            dtype=torch.long, device=device,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        def workload() -> None:
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens)
            loss = F.cross_entropy(logits.reshape(-1, cfg.no_of_embeddings), targets.reshape(-1))
            loss.backward()
            optimizer.step()

        token_count = args.batch_size * args.seq_len
        label = "training step (forward + loss + backward + optimizer)"

    else:  # decode
        if not cfg.use_kv_cache:
            raise ValueError("decode mode requires use_kv_cache=True")
        if args.prompt_len + args.new_tokens > cfg.maximum_expected_range:
            raise ValueError("prompt_len + new_tokens exceeds maximum_expected_range")
        prompt = torch.randint(
            0, cfg.no_of_embeddings, (args.batch_size, args.prompt_len),
            dtype=torch.long, device=device,
        )

        @torch.inference_mode()
        def workload() -> None:
            model.reset_cache()
            logits = model(prompt, use_cache=True)
            for _ in range(args.new_tokens):
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                logits = model(next_token, use_cache=True)
            model.reset_cache()

        token_count = args.batch_size * (args.prompt_len + args.new_tokens)
        label = f"cached decode ({args.prompt_len} prompt + {args.new_tokens} generated)"

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    mean_ms, samples = benchmark_callable(workload, device, args.warmup, args.iterations)
    median_ms = statistics.median(samples)
    throughput = token_count / (mean_ms / 1000.0)

    print(f"\n[{device.type.upper()}] {label}")
    print(f"  Mean latency : {mean_ms:.3f} ms")
    print(f"  Median       : {median_ms:.3f} ms")
    print(f"  Throughput   : {throughput:,.0f} tokens/s (batch tokens / measured call)")
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"  Peak memory  : {peak_mb:.1f} MiB (PyTorch allocated)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a configurable PyTorch Transformer decoder")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "both"), default="auto")
    parser.add_argument("--attention", choices=("sdpa", "manual"), default="sdpa",
                        help="sdpa uses PyTorch scaled_dot_product_attention; manual uses explicit QK^T/softmax/V")
    parser.add_argument("--mode", choices=("forward", "train", "decode"), default="forward")

    # Defaults match the C++ config in the question.
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--disable-kv-cache", action="store_true")

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--cpu-threads", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("iterations must be > 0 and warmup must be >= 0")
    if args.cpu_threads is not None:
        if args.cpu_threads <= 0:
            raise ValueError("cpu-threads must be > 0")
        torch.set_num_threads(args.cpu_threads)

    config = TransformerConfig(
        no_of_embeddings=args.vocab_size,
        embedding_dim=args.embedding_dim,
        num_heads=args.heads,
        number_of_decoders=args.layers,
        ffnn_hidden_layer_dim=args.ffn_dim,
        maximum_expected_range=args.max_seq_len,
        dropout=args.dropout,
        use_kv_cache=not args.disable_kv_cache,
    )
    config.validate()

    # Keep one initialized CPU model as the source for all measured devices.
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
    base_model = Transformer(config, attention_impl=args.attention)

    print("Transformer benchmark")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device     : {torch.cuda.get_device_name(0)}")
    print(f"  Attention       : {args.attention}")
    print(f"  Parameters      : {parameter_count(base_model):,}")
    print(f"  Config          : {config}")
    print(f"  Workload        : mode={args.mode}, batch={args.batch_size}, seq={args.seq_len}")
    print(f"  Timing          : warmup={args.warmup}, iterations={args.iterations}")

    # Disable TF32 so the default CUDA run uses FP32 math, which is easier to
    # compare against a normal float32 LibTorch build.
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    if args.device == "auto":
        devices = [torch.device("cuda" if torch.cuda.is_available() else "cpu")]
    elif args.device == "cpu":
        devices = [torch.device("cpu")]
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False")
        devices = [torch.device("cuda")]
    else:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        else:
            print("\nCUDA is unavailable; running the CPU benchmark only.")

    for device in devices:
        run_benchmark(base_model, device, args)


if __name__ == "__main__":
    main()
