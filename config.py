"""The frozen reference configuration for OdiaSLM (PRD §3.2).

This module is deliberately tiny and dependency-free -- it imports nothing, not
even torch, so that config can be inspected from any script without paying for
a torch import.

The values here are FROZEN for v1. The PRD names config-fiddling as the main
risk to Phase 0 shipping at all, so `REFERENCE_CONFIG` is a frozen dataclass
and `tests/test_config.py` asserts every field. If a task appears to require
different values, that is a PRD-level decision -- stop and raise it, don't edit
this file.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for a LLaMA-style Odia decoder.

    Frozen (immutable) so that a config object can be passed around, logged,
    and hashed without any layer being able to mutate it mid-run.
    """

    # Tokenizer vocabulary. 16k is sized for a single language: it halves the
    # embedding table vs 32k, keeping parameters in the layers rather than in
    # the lookup table (PRD §3.2 note).
    vocab_size: int = 16000

    # Width of the residual stream -- the vector size flowing through the model.
    d_model: int = 768

    # Depth. 12 blocks of (attention + feed-forward).
    n_layers: int = 12

    # Grouped-query attention: 12 query heads share 4 key/value heads, so each
    # KV head serves 3 query heads. This is what makes the KV cache 3x smaller
    # at inference for near-MHA quality (PRD §3.1).
    n_heads: int = 12
    n_kv_heads: int = 4

    # Per-head width. n_heads * head_dim == d_model, so concatenating the heads
    # reconstructs the residual stream exactly.
    head_dim: int = 64

    # SwiGLU inner width. Note this is ~2.7x d_model rather than the vanilla
    # 4x, because SwiGLU spends parameters on three matrices (gate, up, down)
    # instead of two.
    d_ff: int = 2048

    # Maximum context length in tokens; also the RoPE table size.
    max_seq: int = 1024

    def __post_init__(self) -> None:
        """Reject configs that are internally inconsistent.

        These are structural invariants, not preferences: violating them
        produces a shape error deep inside attention, which is a much worse
        error message than this one.
        """
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim must equal d_model: "
                f"{self.n_heads} * {self.head_dim} != {self.d_model}"
            )
        if self.n_kv_heads > self.n_heads:
            raise ValueError(
                f"n_kv_heads ({self.n_kv_heads}) cannot exceed n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads "
                f"({self.n_kv_heads}) so each KV head serves a whole number of "
                f"query heads"
            )


#: The frozen §3.2 configuration. Import this; do not construct your own.
REFERENCE_CONFIG = ModelConfig()


def count_parameters(config: ModelConfig, tied_embeddings: bool = True) -> int:
    """Compute the parameter count analytically, from the config alone.

    This is the *hand count* -- it never instantiates a model. That is the
    point: once `model/odiaslm.py` exists, its real `sum(p.numel())` gets
    checked against this number, and the two agreeing is meaningful evidence
    that the implementation matches the intended architecture. If we derived
    this number from the model, the check would be a tautology.

    Every matrix below is bias-free (PRD §3.1: "Biases -- none").
    """
    d = config.d_model

    # Token embedding table: one d_model-sized vector per vocabulary entry.
    embeddings = config.vocab_size * d

    # --- Attention, per layer ---
    # Q projects to all query heads; K and V project only to the smaller set of
    # KV heads -- that asymmetry is exactly what GQA buys us.
    q_proj = d * (config.n_heads * config.head_dim)
    k_proj = d * (config.n_kv_heads * config.head_dim)
    v_proj = d * (config.n_kv_heads * config.head_dim)
    o_proj = (config.n_heads * config.head_dim) * d
    attention = q_proj + k_proj + v_proj + o_proj

    # --- SwiGLU feed-forward, per layer ---
    # Three matrices: gate and up both project d_model -> d_ff (the gate is
    # squashed by SiLU and multiplied into the up branch), then down projects
    # back d_ff -> d_model.
    feed_forward = 2 * (d * config.d_ff) + (config.d_ff * d)

    # --- Norms ---
    # RMSNorm has a learnable gain per channel and no bias: d_model each.
    # Two per layer (pre-attention, pre-feed-forward), plus one final norm
    # before the output head.
    norms_per_layer = 2 * d

    per_layer = attention + feed_forward + norms_per_layer
    total = embeddings + config.n_layers * per_layer + d

    # The output head reuses the embedding table when tied, so it costs
    # nothing; untied it is a second vocab_size x d_model matrix.
    if not tied_embeddings:
        total += config.vocab_size * d

    return total


if __name__ == "__main__":
    cfg = REFERENCE_CONFIG
    print("OdiaSLM reference config (PRD §3.2, FROZEN)")
    for field, value in vars(cfg).items():
        print(f"  {field:<12} {value:>7,}")
    print(f"\n  parameters (tied)   {count_parameters(cfg):>13,}")
    print(f"  parameters (untied) {count_parameters(cfg, tied_embeddings=False):>13,}")
