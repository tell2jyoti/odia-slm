# OdiaSLM — ଓଡ଼ିଆ

A ~100M-parameter, LLaMA-style decoder language model for **Odia**, built from
scratch in PyTorch.

Odia is spoken by roughly 40 million people and is badly served by frontier
tokenizers: a word like ଓଡ଼ିଶା can fragment into 8–12 tokens where its English
equivalent takes 1–2, inflating latency, context use, and cost on every Odia
task. Owning the tokenizer and the model removes that penalty.

This project has two aims, equally weighted: it is a **learning vehicle** —
the model, tokenizer, and training loop are written by hand, not assembled from
`from_pretrained` calls — and it is a **community artifact**, openly licensed
weights and a tokenizer that anyone working on Odia can download and fine-tune.

**Status: Phase 0 (foundation).** Config frozen, repo skeleton up, test suite
running. No model file, no corpus, no weights yet. The repo is public early and
honest about being early, by design — see `docs/OdiaSLM_PRD.html` for the full
plan and per-phase exit criteria.

## What is *not* claimed

This will not be state of the art. A 100M model will not beat AI4Bharat's
larger IndicLLMs, and it is not meant to. The value here is openness,
reproducibility, and from-scratch depth — not leaderboard rank.

## Data flow

The pipeline is linear, and mirrors how production SLMs are actually built.
Each stage's output is the next stage's input:

```
  ┌─ 1 · RAW CORPUS ──────────────────────────────────────────────┐
  │  Odia Wikipedia + AI4Bharat Sangraha (verified Odia split)    │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 2 · CLEAN & DEDUP ───────────────────────────────────────────┐
  │  NFC normalization · Odia-character-fraction filter ·         │
  │  exact-hash dedup                                             │
  │  → gate: ≥ ~50M tokens survive, or we drop to ~50M params     │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 3 · TOKENIZER ───────────────────────────────────────────────┐
  │  16k BPE trained on the cleaned corpus (byte fallback,        │
  │  conjunct-safe). Corpus encoded to flat token shards.         │
  │  → headline metric: ≥ 2x fewer tokens/word vs GPT-4's         │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 4 · PRETRAINING ─────────────────────────────────────────────┐
  │  Next-token prediction · cross-entropy · AdamW ·              │
  │  cosine schedule + warmup · grad accumulation · checkpoints   │
  │  → THE BASE MODEL                                             │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 5 · SFT  (Phase 2) ──────────────────────────────────────────┐
  │  Odia instruction set · chat template · loss masked to        │
  │  assistant tokens only                                        │
  │  → THE INSTRUCT MODEL                                         │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 6 · EVALUATION ──────────────────────────────────────────────┐
  │  Held-out perplexity + ~30 hand-graded prompts                │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌─ 7 · SERVING ─────────────────────────────────────────────────┐
  │  GGUF/Q4 quantize → Gradio app → public HF Space              │
  └───────────────────────────────────────────────────────────────┘
```

Training runs in two places: a tiny-config smoke run on a MacBook (MPS) to
prove the loss descends and nothing crashes, then the real run on one rented
A100. Code is device-agnostic (`cuda` / `mps` / `cpu`), and `bf16` is enabled
only on CUDA — MPS bf16 support is uneven, so the Mac path stays fp32. This is
what avoids the classic "worked on my Mac, broke on the GPU."

## Architecture

Decoder-only transformer in the LLaMA / Mistral lineage — chosen deliberately
so the code and the skills transfer to industry-standard models.

| Component | Choice |
|---|---|
| Normalization | RMSNorm, pre-norm |
| Positional encoding | RoPE (rotary) |
| Attention | Grouped-query (GQA), 12 Q / 4 KV heads |
| Feed-forward | SwiGLU |
| Output head | Tied with the embedding table |
| Biases | None |

### The frozen config

These values are **frozen for v1** (PRD §3.2). They live in `config.py` and are
enforced by `tests/test_config.py` — the PRD's named risk for this phase is
config-fiddling as a way to avoid shipping, so the freeze is a failing test,
not a promise.

| | | | |
|---|---|---|---|
| Vocab size | 16,000 | Layers | 12 |
| Model dim | 768 | Query heads | 12 |
| FFN hidden | 2,048 | KV heads | 4 |
| Head dim | 64 | Context length | 1,024 |

### On "~100M parameters"

The headline number needs one clarification. With the output head **tied** to
the embedding table (which is the actual architecture), the frozen config comes
to **87,804,672 parameters**. Untied it would be 100,092,672 — and that is
where "~100M" comes from. Tying saves exactly one 16,000 × 768 embedding table,
about 12.3M parameters, as the PRD notes.

So: ~88M real parameters, in the 100M size class. Both numbers are asserted in
the test suite. Run `python config.py` to print them.

## Repo layout

```
config.py     frozen §3.2 reference config + analytic parameter count
model/        the transformer itself (Phase 0)
tokenizer/    16k BPE — hand-written teaching version + production trainer
training/     pretraining loop: cross-entropy, AdamW, cosine schedule
data/         corpus download, cleaning, dedup, sharding (gitignored contents)
tests/        deterministic tests only — see "Testing" below
docs/         the PRD
```

## Setup

Requires Python 3.11+ (3.13 recommended; the system Python 3.9 on macOS is too
old for current torch wheels).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

## Testing

Tests cover what is **knowable in advance**: config invariants and parameter
counts, tokenizer round-trips and token counts, data-cleaning filters, tensor
shapes, causal-mask correctness, RoPE's position-relative property.

Training *quality* is deliberately not unit-tested. Whether the model learns is
judged by loss curves and sample generations, not asserts — so the check on
training code is a tiny-config smoke run where loss measurably decreases, kept
as a runnable script rather than a pytest assertion on a magic number.

## License

Code and (once trained) weights: permissive, Apache-2.0 or MIT — to be fixed at
release. Corpus license provenance (Wikipedia CC-BY-SA, Sangraha terms) is
documented before any weights are published.

---

By [Jyoti Ranjan Panda](https://jyotiranjan.dev) · plan in `docs/OdiaSLM_PRD.html`
