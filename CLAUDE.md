# CLAUDE.md — OdiaSLM working agreement

This file governs how you (Claude Code) work in this repository. Read it at the
start of every session, along with `docs/PRD.html`. The PRD is the spec; this
file is how we build against it.

## What this project is

OdiaSLM is a ~100M-parameter, LLaMA-style decoder language model for Odia,
built **from scratch** in PyTorch as (a) a learning vehicle and (b) a
community-usable, openly-licensed Odia base model published on HuggingFace Hub.
The full plan, architecture, and per-phase exit criteria live in `docs/PRD.html`.
When in doubt about scope or a design choice, that document decides — not your
own preference.

## The prime directive: this is a learning project

The point is for the author to understand how an SLM works. So:

- **Explain as you go.** When you implement a non-obvious component (attention,
  RoPE, the BPE merge loop, the training step), add a short comment explaining
  *why*, and in your chat reply give a 2–3 sentence plain explanation. The
  author reads the diffs to learn — do not just produce working code silently.
- **Prefer clarity over cleverness.** Readable, well-named, commented code beats
  a terse one-liner. This is teaching code.
- **Never silently pull in a library to skip a from-scratch component.** The PRD
  §4 lists what is written from scratch (model, tokenizer teaching version,
  training loop) vs. what uses libraries. Honor that split. If you think
  something should move from "scratch" to "library," ask first and say why.

## Test-driven development — scoped correctly

Write the test **first**, then the code, for anything **deterministic**:

- Config invariants (frozen values, parameter count).
- Tokenizer: encode→decode round-trips, known-string token counts, special-token
  handling, NFC normalization behavior.
- Data cleaning: filters, dedup, the Odia-fraction check.
- Model plumbing: output tensor shapes, causal-mask correctness, that RoPE gives
  position-relative dot products, parameter count matches the hand count.

**Do NOT write unit tests for stochastic training quality.** Whether the model
trains *well* is judged by loss curves and sample generations, not asserts. For
training code, the "test" is: a tiny-config smoke run where loss measurably
decreases over a few hundred steps. Write that as a runnable script, not a
pytest assertion on a specific loss value.

Rule of thumb: if the correct output is knowable in advance, test-first it. If
correctness is "the number goes down and the text looks like Odia," it's a smoke
run, not a unit test.

## Self-review against the spec

After completing each component, before moving on:

1. Re-read the **exit criteria for the current phase** in `docs/PRD.html`.
2. State (in chat) which criteria this change advances and which remain open.
3. Run the full test suite; report pass/fail honestly. Never claim green
   without running it.

You are playing architect, reviewer, and QA yourself — there are no separate
agents. So actually do those jobs: critique your own diff before presenting it.

## The frozen config

`config.py` encodes PRD §3.2 and is **frozen for v1**:

    vocab_size=16000, d_model=768, n_layers=12,
    n_heads=12, n_kv_heads=4, head_dim=64,
    d_ff=2048, max_seq=1024

Do not change these values. If a task seems to require changing them, stop and
flag it — a config change is a PRD-level decision, not an implementation detail.

## Device discipline (Mac now, RunPod later)

- Code is **device-agnostic**: auto-detect `cuda` / `mps` / `cpu`.
- Enable `bf16` **only on CUDA**. MPS bf16 support is uneven — use fp32 on MPS.
- The MacBook is for building + tiny-config smoke runs only. The real
  pretraining run happens on a rented CUDA GPU (RunPod) via `git pull`. Never
  assume CUDA-only ops in code meant to smoke-test on the Mac.

## Git discipline

- One logical change per commit; present-tense messages
  (e.g. `add BPE tokenizer with NFC normalization + round-trip tests`).
- Commit only after tests pass (or, for training code, after the smoke run
  behaves). Push after each component so the public WIP stays current.
- Never commit: data files, model checkpoints, `.venv/`, HF tokens, `wandb/`
  run dirs. Maintain `.gitignore` accordingly.

## Working rhythm

For each PRD work item: write the test (if deterministic) → implement → run →
fix → self-review against exit criteria → explain what/why in chat → commit →
push. Then stop and let the author point you at the next item. Do not run ahead
multiple phases without checkpointing with them.

## Honesty

If something doesn't work, say so plainly. If a corpus is too small, a metric is
missed, or a component is harder than scoped, surface it — the PRD's governing
rule is "ship broken over not shipping," which only works if problems are named.
Never fabricate a passing test, a loss number, or a benchmark result.
