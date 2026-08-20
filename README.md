# kv-cache-transfer-lab

A NumPy lab that reproduces, at toy scale, the core idea of **training-free,
closed-form KV-cache transfer between different LLMs** (NVIDIA,
[arXiv:2608.03893](https://arxiv.org/abs/2608.03893)): instead of re-running
prefill when a request is routed to a different model, convert the cache the
first model already built.

## Why this matters

Prompt caching only pays off while requests keep hitting the *same* model — a
KV cache is a per-model internal representation, so an LLM router that swaps
models throws away every cached prefix and pays full prefill again. The paper
shows caches of one family member can be mapped to another with plain linear
algebra: no fine-tuning, no gradients, 2.7–25x cheaper than re-prefill.

This lab rebuilds the three ingredients that make that work, small enough to
read and run in seconds on a laptop:

1. **RoPE stripping/re-application** — K vectors carry a position-dependent
   rotation; un-rotate before mapping, re-rotate after, so one
   position-independent map works for every token position.
2. **Cross-layer top-k selection** — each target layer picks the k source
   layers that explain its cache best (a ridge-probe R² score), not just the
   same-index layer.
3. **Per-(layer, head) closed-form ridge maps** — fitted once with least
   squares over a small corpus, applied forever.

It then answers the serving question directly: the target model greedy-decodes
over (a) its own prefilled cache, (b) the transferred cache, (c) a naive
nearest-layer copy — and reports next-token agreement, KL, tensor R², and the
FLOPs ratio of transfer vs re-prefill.

## Code map

| File | Responsibility |
| --- | --- |
| `toy_transformer.py` | Minimal causal multi-head-attention model in NumPy: RoPE, prefill that returns an explicit per-layer KV cache, single-token decode over an injected cache, prefill-FLOPs estimate, and a Markov-chain corpus generator. |
| `mapper.py` | The transfer method: ridge probes to score source layers per target layer, top-k selection, per-(target-layer, head) ridge maps for K (RoPE-stripped) and V, `transform()` to convert a cache, plus the naive `copy_baseline`. |
| `evaluate.py` | Metrics: per-tensor R² against the target's true cache, and decode-time top-1 agreement / KL between decoding over the true vs transferred cache. |
| `run_lab.py` | Orchestrates everything: builds a 4-layer source and 6-layer target with different widths but matching heads/head_dim, fits the map, prints the comparison table and FLOPs ratio, and asserts the map beats the copy baseline. |

## How the pieces fit

```mermaid
flowchart LR
    subgraph fit [Fit once, offline]
        C[Markov corpus] --> S[source model prefill]
        C --> T[target model prefill]
        S -->|caches| M[strip RoPE, score layers,<br/>fit top-k ridge maps]
        T -->|caches| M
    end
    subgraph serve [Per request]
        P[prompt] --> SC[source cache]
        SC --> X[apply linear maps,<br/>re-apply RoPE]
        X --> TC[target-format cache]
        TC --> D[target decodes<br/>without prefill]
    end
    M -.->|CacheTransferMap| X
```

## Run it

```bash
pip install -r requirements.txt
python run_lab.py                 # defaults: 48-token prompts, 40 train / 8 test
python run_lab.py --top-k 1       # ablate cross-layer selection
python run_lab.py --seq-len 96 --train 80
```

Typical output: the transferred cache lands well into positive R² territory
(the naive copy is strongly *negative*) and agrees with true-prefill decoding
roughly twice as often as the naive layer copy,
while costing orders of magnitude fewer FLOPs than re-prefill — the same
qualitative result the paper reports for within-family pairs like
Qwen3 14B→32B.

## Honest limitations

Same as the full-size method, plus toy-scale caveats: it assumes matching
head count and head_dim, dense full attention, and linear-mappable
representations — and random-weight toy models stand in for trained LLMs, so
absolute numbers here illustrate the mechanics, not the paper's benchmarks.
