"""End-to-end lab: fit a closed-form KV-cache transfer map and score it.

Pipeline: build two differently-shaped toy models -> collect caches on a
training corpus -> fit per-(layer, head) ridge maps with top-k cross-layer
selection and RoPE stripping -> on held-out prompts, compare three ways of
giving the target model a cache:

  re-prefill   the target prefills the prompt itself (ground truth, full cost)
  transferred  source cache converted by the fitted linear maps
  layer-copy   nearest source layer copied verbatim (no mapping)

Usage:  python run_lab.py [--seq-len 48] [--train 40] [--test 8] [--top-k 3]
"""

from __future__ import annotations

import argparse

import numpy as np

from evaluate import evaluate_variant
from mapper import CacheTransferMap, copy_baseline
from toy_transformer import ToyModel, markov_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--train", type=int, default=40, help="training prompts")
    ap.add_argument("--test", type=int, default=8, help="held-out prompts")
    ap.add_argument("--top-k", type=int, default=3, help="source layers per target layer")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    vocab, n_heads, head_dim = 128, 4, 16
    source = ToyModel(n_layers=4, n_heads=n_heads, head_dim=head_dim,
                      d_model=96, vocab=vocab, seed=101)
    target = ToyModel(n_layers=6, n_heads=n_heads, head_dim=head_dim,
                      d_model=128, vocab=vocab, seed=202)
    print(f"source: {source.n_layers}L x {n_heads}H x {head_dim}d (d_model={source.d_model})")
    print(f"target: {target.n_layers}L x {n_heads}H x {head_dim}d (d_model={target.d_model})")

    corpus = markov_corpus(rng, args.train + args.test, args.seq_len, vocab)
    train, test = corpus[: args.train], corpus[args.train:]

    print(f"\nfitting on {args.train} prompts x {args.seq_len} tokens ...")
    src_caches = [source.prefill(t)[0] for t in train]
    tgt_caches = [target.prefill(t)[0] for t in train]
    tmap = CacheTransferMap(source.n_layers, target.n_layers, n_heads,
                            top_k=args.top_k).fit(src_caches, tgt_caches)
    for lt, sel in enumerate(tmap.selected):
        scores = ", ".join(f"L{ls}:{tmap.layer_scores[lt, ls]:.2f}" for ls in sel)
        print(f"  target L{lt} <- source layers [{scores}]")

    print(f"\nevaluating on {args.test} held-out prompts ...")
    results = [
        evaluate_variant("re-prefill (truth)", target, test,
                         lambda t: target.prefill(t)[0]),
        evaluate_variant("transferred", target, test,
                         lambda t: tmap.transform(source.prefill(t)[0])),
        evaluate_variant("layer-copy", target, test,
                         lambda t: copy_baseline(source.prefill(t)[0],
                                                 target.n_layers)),
    ]

    print(f"\n{'variant':<20}{'K R^2':>8}{'V R^2':>8}{'top1 agree':>12}{'KL':>10}")
    for r in results:
        print(f"{r['name']:<20}{r['k_r2']:>8.3f}{r['v_r2']:>8.3f}"
              f"{r['top1']:>12.2f}{r['kl']:>10.4f}")

    t = args.seq_len
    prefill = target.prefill_flops(t)
    transfer = tmap.transfer_flops(t, head_dim)
    print(f"\ncost to obtain a {t}-token target cache (matmul FLOPs):")
    print(f"  re-prefill : {prefill:12,.0f}")
    print(f"  transfer   : {transfer:12,.0f}  ({prefill / transfer:.1f}x cheaper)")

    trans, copyb = results[1], results[2]
    assert trans["k_r2"] > copyb["k_r2"] and trans["v_r2"] > copyb["v_r2"], \
        "transfer map should beat naive layer copy on reconstruction"
    assert trans["top1"] >= copyb["top1"], \
        "transfer map should not lose to layer copy on decode agreement"
    print("\nsanity checks passed: transferred cache beats naive layer copy.")


if __name__ == "__main__":
    main()
