"""Metrics for judging a transferred KV cache against ground truth.

The question a serving stack cares about is not "are the tensors close?" but
"does the target model behave as if it had prefilled the prompt itself?".
So alongside tensor R^2 we measure decode-time agreement: the target model
decodes a continuation twice — once over its own prefilled cache, once over
the transferred cache — and we compare the resulting next-token
distributions step by step.
"""

from __future__ import annotations

import numpy as np


def cache_r2(true_cache, pred_cache) -> dict:
    """Per-tensor-kind R^2 averaged over layers and heads."""
    out = {}
    for kind, name in ((0, "K"), (1, "V")):
        scores = []
        for lt in range(len(true_cache)):
            yt = true_cache[lt][kind].reshape(-1, true_cache[lt][kind].shape[-1])
            yp = pred_cache[lt][kind].reshape(-1, yt.shape[-1])
            ss_res = np.sum((yt - yp) ** 2)
            ss_tot = np.sum((yt - yt.mean(axis=0)) ** 2)
            scores.append(1.0 - ss_res / max(ss_tot, 1e-12))
        out[name] = float(np.mean(scores))
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _clone(cache):
    return [(k.copy(), v.copy()) for k, v in cache]


def decode_agreement(model, tokens: np.ndarray, cache_pred,
                     steps: int = 12) -> dict:
    """Greedy-decode `steps` tokens over true vs transferred cache.

    Teacher-forces the TRUE trajectory into both runs so the comparison is
    per-step distributional, not compounding.
    """
    cache_true, _, logits = model.prefill(tokens)
    cache_true, cache_pred = _clone(cache_true), _clone(cache_pred)
    pos = len(tokens)
    tok = int(np.argmax(logits[-1]))
    top1_hits, kls = [], []
    for s in range(steps):
        lt = model.decode_step(tok, pos + s, cache_true)
        lp = model.decode_step(tok, pos + s, cache_pred)
        pt, pp = _softmax(lt), _softmax(lp)
        top1_hits.append(int(np.argmax(lt) == np.argmax(lp)))
        kls.append(float(np.sum(pt * (np.log(pt + 1e-12) - np.log(pp + 1e-12)))))
        tok = int(np.argmax(lt))  # follow the true trajectory
    return {"top1_agree": float(np.mean(top1_hits)), "kl": float(np.mean(kls))}


def evaluate_variant(name: str, target, prompts, make_cache) -> dict:
    """Run all metrics for one cache-construction strategy.

    make_cache(tokens) must return a target-format cache for the prompt.
    """
    r2s, agrees, kls = [], [], []
    for tokens in prompts:
        true_cache, _, _ = target.prefill(tokens)
        pred = make_cache(tokens)
        r2 = cache_r2(true_cache, pred)
        d = decode_agreement(target, tokens, pred)
        r2s.append((r2["K"], r2["V"]))
        agrees.append(d["top1_agree"])
        kls.append(d["kl"])
    k_r2 = float(np.mean([a for a, _ in r2s]))
    v_r2 = float(np.mean([b for _, b in r2s]))
    return {"name": name, "k_r2": k_r2, "v_r2": v_r2,
            "top1": float(np.mean(agrees)), "kl": float(np.mean(kls))}
