"""Closed-form cross-model KV-cache transfer.

Implements the three ingredients of training-free cache conversion:

1. RoPE handling — source K vectors are un-rotated (position-dependent
   rotation stripped) before fitting, and the target rotation is re-applied
   after mapping, so one position-independent linear map suffices.
2. Cross-layer selection — for every target layer, source layers are scored
   by how much K/V variance they explain (ridge R^2 on a probe sample) and
   the top-k are concatenated as the map's input features.
3. Per-(target-layer, head) linear maps — fitted in closed form with ridge
   least squares. No gradient training anywhere.
"""

from __future__ import annotations

import numpy as np

from toy_transformer import apply_rope


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Return W for Y ~ [X, 1] @ W via ridge least squares."""
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    a = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(a, Xb.T @ Y)


def _apply_fit(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((len(X), 1))], axis=1) @ W


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _flatten_caches(caches, layer: int, head: int, kind: int,
                    strip_rope: bool) -> np.ndarray:
    """Stack one (layer, head) stream across prompts -> (sum_T, head_dim).

    kind: 0 for K, 1 for V. K is stored roped; optionally strip the rotation.
    """
    rows = []
    for cache in caches:
        x = cache[layer][kind][head]  # (T, head_dim)
        if strip_rope:
            x = apply_rope(x, np.arange(x.shape[0]), sign=-1.0)
        rows.append(x)
    return np.concatenate(rows, axis=0)


class CacheTransferMap:
    """Fits and applies source->target KV-cache maps for a model pair."""

    def __init__(self, n_src_layers: int, n_tgt_layers: int, n_heads: int,
                 top_k: int = 3):
        self.n_src, self.n_tgt, self.n_heads = n_src_layers, n_tgt_layers, n_heads
        self.top_k = min(top_k, n_src_layers)
        self.selected: list[list[int]] = []       # per target layer
        self.maps: dict = {}                       # (tgt_layer, head, kind) -> W
        self.layer_scores = np.zeros((n_tgt_layers, n_src_layers))

    # ---------------------------------------------------------- selection
    def _score_layers(self, src_caches, tgt_caches, probe: int = 2000):
        """R^2 of a single-source-layer ridge probe, per (tgt, src) layer."""
        for lt in range(self.n_tgt):
            y = np.concatenate(
                [_flatten_caches(tgt_caches, lt, h, 0, strip_rope=True)
                 for h in range(self.n_heads)], axis=1)[:probe]
            for ls in range(self.n_src):
                x = np.concatenate(
                    [_flatten_caches(src_caches, ls, h, 0, strip_rope=True)
                     for h in range(self.n_heads)], axis=1)[:probe]
                w = _ridge_fit(x, y)
                self.layer_scores[lt, ls] = _r2(y, _apply_fit(x, w))
        self.selected = [
            sorted(np.argsort(self.layer_scores[lt])[::-1][: self.top_k].tolist())
            for lt in range(self.n_tgt)
        ]

    # ---------------------------------------------------------------- fit
    def fit(self, src_caches, tgt_caches):
        """src_caches/tgt_caches: lists (one per prompt) of model caches."""
        self._score_layers(src_caches, tgt_caches)
        for lt in range(self.n_tgt):
            sel = self.selected[lt]
            for h in range(self.n_heads):
                for kind, strip in ((0, True), (1, False)):
                    x = np.concatenate(
                        [_flatten_caches(src_caches, ls, h, kind, strip)
                         for ls in sel], axis=1)
                    y = _flatten_caches(tgt_caches, lt, h, kind, strip)
                    self.maps[(lt, h, kind)] = _ridge_fit(x, y)
        return self

    # ------------------------------------------------------------- apply
    def transform(self, src_cache) -> list:
        """Convert one prompt's source cache into a target-format cache."""
        t = src_cache[0][0].shape[1]
        pos = np.arange(t)
        out = []
        for lt in range(self.n_tgt):
            sel = self.selected[lt]
            ks, vs = [], []
            for h in range(self.n_heads):
                xk = np.concatenate(
                    [apply_rope(src_cache[ls][0][h], pos, sign=-1.0)
                     for ls in sel], axis=1)
                k_hat = _apply_fit(xk, self.maps[(lt, h, 0)])
                ks.append(apply_rope(k_hat, pos))  # re-apply target RoPE
                xv = np.concatenate([src_cache[ls][1][h] for ls in sel], axis=1)
                vs.append(_apply_fit(xv, self.maps[(lt, h, 1)]))
            out.append((np.stack(ks), np.stack(vs)))
        return out

    def transfer_flops(self, t: int, head_dim: int) -> float:
        """Matmul FLOPs to convert a t-token cache (both K and V)."""
        per_pos = 2 * (self.top_k * head_dim + 1) * head_dim
        return 2 * self.n_tgt * self.n_heads * t * per_pos


def copy_baseline(src_cache, n_tgt_layers: int) -> list:
    """Naive baseline: copy the nearest source layer's cache, unmapped."""
    n_src = len(src_cache)
    out = []
    for lt in range(n_tgt_layers):
        ls = min(int(round(lt * (n_src - 1) / max(n_tgt_layers - 1, 1))), n_src - 1)
        out.append((src_cache[ls][0].copy(), src_cache[ls][1].copy()))
    return out
