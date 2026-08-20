"""Minimal attention-only transformer in NumPy, built to study KV caches.

Two independently initialized models ("source" and "target") share ONLY the
vocabulary and the per-head dimension. Model width, depth, and every weight
matrix differ, which mirrors the setting where two members of a model family
must agree on head_dim for a KV cache to be transferable at all.
"""

from __future__ import annotations

import numpy as np


def rope_angles(positions: np.ndarray, head_dim: int, base: float = 10000.0) -> np.ndarray:
    """Rotation angles per (position, head_dim/2) pair, classic RoPE schedule."""
    half = head_dim // 2
    inv_freq = base ** (-np.arange(half) / half)  # (half,)
    return np.outer(positions, inv_freq)  # (T, half)


def apply_rope(x: np.ndarray, positions: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Rotate pairs (x[2i], x[2i+1]) by sign * angle. sign=-1 strips RoPE.

    x: (..., T, head_dim) with head_dim even.
    """
    head_dim = x.shape[-1]
    ang = sign * rope_angles(positions, head_dim)  # (T, half)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def _rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class ToyModel:
    """Causal multi-head attention stack with RoPE and an explicit KV cache.

    The KV cache it produces/consumes is a list over layers of
    (K, V) arrays shaped (n_heads, T, head_dim); K is stored WITH RoPE
    applied, matching how real inference servers keep it.
    """

    def __init__(self, n_layers: int, n_heads: int, head_dim: int,
                 d_model: int, vocab: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, head_dim
        self.d_model, self.vocab = d_model, vocab
        kv = n_heads * head_dim
        s = 1.0 / np.sqrt(d_model)
        self.embed = rng.normal(0, 1.0, (vocab, d_model))
        self.Wq = [rng.normal(0, s, (d_model, kv)) for _ in range(n_layers)]
        self.Wk = [rng.normal(0, s, (d_model, kv)) for _ in range(n_layers)]
        self.Wv = [rng.normal(0, s, (d_model, kv)) for _ in range(n_layers)]
        self.Wo = [rng.normal(0, s, (kv, d_model)) for _ in range(n_layers)]
        self.Wout = rng.normal(0, s, (d_model, vocab))

    def _heads(self, x: np.ndarray) -> np.ndarray:
        # (T, n_heads*head_dim) -> (n_heads, T, head_dim)
        t = x.shape[0]
        return x.reshape(t, self.n_heads, self.head_dim).transpose(1, 0, 2)

    def prefill(self, tokens: np.ndarray):
        """Run the prompt; return (cache, final hidden states, logits).

        cache: list per layer of (K, V), each (n_heads, T, head_dim), K roped.
        """
        pos = np.arange(len(tokens))
        x = _rms_norm(self.embed[tokens])
        cache = []
        t = len(tokens)
        mask = np.triu(np.full((t, t), -1e9), k=1)
        for l in range(self.n_layers):
            q = apply_rope(self._heads(x @ self.Wq[l]), pos)
            k = apply_rope(self._heads(x @ self.Wk[l]), pos)
            v = self._heads(x @ self.Wv[l])
            att = _softmax(q @ k.transpose(0, 2, 1) / np.sqrt(self.head_dim) + mask)
            o = (att @ v).transpose(1, 0, 2).reshape(t, -1)
            x = _rms_norm(x + o @ self.Wo[l])
            cache.append((k, v))
        return cache, x, x @ self.Wout

    def decode_step(self, token: int, position: int, cache):
        """One decode step attending over `cache` (mutated in place).

        Returns logits for the next-token distribution.
        """
        x = _rms_norm(self.embed[np.array([token])])
        pos = np.array([position])
        for l in range(self.n_layers):
            q = apply_rope(self._heads(x @ self.Wq[l]), pos)
            k_new = apply_rope(self._heads(x @ self.Wk[l]), pos)
            v_new = self._heads(x @ self.Wv[l])
            k = np.concatenate([cache[l][0], k_new], axis=1)
            v = np.concatenate([cache[l][1], v_new], axis=1)
            cache[l] = (k, v)
            att = _softmax(q @ k.transpose(0, 2, 1) / np.sqrt(self.head_dim))
            o = (att @ v).transpose(1, 0, 2).reshape(1, -1)
            x = _rms_norm(x + o @ self.Wo[l])
        return (x @ self.Wout)[0]

    def prefill_flops(self, t: int) -> float:
        """Rough matmul FLOPs to prefill t tokens (what transfer avoids)."""
        kv = self.n_heads * self.head_dim
        per_layer = 4 * t * self.d_model * kv + 2 * t * t * kv
        return self.n_layers * per_layer + 2 * t * self.d_model * self.vocab


def markov_corpus(rng: np.ndarray, n_seqs: int, seq_len: int, vocab: int):
    """Token sequences from a random sparse Markov chain.

    Structured (non-uniform) inputs give the cache-transfer maps real signal
    to learn, the way natural-language statistics do for the full-size method.
    """
    trans = rng.dirichlet(np.full(vocab, 0.05), size=vocab)
    seqs = np.empty((n_seqs, seq_len), dtype=np.int64)
    for i in range(n_seqs):
        s = rng.integers(vocab)
        for j in range(seq_len):
            seqs[i, j] = s
            s = rng.choice(vocab, p=trans[s])
    return seqs
