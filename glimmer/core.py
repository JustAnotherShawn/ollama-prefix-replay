"""Prepare constant 2,340-position inputs for the Go test."""

from pathlib import Path
import numpy as np

W = 2048
H = 6656


def unpack(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def bf(x):
    v = x.astype(np.float32, copy=False).view(np.uint32)
    return ((v + np.uint32(32767) + ((v >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def raw(a):
    return a


def rms(x, eps=1e-5):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(eps))


def features(n, vision=False, R=bf):
    z = np.load("weights/inputs.npz")
    ids = z["ids"][:n].copy()
    if vision:
        vis = np.load("vision.npy")
        assert vis.shape == (6, 16, H)
        positions = (
            [150, 484, 925, 1560, 2040, 2189] if n == 2340 else [150, 4090, 8190, 12280, 16376, 20472]
        )
        for t in positions:
            ids[t - 1], ids[t + 16] = int(z["start"]), int(z["end"])
    x = R(rms(unpack(z["emb"][np.searchsorted(z["unique"], ids)])))
    if vision:
        for block, t in zip(vis, positions):
            x[t : t + 16] = R(rms(R(block)))
    assert x.shape == (n, H) and np.isfinite(x).all()
    return x
