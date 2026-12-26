"""Glimmer 1.5 visual prefix fixture. CPU NumPy, BF16 weights expanded to float32.

See ollama v0.40.25, mlxrunner/model/glimmer/{vision,media}.go. The six
112x112 pixel synthetic grids are already at patch stride, so no image
codec or resize is needed. Outputs are raw vision_projection vectors. Apply
one final weightless RMSNorm with eps=1e-5 before feeding the text stack.
No document text, PII, external images or generation.
"""

from pathlib import Path
import hashlib
import json
import math
import struct
import time
import numpy as np


class Weights:
    """Read one BF16 tensor at a time from an extracted safetensors file."""

    def __init__(self, path):
        with path.open("rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            assert 0 < size <= 10_000_000
            self.header = json.loads(f.read(size))
        self.path = path
        self.start = 8 + size
        self.used = set()

    def __call__(self, name):
        h = self.header[name]
        lo, hi = h["data_offsets"]
        shape = tuple(h["shape"])
        assert h["dtype"] == "BF16" and hi - lo == 2 * math.prod(shape)
        self.used.add(name)
        bits = np.memmap(self.path, dtype="<u2", mode="r", offset=self.start + lo, shape=shape)
        return np.left_shift(bits, 16, dtype=np.uint32).view(np.float32)


def table_inputs():
    # Six unlabelled miniature tables with deterministic filled bars.
    pixels = np.full((6, 112, 112), 246, dtype=np.uint8)
    for i, page in enumerate(pixels):
        page[5:11, 6 : 47 + 8 * i] = 41
        page[16:22, 5:107] = 90 + i * 12
        page[22:103:10, 5:107] = 120
        page[22:103, 5:107:33] = 130
        for r in range(8):
            for c in range(3):
                width = 6 + (i * 7 + 11 * r + 3 * c + i * r) % 23
                y, x = 26 + 10 * r, 8 + 33 * c
                page[y : y + 2, x : x + width] = 10 + ((c + i * 3 + r) % 6) * 18
    # Add a seventh duplicate for an internal cross-batch isolation check.
    px = np.concatenate([pixels, pixels[:1]]).astype(np.float32) * 2 / 255 - 1
    # [B,patch row,patch column,temporal,RGB,pixel row,pixel column]
    tiles = px.reshape(-1, 8, 14, 8, 14).transpose(0, 1, 3, 2, 4)
    return np.tile(tiles.reshape(-1, 64, 196), (1, 1, 6))


# Interpolate the exact GELU function on a fine grid. Spacing 2^-13
# gives <1.6e-9 absolute linear interpolation error before float rounding.
_RES = 8192
_TAB = np.array(
    [
        0.5 * (i / _RES) * (1 + math.erf((i / _RES) / math.sqrt(2)))
        for i in range(-8 * _RES, 8 * _RES + 2)
    ],
    dtype=np.float32,
)


def gelu(x):
    f = np.clip(x, -8, 8) * _RES
    j = np.floor(f).astype(np.int32)
    f -= j.astype(np.float32)
    j += 8 * _RES
    a = _TAB[j]
    return np.where(x > 8, x, a + f * (_TAB[j + 1] - a))


def encode(patches, weights):
    w = weights

    def linear(x, path):
        # Fuse the batch axes solely for dense projections. The vision
        # attention matrices below are independent for every page.
        mat = w(path + ".weight")
        y = (x.reshape(-1, x.shape[-1]) @ mat.T).reshape(*x.shape[:-1], mat.shape[0])
        if path + ".bias" in w.header:
            y += w(path + ".bias")
        return y

    def norm(x, path):
        z = x - x.mean(axis=-1, keepdims=True)
        z /= np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-5)
        return z * w(path + ".weight") + w(path + ".bias")

    # 32x32 -> 8x8 half-pixel center bilinear interpolation. On this
    # exact grid all four coefficients are 0.25 and all samples in range.
    prefix = "model.vision_tower."
    table = w(prefix + "patch_embedder.position_embedding_table.weight").reshape(32, 32, 1536)
    pos = (table[1::4, 1::4] + table[1::4, 2::4] + table[2::4, 1::4] + table[2::4, 2::4]) * 0.25
    x = norm(
        linear(patches, prefix + "patch_embedder.patch_embedding") + pos.reshape(64, 1536),
        prefix + "ln_pre",
    )
    b = len(x)
    y, col = np.indices((8, 8)).reshape(2, -1) + 1
    freq = 10000.0 ** (-np.arange(24) / 24.0)
    angles = np.concatenate((col[:, None] * freq, y[:, None] * freq), axis=-1)
    cos = np.cos(angles).astype(np.float32)[None, None, :, :]
    sin = np.sin(angles).astype(np.float32)[None, None, :, :]

    def heads(v):
        return v.reshape(b, 64, 16, 96).transpose(0, 2, 1, 3)

    def rope(v):
        a, d = np.split(heads(v), 2, axis=-1)
        return np.concatenate((a * cos - d * sin, d * cos + a * sin), axis=-1)

    # Each page fits within a single 32x32 sparse window. No masking or
    # reordering is needed, including for the full-attention layers.
    for layer in range(50):
        p = prefix + f"layers.{layer}."
        z = norm(x, p + "norm1")
        q = rope(linear(z, p + "attn.q_proj"))
        k = rope(linear(z, p + "attn.k_proj"))
        v = heads(linear(z, p + "attn.v_proj"))
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(1 / math.sqrt(96))
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        h = (scores @ v).transpose(0, 2, 1, 3).reshape(b, 64, 1536)
        x += linear(h, p + "attn.proj")
        z = norm(x, p + "norm2")
        x += linear(gelu(linear(z, p + "mlp.fc1")), p + "mlp.fc2")
        if layer % 10 == 9:
            assert np.isfinite(x).all()
            print("vision layers", layer + 1, "/ 50", flush=True)
    z = norm(x, prefix + "ln_post")
    # Flatten order (block row, block column, channels, inner row, inner column).
    z = z.reshape(b, 4, 2, 4, 2, 1536).transpose(0, 1, 3, 5, 2, 4).reshape(b, 16, 6144)
    z = gelu(linear(z, "model.vision_adapter.fc1"))
    z = gelu(linear(z, "model.vision_adapter.fc2"))
    return linear(z, "model.vision_projection")


def main():
    start = time.monotonic()
    cfg = json.loads(Path("weights/config.json").read_text())["vision_config"]
    assert (cfg["patch_temporal"], cfg["patch_size"], cfg["merge_size"]) == (2, 14, 2)
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]) == (1536, 16, 50)
    assert cfg["use_ij_pos_encoding"] and (cfg["pos_emb_height"], cfg["pos_emb_width"]) == (32, 32)
    assert cfg["layer_norm_eps"] == 1e-5 and cfg["hidden_act"] == "gelu"
    w = Weights(Path("weights/vision.safetensors"))
    samples = np.linspace(-10, 10, 100001, dtype=np.float32)
    reference = np.array([0.5 * float(v) * math.erfc(-float(v) / math.sqrt(2)) for v in samples])
    gelu_error = float(np.max(np.abs(gelu(samples) - reference)))
    assert gelu_error < 1e-6
    x = table_inputs()
    raw = encode(x, w)
    assert len(w.used) == 809
    assert raw.shape == (7, 16, 6656) and raw.dtype == np.float32 and np.isfinite(raw).all()
    rms = np.sqrt((raw * raw).mean(-1, keepdims=True) + 1e-5)
    check = raw / rms
    err = float(np.max(np.abs(check[0] - check[-1])))
    dist = min(
        float(np.sqrt(np.mean(np.square(check[i] - check[j])))) for i in range(6) for j in range(i)
    )
    assert err < 1e-4 and dist > 1e-3
    data = np.ascontiguousarray(raw[:6])
    np.save("vision.npy", data, allow_pickle=False)
    meta = dict(
        shape=list(data.shape),
        dtype=str(data.dtype),
        normalization="raw projection, apply weightless RMSNorm(eps=1e-5) before use",
        pages="6 synthetic 112x112 grayscale tables without text, 64 raw patches each",
        layers=50,
        tensors=len(w.used),
        backend="NumPy FP32 from BF16",
        sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        patch_sha256=hashlib.sha256(x[:6].tobytes()).hexdigest(),
        duplicate_max_abs_after_norm=err,
        distinct_min_rms_after_norm=dist,
        gelu_check_max_abs=gelu_error,
        elapsed_sec=round(time.monotonic() - start, 3),
    )
    Path("vision-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
