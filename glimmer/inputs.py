"""Deterministic synthetic statements. Select embedding rows, never distribute weights."""

from extract import root, out, files, base, header
from tokenizers import Tokenizer
import numpy as np
import json, hashlib

T = Tokenizer.from_file(str(out / "tokenizer.json"))


def ids(n=2340):
    text = "Extract each statement row exactly. Keep the amounts in cents. Return a JSON array of row identifiers, reference codes and amounts.\n"
    for i in range(n // 8):
        text += f"Row {i+1:04d}  Ref Q{(1301*i+102)%991:03d}  Value {5315*i%12001:06d} cents.\n"
    return np.array(T.encode(text).ids[:n], dtype=np.int32)


def spans(n):
    return [150, 484, 925, 1560, 2040, 2189] if n == 2340 else [150, 4090, 8190, 12280, 16376, 20472]


if __name__ == "__main__":
    arr = ids(23244)
    assert (ids(2340) == arr[:2340]).all()
    ib = T.token_to_id("<|image_start|>")
    ie = T.token_to_id("<|image_end|>")
    print("IDs", ib, ie, flush=True)
    assert ib is not None and ie is not None
    arr_ids = np.unique(np.r_[arr, ib, ie])
    key = base + "embed_tokens.weight"
    with (root / files[key]).open("rb") as f:
        start, meta = header(f)
        e = meta[key]
        assert e["dtype"] == "BF16"
        start += e["data_offsets"][0]
        w = e["shape"][1]
        groups = np.split(arr_ids, np.where(np.diff(arr_ids) > 24)[0] + 1)
        result = []
        for g in groups:
            f.seek(start + int(g[0]) * w * 2)
            buf = f.read((int(g[-1]) - int(g[0]) + 1) * w * 2)
            result.append(np.frombuffer(buf, "<u2").reshape(-1, w)[g - g[0]])
        a = np.concatenate(result)
        assert len(a) == len(arr_ids)
    np.savez(out / "inputs.npz", ids=arr, unique=arr_ids, emb=a, start=ib, end=ie)
    print("embedding rows", a.shape, "token SHA256", hashlib.sha256(arr.tobytes()).hexdigest())
