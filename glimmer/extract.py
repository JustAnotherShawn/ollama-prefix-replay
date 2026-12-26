"""Read only selected BF16 tensors from the official Glimmer 1.5 base shards."""

from pathlib import Path
from collections import defaultdict
import os, json, struct, hashlib, time, shutil, re, sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["N"])
out = Path("weights")
out.mkdir(exist_ok=True)
for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
    if not (out / name).exists():
        shutil.copyfile(root / name, out / name)
files = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
base = "model.language_model."


def header(src):
    n = struct.unpack("<Q", src.read(8))[0]
    assert n < 10000000
    return 8 + n, json.loads(src.read(n))


def select(ks, path):
    if path.exists():
        return
    target = {}
    offset = 0
    whole = hashlib.sha256()
    todo = defaultdict(list)
    for k in ks:
        todo[files[k]].append(k)
    ranges = []
    for name, names in sorted(todo.items()):
        with (root / name).open("rb") as src:
            start, meta = header(src)
        for k in sorted(names, key=lambda k: meta[k]["data_offsets"][0]):
            m = meta[k]
            a, b = m["data_offsets"]
            assert m["dtype"] == "BF16"
            ranges.append((name, start + a, b - a))
            m["data_offsets"] = [offset, offset + b - a]
            offset += b - a
            target[k] = m
    encoded = json.dumps(target, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    tmp = path.with_suffix(".part")
    start = time.time()
    with tmp.open("wb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for name, at, n in ranges:
            with (root / name).open("rb") as src:
                src.seek(at)
                while n:
                    buf = src.read(min(4 * 1024**2, n))
                    assert buf
                    dst.write(buf)
                    whole.update(buf)
                    n -= len(buf)
    assert tmp.stat().st_size == 8 + len(encoded) + offset
    tmp.rename(path)
    print(path, len(target), offset, whole.hexdigest(), round(time.time() - start, 1), "s", flush=True)


if __name__ == "__main__":
    for i in range(4):
        select(
            [n for n in files if n.startswith(base + "layers." + str(i) + ".")],
            out / f"layer{i}.safetensors",
        )
