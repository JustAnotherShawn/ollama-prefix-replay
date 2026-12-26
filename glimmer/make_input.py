from core import features
from pathlib import Path
import hashlib

for name in ["vision", "text"]:
    x = features(2340, name == "vision")
    p = Path("weights") / (name + ".f32")
    x.astype("<f4").tofile(p)
    print(name, x.shape, hashlib.sha256(p.read_bytes()).hexdigest())
