"""Build local Safetensors files, one per decoder layer, from official BF16 shards."""
from extract import out, base, files, select
select([base+"norm.weight"],out/"norm.safetensors")
for i in range(52):
    keys=[k for k in files if k.startswith(base+f"layers.{i}.")]
    assert len(keys)==12
    select(keys,out/f"layer{i}.safetensors")
select(["lm_head.weight"],out/"head.safetensors")
