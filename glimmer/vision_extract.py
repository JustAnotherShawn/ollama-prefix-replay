from extract import *

select([k for k in files if k.startswith("model.vision")], out / "vision.safetensors")
