import os
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image

BASE = "/teamspace/studios/this_studio/.lightning_studio/bestt/AOI_outputs"
PROB = f"{BASE}/pred_change_prob.tif"
MASK = f"{BASE}/pred_change_mask.tif"
OUTP = f"{BASE}/preview_prob.png"
OUTM = f"{BASE}/preview_mask.png"

# downsample factor for preview (bigger = smaller image)
STEP = 10  # 10 => ~10x smaller

def to_png(path, out_png, mode="prob"):
    with rasterio.open(path) as src:
        arr = src.read(1)
        arr = arr[::STEP, ::STEP]

        if mode == "prob":
            # scale 0..1 to 0..255
            arr = np.clip(arr, 0, 1)
            img = (arr * 255).astype(np.uint8)
        else:
            img = (arr > 0).astype(np.uint8) * 255

        Image.fromarray(img).save(out_png)
        print("✅ Saved:", out_png)

if __name__ == "__main__":
    os.makedirs(BASE, exist_ok=True)
    to_png(PROB, OUTP, "prob")
    to_png(MASK, OUTM, "mask")
