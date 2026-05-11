# 04_make_weak_labels_AOI_lowram.py
import rasterio
import numpy as np

PRE = r"AOI_outputs\PRE_AOI.tif"
POST = r"AOI_outputs\POST_AOI_matched_to_PRE.tif"
OUT_MASK = r"AOI_outputs\weak_change_mask_AOI.tif"

# Band mapping (confirmed)
RED_BAND = 3  # Band 3 = Red
NIR_BAND = 4  # Band 4 = NIR

# Tune later if needed
NDVI_DROP_THRESHOLD = -0.20

# Process in tiles to avoid RAM issues
TILE = 1024  # you can reduce to 512 if still memory errors

COMPRESS_OPTS = dict(
    driver="GTiff",
    compress="DEFLATE",
    predictor=2,
    tiled=True,
    blockxsize=512,
    blockysize=512,
    bigtiff="IF_SAFER",
)

def ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)

with rasterio.open(PRE) as pre, rasterio.open(POST) as post:
    if (pre.width != post.width) or (pre.height != post.height):
        raise SystemExit("❌ PRE and POST sizes differ. Use POST_AOI_matched_to_PRE.tif as POST.")

    out_profile = pre.profile.copy()
    out_profile.update(**COMPRESS_OPTS, count=1, dtype="uint8")

    total_change = 0
    total_pixels = pre.width * pre.height

    with rasterio.open(OUT_MASK, "w", **out_profile) as dst:
        for row0 in range(0, pre.height, TILE):
            h = min(TILE, pre.height - row0)
            for col0 in range(0, pre.width, TILE):
                w = min(TILE, pre.width - col0)
                window = rasterio.windows.Window(col0, row0, w, h)

                # Read only Red and NIR bands for this window
                pre_red = pre.read(RED_BAND, window=window).astype(np.float32)
                pre_nir = pre.read(NIR_BAND, window=window).astype(np.float32)

                post_red = post.read(RED_BAND, window=window).astype(np.float32)
                post_nir = post.read(NIR_BAND, window=window).astype(np.float32)

                ndvi_pre = ndvi(pre_nir, pre_red)
                ndvi_post = ndvi(post_nir, post_red)
                ndvi_diff = ndvi_post - ndvi_pre

                mask = (ndvi_diff < NDVI_DROP_THRESHOLD).astype(np.uint8)

                dst.write(mask, 1, window=window)
                total_change += int(mask.sum())

                print(f"✅ Window row {row0}:{row0+h} col {col0}:{col0+w} | change={int(mask.sum())}")

print("✅ Saved:", OUT_MASK)
print("Threshold used:", NDVI_DROP_THRESHOLD)
print("Total change pixels:", total_change, "out of", total_pixels)
