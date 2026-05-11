import os
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

# ===================== CONFIG =====================
BASE_DIR = "/teamspace/studios/this_studio/.lightning_studio/bestt"

# Your 10-band stack (PRE 5 bands + POST 5 bands)
STACK_TIF = f"{BASE_DIR}/AOI_outputs/AOI_outputs/stack_prepost_10band_AOI.tif"

# Your model outputs
PROB_TIF  = f"{BASE_DIR}/AOI_outputs/pred_change_prob.tif"   # float32 0..1
MASK_TIF  = f"{BASE_DIR}/AOI_outputs/pred_change_mask.tif"   # uint8 0/1

# Output (filtered)
OUT_ENC_MASK = f"{BASE_DIR}/AOI_outputs/encroachment_mask_ndvi.tif"
OUT_ENC_PROB = f"{BASE_DIR}/AOI_outputs/encroachment_prob_ndvi.tif"

# Bands mapping (your stack: PRE bands 1..5, POST bands 6..10)
# You earlier guessed: Band5 looks like NIR, Band3/4 could be Red.
# Update these if you confirm different mapping.
PRE_RED = 3
PRE_NIR = 5
POST_RED = PRE_RED + 5
POST_NIR = PRE_NIR + 5

# thresholds
MODEL_PROB_THR = 0.50   # change probability threshold if using PROB
NDVI_PRE_MIN   = 0.35   # vegetation threshold (pre must be green)
NDVI_DROP_MIN  = 0.20   # NDVI must drop by this much (loss)

# scaling
BAND_SCALE = 10000.0    # Sentinel reflectance scaling

# processing tile
TILE = 1024  # safe for CPU/GPU RAM, can increase to 2048 if fast machine

# choose input source for change trigger: "prob" or "mask"
CHANGE_SOURCE = "prob"   # "prob" recommended
# ==================================================


def ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)


def main():
    # pick change trigger raster
    if CHANGE_SOURCE == "prob":
        change_path = PROB_TIF
        if not os.path.exists(change_path):
            raise FileNotFoundError(f"Missing PROB_TIF: {change_path}")
    else:
        change_path = MASK_TIF
        if not os.path.exists(change_path):
            raise FileNotFoundError(f"Missing MASK_TIF: {change_path}")

    if not os.path.exists(STACK_TIF):
        raise FileNotFoundError(f"Missing STACK_TIF: {STACK_TIF}")

    os.makedirs(os.path.dirname(OUT_ENC_MASK), exist_ok=True)

    with rasterio.open(STACK_TIF) as st, rasterio.open(change_path) as ch:
        assert st.width == ch.width and st.height == ch.height, "Stack and change raster size mismatch"
        prof = st.profile.copy()

        # output profiles
        out_mask_prof = prof.copy()
        out_mask_prof.update(
            count=1, dtype="uint8",
            compress="DEFLATE", predictor=2,
            tiled=True, blockxsize=512, blockysize=512,
            bigtiff="IF_SAFER"
        )

        out_prob_prof = prof.copy()
        out_prob_prof.update(
            count=1, dtype="float32",
            compress="DEFLATE", predictor=2,
            tiled=True, blockxsize=512, blockysize=512,
            bigtiff="IF_SAFER"
        )

        with rasterio.open(OUT_ENC_MASK, "w", **out_mask_prof) as dst_m, \
             rasterio.open(OUT_ENC_PROB, "w", **out_prob_prof) as dst_p:

            for row0 in tqdm(range(0, st.height, TILE), desc="NDVI filter rows"):
                h = min(TILE, st.height - row0)
                for col0 in range(0, st.width, TILE):
                    w = min(TILE, st.width - col0)
                    win = Window(col0, row0, w, h)

                    # read required bands from stack
                    pre_red  = st.read(PRE_RED, window=win).astype(np.float32) / BAND_SCALE
                    pre_nir  = st.read(PRE_NIR, window=win).astype(np.float32) / BAND_SCALE
                    post_red = st.read(POST_RED, window=win).astype(np.float32) / BAND_SCALE
                    post_nir = st.read(POST_NIR, window=win).astype(np.float32) / BAND_SCALE

                    ndvi_pre  = ndvi(pre_nir, pre_red)
                    ndvi_post = ndvi(post_nir, post_red)
                    ndvi_drop = ndvi_pre - ndvi_post  # positive means vegetation decreased

                    # model change trigger
                    if CHANGE_SOURCE == "prob":
                        prob = ch.read(1, window=win).astype(np.float32)
                        model_change = (prob >= MODEL_PROB_THR)
                        base_prob = prob
                    else:
                        m = ch.read(1, window=win)
                        model_change = (m > 0)
                        base_prob = model_change.astype(np.float32)

                    # NDVI vegetation-loss logic
                    veg_before = (ndvi_pre >= NDVI_PRE_MIN)
                    lost_enough = (ndvi_drop >= NDVI_DROP_MIN)

                    enc = (model_change & veg_before & lost_enough).astype(np.uint8)

                    # encroachment probability = base_prob * NDVI drop strength (optional)
                    # clamp ndvi_drop to [0,1] for scaling
                    drop_strength = np.clip(ndvi_drop, 0, 1).astype(np.float32)
                    enc_prob = (base_prob * drop_strength).astype(np.float32)
                    enc_prob[enc == 0] = 0.0

                    dst_m.write(enc, 1, window=win)
                    dst_p.write(enc_prob, 1, window=win)

    print("✅ Saved filtered encroachment mask:", OUT_ENC_MASK)
    print("✅ Saved filtered encroachment prob:", OUT_ENC_PROB)
    print("\nIf result is empty or too noisy, tune:")
    print(f"  NDVI_PRE_MIN={NDVI_PRE_MIN}, NDVI_DROP_MIN={NDVI_DROP_MIN}, MODEL_PROB_THR={MODEL_PROB_THR}")
    print("Also verify PRE_RED/PRE_NIR band mapping.")


if __name__ == "__main__":
    main()
