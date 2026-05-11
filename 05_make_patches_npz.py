import os
import numpy as np
import rasterio
from rasterio.windows import Window
import random
import shutil

STACK = r"AOI_outputs\stack_prepost_10band_AOI.tif"
MASK  = r"AOI_outputs\weak_change_mask_AOI.tif"

# OUTPUT FOLDER - Changed to C: drive
OUT_DIR = r"C:\forest_dataset\dataset_npz_v2"

PATCH = 256
STRIDE = 256
VAL_RATIO = 0.2

# BALANCING PARAMETERS
POS_FRAC_THRESHOLD = 0.03   # >=3% pixels changed => POSITIVE
POS_KEEP_PROB = 1.0         # keep all positives
NEG_KEEP_PROB = 0.70        # keep 70% negatives

random.seed(42)
np.random.seed(42)

def ensure_dirs():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUT_DIR, split), exist_ok=True)

def free_gb(path):
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)

def save_npz(split, idx, x, y):
    out = os.path.join(OUT_DIR, split, f"sample_{idx:07d}.npz")
    # store x as float16 to reduce size
    np.savez_compressed(out, x=x.astype(np.float16), y=y.astype(np.uint8))

ensure_dirs()

root_drive = os.path.splitdrive(OUT_DIR)[0] + "\\"
print("="*70)
print("CREATING TRAINING DATASET")
print("="*70)
print(f"Output folder: {OUT_DIR}")
print(f"Free space (GB): {round(free_gb(root_drive), 2)} on {root_drive}")
print("="*70)

with rasterio.open(STACK) as xs, rasterio.open(MASK) as ys:
    if xs.width != ys.width or xs.height != ys.height:
        raise SystemExit("❌ Stack and mask sizes differ. Check inputs.")

    print(f"\nImage size: {xs.width} x {xs.height}")
    print(f"Number of bands: {xs.count}")
    print(f"Patch size: {PATCH}x{PATCH}")
    print(f"Stride: {STRIDE}")
    print(f"\nStarting extraction...\n")

    idx = 0
    kept = 0
    pos_kept = 0
    neg_kept = 0

    for row in range(0, xs.height - PATCH + 1, STRIDE):
        for col in range(0, xs.width - PATCH + 1, STRIDE):
            if free_gb(root_drive) < 10.0:
                raise SystemExit("❌ Disk free space < 10GB. Stop. Free space or change drive.")

            w = Window(col, row, PATCH, PATCH)

            # read mask patch first (cheap)
            y = ys.read(1, window=w)
            pos_frac = float((y > 0).mean())
            is_pos = pos_frac >= POS_FRAC_THRESHOLD

            keep_prob = POS_KEEP_PROB if is_pos else NEG_KEEP_PROB
            if random.random() > keep_prob:
                continue

            # read image patch (8 bands for your data)
            x = xs.read(window=w)

            # skip nodata-heavy tiles
            if np.mean(x == 0) > 0.95:
                continue

            # normalize + cast
            x = (x.astype(np.float32) / 10000.0)
            y = (y > 0).astype(np.uint8)

            split = "val" if random.random() < VAL_RATIO else "train"
            save_npz(split, idx, x, y)

            kept += 1
            if is_pos:
                pos_kept += 1
            else:
                neg_kept += 1

            if kept % 200 == 0:
                print(f"✅ saved {kept} samples | pos={pos_kept} neg={neg_kept} | free_space={round(free_gb(root_drive), 1)}GB")

            idx += 1

print("\n" + "="*70)
print("✅ DATASET CREATION COMPLETE!")
print("="*70)
print(f"Total saved: {kept}")
print(f"Positive samples: {pos_kept}")
print(f"Negative samples: {neg_kept}")
print(f"Output folder: {OUT_DIR}")
print(f"  - Training: {OUT_DIR}\\train\\")
print(f"  - Validation: {OUT_DIR}\\val\\")
print("="*70)