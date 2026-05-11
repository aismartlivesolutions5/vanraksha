import rasterio
import numpy as np
import glob

# pick ONE tile to analyze
sample = "t44pkb_20200218.img"

with rasterio.open(sample) as src:
    print("File:", sample, "Bands:", src.count)

    stats = []
    for i in range(1, src.count + 1):
        arr = src.read(i, window=((0, 2000), (0, 2000))).astype(np.float32)
        stats.append((i, float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())))
        print(f"Band {i}: mean={stats[-1][1]:.2f}, std={stats[-1][2]:.2f}, min={stats[-1][3]:.0f}, max={stats[-1][4]:.0f}")

print("\nHeuristic hint:")
print("- NIR usually has higher mean over vegetation than Red.")
print("- If one band mean is significantly higher, that may be NIR.")
