import os
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from PIL import Image
import simplekml

BASE_DIR = "/teamspace/studios/this_studio/.lightning_studio/bestt/AOI_outputs"

ENC_MASK = f"{BASE_DIR}/encroachment_mask_ndvi.tif"
ENC_PROB = f"{BASE_DIR}/encroachment_prob_ndvi.tif"

OUT_PNG  = f"{BASE_DIR}/encroachment_overlay.png"
OUT_KMZ  = f"{BASE_DIR}/encroachment_overlay.kmz"

# downsample for preview speed (increase to 4/8 if huge)
DS = 4

def normalize01(x):
    x = np.nan_to_num(x, nan=0.0)
    x = np.clip(x, 0, 1)
    return x

def main():
    if not os.path.exists(ENC_MASK):
        raise FileNotFoundError(f"Missing: {ENC_MASK}")
    if not os.path.exists(ENC_PROB):
        raise FileNotFoundError(f"Missing: {ENC_PROB}")

    with rasterio.open(ENC_MASK) as msrc, rasterio.open(ENC_PROB) as psrc:
        mask = msrc.read(1)[::DS, ::DS]
        prob = psrc.read(1)[::DS, ::DS].astype(np.float32)

        prob = normalize01(prob)

        # Make RGBA overlay:
        # - red channel = probability
        # - alpha = mask * 180 (visible)
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        rgba[..., 0] = (prob * 255).astype(np.uint8)      # Red intensity by prob
        rgba[..., 3] = (mask > 0).astype(np.uint8) * 180  # Alpha only where mask==1

        Image.fromarray(rgba, mode="RGBA").save(OUT_PNG)
        print("✅ Saved PNG:", OUT_PNG)

        # KMZ georeference (ground overlay)
        b = msrc.bounds
        crs = msrc.crs
        # convert bounds to WGS84 for KMZ
        west, south, east, north = transform_bounds(crs, "EPSG:4326", b.left, b.bottom, b.right, b.top)

        kml = simplekml.Kml()
        go = kml.newgroundoverlay(name="Encroachment Overlay (NDVI filtered)")
        go.icon.href = os.path.basename(OUT_PNG)
        go.latlonbox.north = north
        go.latlonbox.south = south
        go.latlonbox.east  = east
        go.latlonbox.west  = west
        go.color = "ffffffff"  # fully visible (alpha handled in PNG)

        # save KMZ with PNG packed inside
        kml.savekmz(OUT_KMZ)
        print("✅ Saved KMZ:", OUT_KMZ)

if __name__ == "__main__":
    main()
