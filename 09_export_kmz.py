import os
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from PIL import Image
import zipfile

BASE_DIR = "/teamspace/studios/this_studio/.lightning_studio/bestt/AOI_outputs"
MASK_TIF = f"{BASE_DIR}/pred_change_mask.tif"      # binary change mask
OUT_PNG  = f"{BASE_DIR}/change_overlay.png"
OUT_KMZ  = f"{BASE_DIR}/change_overlay.kmz"

# PNG transparency + downsample for light KMZ
STEP = 4     # increase (8/10) if file gets too big
ALPHA = 180  # 0..255

def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    with rasterio.open(MASK_TIF) as src:
        mask = src.read(1)
        # treat nodata as 0
        if src.nodata is not None:
            mask = np.where(mask == src.nodata, 0, mask)

        # downsample for overlay
        mask_ds = mask[::STEP, ::STEP]

        # RGBA: red change pixels
        h, w = mask_ds.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = (mask_ds > 0) * 255  # R
        rgba[..., 3] = (mask_ds > 0) * ALPHA  # A

        Image.fromarray(rgba, mode="RGBA").save(OUT_PNG)

        # bounds -> WGS84 for KML
        bounds = src.bounds
        left, bottom, right, top = transform_bounds(src.crs, "EPSG:4326",
                                                   bounds.left, bounds.bottom,
                                                   bounds.right, bounds.top,
                                                   densify_pts=21)

    # KML referencing overlay image
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <GroundOverlay>
    <name>Change Mask Overlay</name>
    <Icon>
      <href>change_overlay.png</href>
    </Icon>
    <LatLonBox>
      <north>{top}</north>
      <south>{bottom}</south>
      <east>{right}</east>
      <west>{left}</west>
    </LatLonBox>
  </GroundOverlay>
</kml>
"""

    # Write KMZ (zip with KML + PNG)
    with zipfile.ZipFile(OUT_KMZ, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", kml)
        z.write(OUT_PNG, arcname="change_overlay.png")

    print("✅ Saved PNG:", OUT_PNG)
    print("✅ Saved KMZ:", OUT_KMZ)

if __name__ == "__main__":
    main()
