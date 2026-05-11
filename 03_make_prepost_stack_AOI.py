# 03_make_prepost_stack_AOI.py
import os
import zipfile
import tempfile

import geopandas as gpd
from shapely.ops import unary_union

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling


# -----------------------------
# INPUTS (edit if needed)
# -----------------------------
AOI_KMZ = "PT_Circle_FBL_kml.kmz"  # or "AP FBL.kmz"

PRE_FILES = [
    "t44pkb_20200218.img",
    "t44pkc_20200218.img",
    "t44plb_20200218.img",
    "t44plc_20200218.img",
    "t44qld_20200218.img",
]
POST_FILES = [
    "t44pkb_20240207.img",
    "t44pkc_20240207.img",
    "t44plb_20240207.img",
    "t44plc_20240207.img",
    "t44qld_20240207.img",
]

OUT_DIR = "AOI_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Low-disk output settings
GTIFF_COMMON = dict(
    driver="GTiff",
    compress="DEFLATE",   # or "LZW"
    predictor=2,
    tiled=True,
    blockxsize=512,
    blockysize=512,
    bigtiff="IF_SAFER",
)

# -----------------------------
# AOI: read geometry from KMZ
# -----------------------------
def read_aoi_from_kmz(kmz_path):
    if not os.path.exists(kmz_path):
        raise FileNotFoundError(f"AOI KMZ not found: {kmz_path}")

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(kmz_path, "r") as z:
            z.extractall(tmp)

        kml_files = []
        for root, _, files in os.walk(tmp):
            for f in files:
                if f.lower().endswith(".kml"):
                    kml_files.append(os.path.join(root, f))

        if not kml_files:
            raise RuntimeError("No .kml found inside the KMZ.")

        kml_path = kml_files[0]
        gdf = gpd.read_file(kml_path)

        geom = unary_union(gdf.geometry)
        return geom, gdf.crs  # often EPSG:4326


# -----------------------------
# Clip one raster to AOI polygon
# -----------------------------
def clip_raster_to_aoi(img_path, aoi_geom, aoi_crs, out_path):
    with rasterio.open(img_path) as src:
        # Project AOI into raster CRS
        aoi_series = gpd.GeoSeries([aoi_geom], crs=aoi_crs).to_crs(src.crs)
        geom_proj = aoi_series.iloc[0]

        out_image, out_transform = mask(
            src, [geom_proj], crop=True, all_touched=True
        )

        out_meta = src.meta.copy()
        out_meta.update(
            **GTIFF_COMMON,
            height=out_image.shape[1],
            width=out_image.shape[2],
            transform=out_transform,
            count=out_image.shape[0],
        )

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(out_image)

    print("✅ Clipped:", out_path)
    return out_path


# -----------------------------
# Mosaic clipped rasters (same date)
# -----------------------------
def mosaic_tifs(tif_paths, out_path):
    srcs = [rasterio.open(p) for p in tif_paths]
    try:
        m, t = merge(srcs)
        meta = srcs[0].meta.copy()
        meta.update(
            **GTIFF_COMMON,
            height=m.shape[1],
            width=m.shape[2],
            transform=t,
            count=m.shape[0],
        )

        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(m)

        print("✅ Mosaic written:", out_path)
        return out_path
    finally:
        for s in srcs:
            s.close()


# -----------------------------
# Reproject/match one raster to reference grid
# -----------------------------
def match_to_reference(src_path, ref_path, out_path):
    with rasterio.open(ref_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height

    with rasterio.open(src_path) as src:
        out_meta = src.meta.copy()
        out_meta.update(
            **GTIFF_COMMON,
            crs=ref_crs,
            transform=ref_transform,
            width=ref_width,
            height=ref_height,
        )

        dst_arr = np.zeros((src.count, ref_height, ref_width), dtype=src.dtypes[0])

        for b in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, b),
                destination=dst_arr[b - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=Resampling.nearest,  # keep uint16 clean
            )

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(dst_arr)

    print("✅ Matched to reference grid:", out_path)
    return out_path


# -----------------------------
# MAIN
# -----------------------------
print("Reading AOI from KMZ...")
aoi_geom, aoi_crs = read_aoi_from_kmz(AOI_KMZ)
print("✅ AOI loaded from:", AOI_KMZ)

# Clip PRE tiles
pre_clips = []
for f in PRE_FILES:
    if not os.path.exists(f):
        raise FileNotFoundError(f"Missing PRE file: {f}")
    out = os.path.join(OUT_DIR, os.path.splitext(f)[0] + "_AOI.tif")
    pre_clips.append(clip_raster_to_aoi(f, aoi_geom, aoi_crs, out))

# Clip POST tile(s)
post_clips = []
for f in POST_FILES:
    if not os.path.exists(f):
        raise FileNotFoundError(f"Missing POST file: {f}")
    out = os.path.join(OUT_DIR, os.path.splitext(f)[0] + "_AOI.tif")
    post_clips.append(clip_raster_to_aoi(f, aoi_geom, aoi_crs, out))

# Mosaic PRE (multiple tiles) and POST (could be single)
PRE_AOI = os.path.join(OUT_DIR, "PRE_AOI.tif")
POST_AOI = os.path.join(OUT_DIR, "POST_AOI.tif")

PRE_AOI = mosaic_tifs(pre_clips, PRE_AOI)
POST_AOI = mosaic_tifs(post_clips, POST_AOI)

# Match POST to PRE grid (very important for stacking)
POST_MATCH = os.path.join(OUT_DIR, "POST_AOI_matched_to_PRE.tif")
POST_MATCH = match_to_reference(POST_AOI, PRE_AOI, POST_MATCH)

# Create final 10-band stack: PRE(5) + POST(5)
with rasterio.open(PRE_AOI) as pre, rasterio.open(POST_MATCH) as post:
    pre_arr = pre.read()
    post_arr = post.read()

    if pre_arr.shape[1:] != post_arr.shape[1:]:
        raise RuntimeError("PRE and POST shapes still differ after matching. Check AOI/CRS.")

    stack = np.concatenate([pre_arr, post_arr], axis=0)  # (10, H, W)

    meta = pre.meta.copy()
    meta.update(**GTIFF_COMMON, count=stack.shape[0])

STACK_OUT = os.path.join(OUT_DIR, "stack_prepost_10band_AOI.tif")
with rasterio.open(STACK_OUT, "w", **meta) as dst:
    dst.write(stack)

print("✅ Final stack created:", STACK_OUT)
print("Stack shape:", stack.shape)
