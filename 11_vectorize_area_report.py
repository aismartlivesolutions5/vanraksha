# 11_vectorize_area_report.py - SIMPLIFIED VERSION
import os
import csv
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, Polygon, MultiPolygon
import geopandas as gpd
from pyproj import Transformer

# =========================
# CONFIG
# =========================
BASE_DIR = "."  # Current directory

MASK_TIF = "AOI_outputs\\weak_change_mask_AOI.tif"   # ← Using the file you have
OUT_DIR  = "AOI_outputs\\vector_report"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_GEOJSON = os.path.join(OUT_DIR, "encroachment_polygons.geojson")
OUT_CSV     = os.path.join(OUT_DIR, "encroachment_area_report.csv")

# Remove tiny polygons (in hectares)
MIN_AREA_HA = 0.05   # 0.05 ha = 500 m²
SIMPLIFY_M  = 2.0    # Simplify boundaries by 2 meters

# =========================
# FUNCTIONS
# =========================
def polygonize_mask(mask_tif):
    """Convert mask pixels to polygons"""
    feats = []
    with rasterio.open(mask_tif) as src:
        mask = src.read(1)
        mask = (mask > 0).astype(np.uint8)

        transform = src.transform
        crs = src.crs

        print(f"Processing mask: {mask.shape}")
        print(f"Change pixels: {mask.sum()}")

        # Vectorize only where mask==1
        for geom, val in shapes(mask, mask=mask, transform=transform):
            if val != 1:
                continue
            g = shape(geom)

            # Fix invalid geometry
            if not g.is_valid:
                g = g.buffer(0)

            # Keep polygons only
            if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty:
                feats.append(g)

    gdf = gpd.GeoDataFrame({"geometry": feats}, crs=crs)
    return gdf

def add_area_and_centroids(gdf):
    """Calculate area in hectares and centroid coordinates"""
    # Area in hectares
    gdf["area_m2"] = gdf.geometry.area
    gdf["area_ha"] = gdf["area_m2"] / 10000.0

    # Centroid in source CRS first
    cent = gdf.geometry.centroid
    gdf["centroid_x"] = cent.x
    gdf["centroid_y"] = cent.y

    # Convert centroid to lat/lon (WGS84)
    transformer = Transformer.from_crs(gdf.crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(gdf["centroid_x"].values, gdf["centroid_y"].values)
    gdf["centroid_lon"] = lon
    gdf["centroid_lat"] = lat

    return gdf

def main():
    if not os.path.exists(MASK_TIF):
        raise FileNotFoundError(f"Mask not found: {MASK_TIF}")

    print("=" * 70)
    print("FOREST ENCROACHMENT ANALYSIS - VECTORIZING RESULTS")
    print("=" * 70)
    print(f"\n✅ Reading mask: {MASK_TIF}")
    
    gdf = polygonize_mask(MASK_TIF)

    if len(gdf) == 0:
        print("\n⚠️ No polygons found (mask may be empty).")
        return

    print(f"✅ Extracted {len(gdf)} polygons")

    # Optional simplify (in meters)
    if SIMPLIFY_M and SIMPLIFY_M > 0:
        print(f"✅ Simplifying boundaries by {SIMPLIFY_M}m...")
        gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_M, preserve_topology=True)

    gdf = add_area_and_centroids(gdf)

    # Filter tiny polygons
    before = len(gdf)
    gdf = gdf[gdf["area_ha"] >= MIN_AREA_HA].copy()
    after = len(gdf)
    print(f"✅ Filtered: {before} → {after} polygons (removed < {MIN_AREA_HA} ha)")

    if after == 0:
        print(f"\n⚠️ All polygons removed by MIN_AREA_HA={MIN_AREA_HA} filter.")
        print("   Try reducing MIN_AREA_HA if you want to keep smaller areas.")
        return

    # Add id and sort by area
    gdf = gdf.reset_index(drop=True)
    gdf["poly_id"] = np.arange(1, len(gdf) + 1)
    gdf = gdf.sort_values("area_ha", ascending=False).reset_index(drop=True)

    # Save GeoJSON
    gdf_out = gdf[["poly_id", "area_ha", "centroid_lat", "centroid_lon", "geometry"]].copy()
    gdf_out.to_file(OUT_GEOJSON, driver="GeoJSON")
    print(f"✅ Saved GeoJSON: {OUT_GEOJSON}")

    # Save CSV report
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["poly_id", "area_ha", "centroid_lat", "centroid_lon"])
        for _, r in gdf_out.iterrows():
            w.writerow([int(r["poly_id"]), float(r["area_ha"]), 
                       float(r["centroid_lat"]), float(r["centroid_lon"])])
    print(f"✅ Saved CSV: {OUT_CSV}")

    # Summary
    total_ha = float(gdf_out["area_ha"].sum())
    print("\n" + "=" * 70)
    print("📊 ENCROACHMENT SUMMARY")
    print("=" * 70)
    print(f"\n🚨 TOTAL ENCROACHMENT AREA: {total_ha:.2f} hectares")
    print(f"   Number of distinct areas: {len(gdf_out)}")
    print(f"\n📍 Top 10 largest encroachment areas:\n")
    
    top10 = gdf_out[["poly_id", "area_ha", "centroid_lat", "centroid_lon"]].head(10)
    print(top10.to_string(index=False))
    
    print("\n" + "=" * 70)
    print("✅ NEXT STEPS:")
    print("=" * 70)
    print("\n1. Open the GeoJSON file in QGIS or Google Earth Pro")
    print("2. Check the CSV for coordinates of each encroachment")
    print("3. Use coordinates for field verification")
    print(f"\nFiles saved in: {OUT_DIR}")

if __name__ == "__main__":
    main()