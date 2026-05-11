# convert_to_kml.py - Create KML for Google Earth
import geopandas as gpd

print("Converting GeoJSON to KML for Google Earth...")

# Read the GeoJSON
gdf = gpd.read_file("AOI_outputs\\vector_report\\encroachment_polygons.geojson")

# Convert to WGS84 (required for KML)
gdf = gdf.to_crs("EPSG:4326")

# Add a description for each polygon
gdf["description"] = gdf.apply(
    lambda row: f"Area: {row['area_ha']:.2f} hectares<br>Location: {row['centroid_lat']:.6f}, {row['centroid_lon']:.6f}", 
    axis=1
)

# Add a name for each polygon
gdf["name"] = gdf.apply(lambda row: f"Site #{row['poly_id']} ({row['area_ha']:.2f} ha)", axis=1)

# Save as KML
output_kml = "AOI_outputs\\vector_report\\encroachment_map.kml"
gdf.to_file(output_kml, driver="KML")

print(f"✅ KML file created: {output_kml}")
print("\n📍 HOW TO VIEW:")
print("1. Open Google Earth Pro (free download)")
print("2. File → Open → Select encroachment_map.kml")
print("3. You'll see all encroachment areas in red")
print("4. Click any area to see its size and coordinates")