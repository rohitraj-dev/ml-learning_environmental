from pathlib import Path

import ee
import geemap


ee.Initialize(project="ml-learning-env")

aoi_bounds = [85.20, 23.40, 85.32, 23.50]
aoi = ee.Geometry.Rectangle(aoi_bounds)
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

image_count = images.size().getInfo()
print(f"Number of images found: {image_count}")
if image_count == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.select(["B3", "B8"]).median()
ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
statistics = ndwi.reduceRegion(
    reducer=ee.Reducer.minMax().combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True,
    ),
    geometry=aoi,
    scale=10,
    maxPixels=1e8,
    tileScale=4,
).getInfo()
print(f"Minimum NDWI: {statistics['NDWI_min']:.4f}")
print(f"Maximum NDWI: {statistics['NDWI_max']:.4f}")
print(f"Mean NDWI: {statistics['NDWI_mean']:.4f}")

ndwi_map = geemap.Map(center=[23.45, 85.26], zoom=11)
ndwi_map.addLayer(
    ndwi,
    {"min": -1, "max": 1, "palette": ["8c510a", "f5f5f5", "2166ac"]},
    "NDWI",
)
ndwi_map.to_html(str(Path(__file__).resolve().parent / "ndwi_water_map.html"))
