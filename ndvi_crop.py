from pathlib import Path

import ee
import geemap


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([83.8, 22.1, 85.3, 23.5])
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

composite = images.select(["B2", "B3", "B4", "B8"]).median()
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
statistics = ndvi.reduceRegion(
    reducer=ee.Reducer.minMax().combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True,
    ),
    geometry=aoi,
    scale=1000,
    maxPixels=1e8,
    tileScale=4,
).getInfo()
print(f"Minimum NDVI: {statistics['NDVI_min']:.4f}")
print(f"Maximum NDVI: {statistics['NDVI_max']:.4f}")
print(f"Mean NDVI: {statistics['NDVI_mean']:.4f}")

ndvi_map = geemap.Map(center=[22.8, 84.55], zoom=8)
ndvi_map.addLayer(
    ndvi,
    {"min": -1, "max": 1, "palette": ["red", "yellow", "green"]},
    "NDVI",
)
ndvi_map.addLayer(
    composite.select(["B4", "B3", "B2"]),
    {"min": 0, "max": 3000},
    "Sentinel-2 True Color (B4/B3/B2)",
)
ndvi_map.to_html(str(Path(__file__).resolve().parent / "ndvi_crop_map.html"))
