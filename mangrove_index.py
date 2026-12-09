from pathlib import Path

import ee
import geemap


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.70, 21.80, 88.95, 22.05])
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
ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")

statistics_reducer = ee.Reducer.minMax().combine(
    reducer2=ee.Reducer.mean(),
    sharedInputs=True,
)
for index_name, index_image in (("NDVI", ndvi), ("NDWI", ndwi)):
    statistics = index_image.reduceRegion(
        reducer=statistics_reducer,
        geometry=aoi,
        scale=1000,
        maxPixels=1e8,
        tileScale=4,
    ).getInfo()
    print(f"Minimum {index_name}: {statistics[f'{index_name}_min']:.4f}")
    print(f"Maximum {index_name}: {statistics[f'{index_name}_max']:.4f}")
    print(f"Mean {index_name}: {statistics[f'{index_name}_mean']:.4f}")

mangrove_map = geemap.Map(center=[21.925, 88.825], zoom=10)
mangrove_map.addLayer(
    ndvi,
    {"min": -1, "max": 1, "palette": ["red", "yellow", "green"]},
    "NDVI",
)
mangrove_map.addLayer(
    ndwi,
    {"min": -1, "max": 1, "palette": ["brown", "white", "blue"]},
    "NDWI",
)
mangrove_map.addLayer(
    composite.select(["B4", "B3", "B2"]),
    {"min": 0, "max": 3000},
    "Sentinel-2 True Color (B4/B3/B2)",
)
mangrove_map.to_html(
    str(Path(__file__).resolve().parent / "mangrove_index_map.html")
)
