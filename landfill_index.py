from pathlib import Path

import ee
import geemap


ee.Initialize(project="ml-learning-env")

AOI = ee.Geometry.Rectangle([77.316, 28.618, 77.332, 28.630])
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

image_count = images.size().getInfo()
print(f"Number of Sentinel-2 images found: {image_count}")
if image_count == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.select(["B2", "B3", "B4", "B8", "B11"]).median()
ndvi = composite.expression(
    "(NIR - RED) / (NIR + RED)",
    {"NIR": composite.select("B8"), "RED": composite.select("B4")},
).rename("NDVI")
bsi = composite.expression(
    "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
    {
        "SWIR": composite.select("B11"),
        "RED": composite.select("B4"),
        "NIR": composite.select("B8"),
        "BLUE": composite.select("B2"),
    },
).rename("BSI")

statistics_reducer = ee.Reducer.minMax().combine(
    reducer2=ee.Reducer.mean(),
    sharedInputs=True,
)
for index_name, index_image in (("NDVI", ndvi), ("BSI", bsi)):
    statistics = index_image.reduceRegion(
        reducer=statistics_reducer,
        geometry=AOI,
        scale=10,
        maxPixels=1e9,
    ).getInfo()
    print(f"Mean {index_name}: {statistics[f'{index_name}_mean']:.4f}")
    print(f"Minimum {index_name}: {statistics[f'{index_name}_min']:.4f}")
    print(f"Maximum {index_name}: {statistics[f'{index_name}_max']:.4f}")

landfill_map = geemap.Map(center=[28.624, 77.324], zoom=14)
landfill_map.addLayer(
    ndvi,
    {"min": -1, "max": 1, "palette": ["red", "yellow", "green"]},
    "NDVI",
)
landfill_map.addLayer(
    bsi,
    {"min": -1, "max": 1, "palette": ["blue", "white", "brown"]},
    "BSI",
)
landfill_map.addLayer(
    composite.select(["B4", "B3", "B2"]),
    {"min": 0, "max": 3000},
    "Sentinel-2 True Color (B4/B3/B2)",
)
landfill_map.to_html(
    str(Path(__file__).resolve().parent / "landfill_index_map.html")
)
