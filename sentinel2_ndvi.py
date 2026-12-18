from concurrent.futures import ThreadPoolExecutor, TimeoutError

import ee


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([77.10, 9.25, 77.45, 9.55])
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate("2024-01-01", "2024-04-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

composite = images.median()
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
ndvi_stats = ndvi.reduceRegion(
    reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), sharedInputs=True),
    geometry=aoi,
    scale=10,
    maxPixels=1e9,
).getInfo()

print(f"NDVI min: {ndvi_stats['NDVI_min']}")
print(f"NDVI max: {ndvi_stats['NDVI_max']}")
print(f"NDVI mean: {ndvi_stats['NDVI_mean']}")

thumbnail_params = {
    "min": -0.1,
    "max": 0.8,
    "palette": ["red", "yellow", "green"],
    "region": aoi,
    "dimensions": 1024,
    "format": "png",
}

executor = ThreadPoolExecutor(max_workers=1)
future = executor.submit(ndvi.getThumbURL, thumbnail_params)
try:
    thumbnail_url = future.result(timeout=30)
except TimeoutError:
    future.cancel()
    raise
finally:
    executor.shutdown(wait=False)

print(f"NDVI thumbnail URL: {thumbnail_url}")
