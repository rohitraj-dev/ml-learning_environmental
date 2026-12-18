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

image_count = images.size().getInfo()
print(f"Number of Sentinel-2 images found: {image_count}")
if image_count == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.median()
thumbnail_params = {
    "bands": ["B4", "B3", "B2"],
    "min": 0,
    "max": 3000,
    "region": aoi,
    "dimensions": 1024,
    "format": "png",
}

executor = ThreadPoolExecutor(max_workers=1)
future = executor.submit(composite.getThumbURL, thumbnail_params)
try:
    thumbnail_url = future.result(timeout=30)
except TimeoutError:
    future.cancel()
    raise
finally:
    executor.shutdown(wait=False)

print(f"RGB thumbnail URL: {thumbnail_url}")
