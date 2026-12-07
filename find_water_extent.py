import ee


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([85.20, 23.40, 85.32, 23.50])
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
water_mask = ndwi.gt(0.1).selfMask().rename("water").toInt()
water_features = water_mask.reduceToVectors(
    reducer=ee.Reducer.countEvery(),
    geometry=aoi,
    scale=10,
    geometryType="polygon",
    eightConnected=False,
    maxPixels=1e8,
    tileScale=4,
)

if water_features.size().getInfo() == 0:
    raise RuntimeError("No water-mask pixels found for the AOI and date range.")

water_bounds = water_features.geometry().bounds(maxError=1)
buffered_bounds = water_bounds.buffer(1500, maxError=1).bounds(maxError=1)
coordinates = buffered_bounds.coordinates().getInfo()[0]
min_lon = min(point[0] for point in coordinates)
min_lat = min(point[1] for point in coordinates)
max_lon = max(point[0] for point in coordinates)
max_lat = max(point[1] for point in coordinates)

print(f"Buffered water bounding box: {[min_lon, min_lat, max_lon, max_lat]}")
