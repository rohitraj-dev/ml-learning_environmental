import ee


ee.Initialize(project="ml-learning-env")

aoi_bounds = [85.20, 23.40, 85.32, 23.50]
aoi = ee.Geometry.Rectangle(aoi_bounds)
print(
    "AOI bounding box [min longitude, min latitude, max longitude, max latitude]: "
    f"{aoi_bounds}"
)

images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

image_count = images.size().getInfo()
print(f"Number of images found: {image_count}")
