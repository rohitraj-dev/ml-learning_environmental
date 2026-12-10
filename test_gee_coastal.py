import ee


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.00, 21.60, 88.20, 21.75])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")

images_2017 = (
    collection.filterBounds(aoi)
    .filterDate("2017-01-01", "2018-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)
print(f"2017 image count: {images_2017.size().getInfo()}")

images_2023 = (
    collection.filterBounds(aoi)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)
print(f"2023 image count: {images_2023.size().getInfo()}")
