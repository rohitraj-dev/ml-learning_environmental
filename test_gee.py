import ee


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([85.2, 23.3, 85.4, 23.45])

images = (
    ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    .filterBounds(aoi)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUD_COVER", 20))
)

image_count = images.size().getInfo()
print(f"Number of images found: {image_count}")

if image_count:
    first_image = ee.Image(images.sort("system:time_start").first())
    first_date = ee.Date(first_image.get("system:time_start")).format("YYYY-MM-dd").getInfo()
    print(f"First image date: {first_date}")
