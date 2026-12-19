import ee
import geemap


ee.Initialize(project='ml-learning-env')

AOI = ee.Geometry.Rectangle([77.316, 28.618, 77.332, 28.630])
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2023-12-31")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

image_count = images.size().getInfo()
print(f"Number of Sentinel-2 images found: {image_count}")

composite = images.median().select(["B4", "B3", "B2"])
geemap.get_image_thumbnail(
    composite,
    out_img="ghazipur_thumbnail.png",
    vis_params={"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000},
    dimensions=1024,
    region=AOI,
    format="png",
)
