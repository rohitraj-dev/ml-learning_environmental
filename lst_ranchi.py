import ee
import geemap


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
if image_count == 0:
    raise RuntimeError("No Landsat 8 images found for the Ranchi AOI and date range.")

composite = images.median()
lst_celsius = (
    composite.select("ST_B10")
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename("LST_C")
)

statistics = lst_celsius.reduceRegion(
    reducer=ee.Reducer.minMax().combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True,
    ),
    geometry=aoi,
    scale=30,
    maxPixels=1e9,
).getInfo()
print(f"Minimum LST: {statistics['LST_C_min']:.2f} °C")
print(f"Maximum LST: {statistics['LST_C_max']:.2f} °C")
print(f"Mean LST: {statistics['LST_C_mean']:.2f} °C")

lst_map = geemap.Map(center=[23.3441, 85.3096], zoom=10)
lst_map.addLayer(
    lst_celsius,
    {"min": 10, "max": 45, "palette": ["blue", "yellow", "red"]},
    "Land Surface Temperature (°C)",
)
lst_map.to_html("lst_ranchi_map.html")
