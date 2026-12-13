import datetime
from pathlib import Path
from urllib.request import urlopen

import ee


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([85.25, 22.00, 85.40, 22.20])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")


def annual_composite(start_date, end_date):
    images = (
        collection.filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = images.size().getInfo()
    months = images.aggregate_array("system:time_start").getInfo()
    month_counts = {}
    for ts in months:
        m = datetime.datetime.utcfromtimestamp(ts / 1000).month
        month_counts[m] = month_counts.get(m, 0) + 1
    print(f"{start_date[:4]} month distribution: {dict(sorted(month_counts.items()))}")
    print(f"{start_date[:4]} image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {start_date[:4]}.")
    return images.median()


composite_2017 = annual_composite("2017-10-01", "2018-01-01")
composite_2023 = annual_composite("2023-10-01", "2024-01-01")

ndvi_2017 = composite_2017.expression(
    "(nir - red) / (nir + red)",
    {"nir": composite_2017.select("B8"), "red": composite_2017.select("B4")},
).rename("NDVI")
ndvi_2023 = composite_2023.expression(
    "(nir - red) / (nir + red)",
    {"nir": composite_2023.select("B8"), "red": composite_2023.select("B4")},
).rename("NDVI")
ndvi_diff = ndvi_2017.subtract(ndvi_2023).rename("NDVI_diff")

statistics = ndvi_diff.reduceRegion(
    reducer=ee.Reducer.minMax().combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True,
    ),
    geometry=aoi,
    scale=10,
    maxPixels=1e9,
    tileScale=4,
).getInfo()
print(f"NDVI diff minimum: {statistics['NDVI_diff_min']:.4f}")
print(f"NDVI diff maximum: {statistics['NDVI_diff_max']:.4f}")
print(f"NDVI diff mean: {statistics['NDVI_diff_mean']:.4f}")

histogram = ndvi_diff.reduceRegion(
    reducer=ee.Reducer.histogram(10),
    geometry=aoi,
    scale=30,
    maxPixels=1e9,
    tileScale=4,
).getInfo()
print(histogram)

thumbnail_url = ndvi_diff.getThumbURL(
    {
        "region": aoi,
        "dimensions": 1024,
        "min": -0.3,
        "max": 0.3,
        "palette": ["blue", "white", "red"],
        "format": "png",
    }
)
output_path = Path(__file__).resolve().parent / "ndvi_diff_2017_2023.png"
with urlopen(thumbnail_url) as response:
    output_path.write_bytes(response.read())

print(f"Thumbnail URL: {thumbnail_url}")
print(f"Saved NDVI difference thumbnail to: {output_path}")