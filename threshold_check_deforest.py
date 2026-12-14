from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([85.25, 22.00, 85.40, 22.20])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")


def seasonal_composite(start_date, end_date):
    images = (
        collection.filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = images.size().getInfo()
    print(f"{start_date[:4]} image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {start_date[:4]}.")
    return images.median()


composite_2017 = seasonal_composite("2017-10-01", "2018-01-01")
composite_2023 = seasonal_composite("2023-10-01", "2024-01-01")


def calculate_ndvi(composite):
    return composite.expression(
        "(nir - red) / (nir + red)",
        {"nir": composite.select("B8"), "red": composite.select("B4")},
    ).rename("NDVI")


ndvi_diff = calculate_ndvi(composite_2023).subtract(
    calculate_ndvi(composite_2017)
).rename("NDVI_diff")

sampled_pixels = ndvi_diff.sample(
    region=aoi,
    scale=30,
    numPixels=4_000,
    seed=42,
    dropNulls=True,
    geometries=False,
    tileScale=4,
).getInfo()
values = np.fromiter(
    (feature["properties"]["NDVI_diff"] for feature in sampled_pixels["features"]),
    dtype=float,
)
if values.size == 0:
    raise RuntimeError("No valid NDVI difference pixels were sampled.")

percentiles = np.percentile(values, [10, 33, 50, 66, 90])
print(f"Sampled pixels: {values.size}")
print(f"Minimum: {values.min():.4f}")
print(f"Maximum: {values.max():.4f}")
print(f"Mean: {values.mean():.4f}")
print(f"Standard deviation: {values.std():.4f}")
for percentile, value in zip([10, 33, 50, 66, 90], percentiles):
    print(f"{percentile}th percentile: {value:.4f}")

plt.hist(values, bins=50, color="forestgreen", edgecolor="white")
plt.axvline(0, color="black", linestyle="--", linewidth=1)
plt.title("Sampled NDVI Difference (2023 - 2017)")
plt.xlabel("NDVI difference")
plt.ylabel("Pixel count")
plt.tight_layout()
output_path = Path(__file__).resolve().parent / "ndvi_diff_histogram.png"
plt.savefig(output_path, dpi=150)
plt.close()
print(f"Saved histogram to: {output_path}")
