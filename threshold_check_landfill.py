from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


ee.Initialize(project="ml-learning-env")

AOI = ee.Geometry.Rectangle([77.29, 28.60, 77.35, 28.65])
PERCENTILES = (10, 33, 50, 66, 90)
OUTPUT_DIR = Path(__file__).resolve().parent

images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)
if images.size().getInfo() == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.select(["B2", "B4", "B8", "B11"]).median()
ndvi = composite.expression(
    "(NIR - RED) / (NIR + RED)",
    {"NIR": composite.select("B8"), "RED": composite.select("B4")},
).rename("NDVI")
bsi = composite.expression(
    "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
    {
        "SWIR": composite.select("B11"),
        "RED": composite.select("B4"),
        "NIR": composite.select("B8"),
        "BLUE": composite.select("B2"),
    },
).rename("BSI")

sampled_pixels = ndvi.addBands(bsi).sample(
    region=AOI,
    scale=10,
    numPixels=4_000,
    seed=42,
    dropNulls=True,
    geometries=False,
    tileScale=4,
).getInfo()
features = sampled_pixels["features"]
if not features:
    raise RuntimeError("No valid NDVI and BSI pixels were sampled.")

ndvi_values = np.fromiter(
    (feature["properties"]["NDVI"] for feature in features), dtype=float
)
bsi_values = np.fromiter(
    (feature["properties"]["BSI"] for feature in features), dtype=float
)
print(f"Sampled pixels: {len(features)}")

for index_name, values in (("NDVI", ndvi_values), ("BSI", bsi_values)):
    print(
        f"{index_name}: mean={values.mean():.4f}, "
        f"std={values.std():.4f}, min={values.min():.4f}, "
        f"max={values.max():.4f}"
    )
    for percentile, value in zip(PERCENTILES, np.percentile(values, PERCENTILES)):
        print(f"  {percentile}th percentile: {value:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(ndvi_values, bsi_values, s=8, alpha=0.35, edgecolors="none")
plt.title("Sampled Sentinel-2 NDVI vs BSI (2023)")
plt.xlabel("NDVI")
plt.ylabel("BSI")
plt.grid(alpha=0.2)
plt.tight_layout()
output_path = OUTPUT_DIR / "landfill_ndvi_bsi_scatter.png"
plt.savefig(output_path, dpi=150)
plt.close()
print(f"Saved scatter plot to: {output_path}")
