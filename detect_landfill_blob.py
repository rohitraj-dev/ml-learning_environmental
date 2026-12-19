import json
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


ee.Initialize(project="ml-learning-env")

AOI_BOUNDS = [77.316, 28.618, 77.332, 28.630]
AOI = ee.Geometry.Rectangle(AOI_BOUNDS)
OUTPUT_PATH = Path(__file__).resolve().parent / "landfill_blob_detection.png"
MASK_PATH = Path(__file__).resolve().parent / "landfill_mask.npy"
MASK_META_PATH = Path(__file__).resolve().parent / "landfill_mask_meta.json"

collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)
print("Image collection size in detect_landfill_blob.py:", collection.size().getInfo())
if collection.size().getInfo() == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

native_proj = collection.first().select("B4").projection()

composite = (
    collection.select(["B2", "B3", "B4", "B8", "B11"]).median()
    .reproject(native_proj)
)

ndvi = composite.expression(
    "(NIR - RED) / (NIR + RED)",
    {"NIR": composite.select("B8"), "RED": composite.select("B4")},
).rename("NDVI")
bsi = composite.expression(
    "((SWIR + RED) - (NIR + BLUE)) / "
    "((SWIR + RED) + (NIR + BLUE))",
    {
        "SWIR": composite.select("B11"),
        "RED": composite.select("B4"),
        "NIR": composite.select("B8"),
        "BLUE": composite.select("B2"),
    },
).rename("BSI")

rgb = composite.select(["B4", "B3", "B2"])
sampled = (
    rgb.addBands([ndvi, bsi])
    .reproject(native_proj)
    .sampleRectangle(region=AOI, defaultValue=0, properties=[])
    .getInfo()
)

print("Sampled keys:", list(sampled.keys()))
rgb_array = np.stack(
    [
        np.asarray(sampled["properties"][band], dtype=float)
        for band in ("B4", "B3", "B2")
    ],
    axis=-1,
)
print("B4 shape:", np.asarray(sampled["properties"]["B4"]).shape)
print("B4 raw type:", type(sampled["properties"]["B4"]))
ndvi_array = np.asarray(sampled["properties"]["NDVI"], dtype=float)
bsi_array = np.asarray(sampled["properties"]["BSI"], dtype=float)
if rgb_array.shape[:2] != ndvi_array.shape or ndvi_array.shape != bsi_array.shape:
    raise RuntimeError("Sampled RGB, NDVI, and BSI arrays do not have matching shapes.")

mask = (
    np.isfinite(ndvi_array)
    & np.isfinite(bsi_array)
    & (ndvi_array < 0.15)
    & (bsi_array > 0.0)
)
print(
    "NDVI min/max/mean:",
    np.nanmin(ndvi_array),
    np.nanmax(ndvi_array),
    np.nanmean(ndvi_array),
)
print(
    "BSI min/max/mean:",
    np.nanmin(bsi_array),
    np.nanmax(bsi_array),
    np.nanmean(bsi_array),
)
print("Mask true pixel count:", np.sum(mask))

opened_mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)), iterations=3)
labels, component_count = ndimage.label(opened_mask, structure=np.ones((3, 3), dtype=int))
print(f"Number of components found: {component_count}")

largest_mask = np.zeros(mask.shape, dtype=bool)
if component_count:
    counts = np.bincount(labels.ravel(), minlength=component_count + 1)[1:]
    largest_id = np.argmax(counts) + 1
    largest_mask = labels == largest_id

    component_rows, component_columns = np.where(largest_mask)
    row_min, row_max = component_rows.min(), component_rows.max() + 1
    column_min, column_max = component_columns.min(), component_columns.max() + 1
    print(f"Largest component size: {int(largest_mask.sum())} pixels")
    print(
        "Largest component bounding box "
        f"(rows [{row_min}, {row_max}), columns [{column_min}, {column_max}))"
    )
else:
    print("Largest component size: 0 pixels")
    print("Largest component bounding box: none")

np.save(MASK_PATH, largest_mask.astype(bool))
with MASK_META_PATH.open("w", encoding="utf-8") as metadata_file:
    json.dump(
        {
            "aoi_bounds": AOI_BOUNDS,
            "mask_shape": list(largest_mask.shape),
            "scale": 10,
        },
        metadata_file,
        indent=2,
    )
print(f"Saved mask to: {MASK_PATH}")
print(f"Saved mask metadata to: {MASK_META_PATH}")

rgb_display = np.clip(rgb_array / 3000.0, 0, 1)
red_overlay = np.zeros((*largest_mask.shape, 4), dtype=float)
red_overlay[largest_mask] = (1, 0, 0, 0.55)

figure, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(rgb_display)
axes[0].set_title("Sentinel-2 True Color RGB")
axes[1].imshow(mask, cmap="gray")
axes[1].set_title("NDVI < 0.15 and BSI > 0")
axes[2].imshow(rgb_display)
axes[2].imshow(red_overlay)
axes[2].set_title("Largest Connected Component")
for axis in axes:
    axis.axis("off")

figure.tight_layout()
figure.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
plt.close(figure)
print(f"Saved figure to: {OUTPUT_PATH}")