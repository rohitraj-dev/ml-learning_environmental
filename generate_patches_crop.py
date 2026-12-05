import csv
import io
import math
from pathlib import Path
from urllib.request import urlopen

import ee
from PIL import Image


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([84.515, 23.015, 84.585, 23.085])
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

composite = images.select(["B2", "B3", "B4", "B8"]).median()
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
rgb_reflectance = composite.select(["B4", "B3", "B2"]).multiply(0.0001)
patch_statistics = ndvi.addBands(rgb_reflectance)
rgb_visualized = rgb_reflectance.visualize(
    bands=["B4", "B3", "B2"],
    min=0,
    max=0.3,
)

projection = ee.Projection("EPSG:32645")
aoi_projected = aoi.transform(projection, maxError=1)
bounds = aoi_projected.bounds(maxError=1, proj=projection).coordinates().getInfo()[0]
x_min = min(point[0] for point in bounds)
y_min = min(point[1] for point in bounds)
x_max = max(point[0] for point in bounds)
y_max = max(point[1] for point in bounds)

patch_size_px = 32
pixel_size_m = 10
patch_size_m = patch_size_px * pixel_size_m
column_count = math.ceil((x_max - x_min) / patch_size_m)
row_count = math.ceil((y_max - y_min) / patch_size_m)
grid_features = []


def patch_dimensions(patch):
    patch_bounds = ee.List(
        patch.bounds(maxError=1, proj=projection).coordinates().get(0)
    )
    bottom_left = ee.List(patch_bounds.get(0))
    bottom_right = ee.List(patch_bounds.get(1))
    top_right = ee.List(patch_bounds.get(2))
    return ee.Dictionary(
        {
            "pixel_width": ee.Number(bottom_right.get(0))
            .subtract(ee.Number(bottom_left.get(0)))
            .divide(pixel_size_m)
            .round(),
            "pixel_height": ee.Number(top_right.get(1))
            .subtract(ee.Number(bottom_right.get(1)))
            .divide(pixel_size_m)
            .round(),
        }
    )


for row in range(row_count):
    for column in range(column_count):
        left = x_min + column * patch_size_m
        bottom = y_min + row * patch_size_m
        right = min(left + patch_size_m, x_max)
        top = min(bottom + patch_size_m, y_max)
        cell = ee.Geometry.Rectangle(
            [left, bottom, right, top],
            proj=projection,
            geodesic=False,
        )
        patch = cell.intersection(aoi_projected, maxError=1)
        patch_area = patch.area(maxError=1, proj=projection)
        pixel_dimensions = ee.Dictionary(
            ee.Algorithms.If(
                patch_area.gt(0),
                patch_dimensions(patch),
                ee.Dictionary({"pixel_width": -1, "pixel_height": -1}),
            )
        )
        grid_features.append(
            ee.Feature(
                patch,
                {
                    "patch_id": row * column_count + column + 1,
                    "area_m2": patch_area,
                    "pixel_width": pixel_dimensions.get("pixel_width"),
                    "pixel_height": pixel_dimensions.get("pixel_height"),
                },
            )
        )


def add_patch_means(feature):
    feature = ee.Feature(feature)
    means = patch_statistics.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        crs=projection,
        scale=pixel_size_m,
        maxPixels=10000,
    )
    return feature.set(
        {
            "mean_ndvi": means.get("NDVI"),
            "mean_B4": means.get("B4"),
            "mean_B3": means.get("B3"),
            "mean_B2": means.get("B2"),
        }
    )


statistic_names = ["mean_ndvi", "mean_B4", "mean_B3", "mean_B2"]


def filtered_patch_features(features):
    return (
        ee.FeatureCollection(features)
        .filter(ee.Filter.eq("pixel_width", patch_size_px))
        .filter(ee.Filter.eq("pixel_height", patch_size_px))
        .filter(ee.Filter.eq("area_m2", patch_size_m**2))
        .map(add_patch_means)
        .filter(ee.Filter.notNull(statistic_names))
    )


chunk_size = 300
chunk_count = math.ceil(len(grid_features) / chunk_size)
patch_features = []
for chunk_index in range(chunk_count):
    start = chunk_index * chunk_size
    chunk = grid_features[start : start + chunk_size]
    patch_features.extend(filtered_patch_features(chunk).getInfo()["features"])
    print(f"Processed chunk {chunk_index + 1}/{chunk_count}")

if not patch_features:
    raise RuntimeError("No valid Sentinel-2 patches found for the AOI.")


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    return ordered[lower_index] * (1 - fraction) + ordered[upper_index] * fraction


patches_dir = Path(__file__).resolve().parent / "patches32_crop"
valid_patches = []

for feature in patch_features:
    properties = feature["properties"]
    patch_values = {
        name: float(properties[name])
        for name in statistic_names
    }
    patch_geometry = ee.Geometry(feature["geometry"])
    thumbnail_url = rgb_visualized.getThumbURL(
        {
            "region": patch_geometry,
            "dimensions": f"{patch_size_px}x{patch_size_px}",
            "crs": "EPSG:32645",
            "format": "png",
        }
    )
    with urlopen(thumbnail_url) as response:
        image_bytes = response.read()

    with Image.open(io.BytesIO(image_bytes)) as image:
        if image.size != (patch_size_px, patch_size_px):
            continue
        output = io.BytesIO()
        image.convert("RGB").save(output, format="PNG")

    valid_patches.append(
        {
            **patch_values,
            "image_bytes": output.getvalue(),
        }
    )

if not valid_patches:
    raise RuntimeError("No 32x32 patches found for the AOI.")

mean_ndvi_values = [patch["mean_ndvi"] for patch in valid_patches]
p33 = percentile(mean_ndvi_values, 33)
p66 = percentile(mean_ndvi_values, 66)

patches_dir.mkdir(parents=True, exist_ok=True)
records = []
class_counts = {"stressed": 0, "moderate": 0, "healthy": 0}

for index, patch in enumerate(valid_patches, start=1):
    mean_ndvi = patch["mean_ndvi"]
    if mean_ndvi < p33:
        label = "stressed"
    elif mean_ndvi > p66:
        label = "healthy"
    else:
        label = "moderate"

    filename = f"patch_{index:04d}.png"
    (patches_dir / filename).write_bytes(patch["image_bytes"])
    records.append(
        {
            "filename": filename,
            "mean_ndvi": mean_ndvi,
            "mean_B4": patch["mean_B4"],
            "mean_B3": patch["mean_B3"],
            "mean_B2": patch["mean_B2"],
            "label": label,
        }
    )
    class_counts[label] += 1

retained_filenames = {record["filename"] for record in records}
for old_patch in patches_dir.glob("patch_*.png"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "mean_ndvi", "mean_B4", "mean_B3", "mean_B2", "label"],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"Excluded grid cells: {len(grid_features) - len(valid_patches)}")
print(f"Total patch count: {len(records)}")
print("Class distribution:")
for label in ("stressed", "moderate", "healthy"):
    print(f"  {label}: {class_counts[label]}")
