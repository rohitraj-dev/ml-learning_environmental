import csv
import io
import math
from pathlib import Path
from urllib.request import urlopen

import ee
from PIL import Image

from uhi_dataset import create_splits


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
rgb_reflectance = (
    composite.select(["SR_B4", "SR_B3", "SR_B2"])
    .multiply(0.0000275)
    .add(-0.2)
)
rgb_visualized = rgb_reflectance.visualize(
    bands=["SR_B4", "SR_B3", "SR_B2"],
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
pixel_size_m = 30
patch_size_m = patch_size_px * pixel_size_m
column_count = math.ceil((x_max - x_min) / patch_size_m)
row_count = math.ceil((y_max - y_min) / patch_size_m)
grid_features = []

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
        patch_bounds = ee.List(
            patch.bounds(maxError=1, proj=projection).coordinates().get(0)
        )
        bottom_left = ee.List(patch_bounds.get(0))
        bottom_right = ee.List(patch_bounds.get(1))
        top_right = ee.List(patch_bounds.get(2))
        pixel_width = (
            ee.Number(bottom_right.get(0))
            .subtract(ee.Number(bottom_left.get(0)))
            .divide(pixel_size_m)
            .round()
        )
        pixel_height = (
            ee.Number(top_right.get(1))
            .subtract(ee.Number(bottom_right.get(1)))
            .divide(pixel_size_m)
            .round()
        )
        grid_features.append(
            ee.Feature(
                patch,
                {
                    "patch_id": row * column_count + column + 1,
                    "area_m2": patch.area(maxError=1, proj=projection),
                    "pixel_width": pixel_width,
                    "pixel_height": pixel_height,
                },
            )
        )


def add_patch_mean(feature):
    feature = ee.Feature(feature)
    mean_lst = lst_celsius.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        crs=projection,
        scale=30,
        maxPixels=4096,
    ).get("LST_C")
    return feature.set("mean_lst", mean_lst)


patch_features = (
    ee.FeatureCollection(grid_features)
    .filter(ee.Filter.eq("pixel_width", patch_size_px))
    .filter(ee.Filter.eq("pixel_height", patch_size_px))
    .filter(ee.Filter.eq("area_m2", patch_size_m**2))
    .map(add_patch_mean)
    .filter(ee.Filter.notNull(["mean_lst"]))
    .getInfo()["features"]
)
if not patch_features:
    raise RuntimeError("No valid LST patches found for the Ranchi AOI.")


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    return ordered[lower_index] * (1 - fraction) + ordered[upper_index] * fraction


patches_dir = Path(__file__).resolve().parent / "patches32"
valid_patches = []

for feature in patch_features:
    mean_lst = float(feature["properties"]["mean_lst"])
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

    valid_patches.append({"mean_lst": mean_lst, "image_bytes": image_bytes})

if not valid_patches:
    raise RuntimeError("No 32x32 patches found for the Ranchi AOI.")

mean_values = [patch["mean_lst"] for patch in valid_patches]
p33 = percentile(mean_values, 33)
p66 = percentile(mean_values, 66)

patches_dir.mkdir(parents=True, exist_ok=True)
records = []
class_counts = {"hot": 0, "normal": 0, "cool": 0}

for index, patch in enumerate(valid_patches, start=1):
    mean_lst = patch["mean_lst"]
    if mean_lst < p33:
        label = "cool"
    elif mean_lst > p66:
        label = "hot"
    else:
        label = "normal"

    filename = f"patch_{index:04d}.png"
    (patches_dir / filename).write_bytes(patch["image_bytes"])

    records.append(
        {
            "filename": filename,
            "mean_lst": mean_lst,
            "label": label,
        }
    )
    class_counts[label] += 1

retained_filenames = {record["filename"] for record in records}
for old_patch in patches_dir.glob("patch_*.png"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=["filename", "mean_lst", "label"])
    writer.writeheader()
    writer.writerows(records)

create_splits(patches_dir)

print(f"Excluded grid cells: {len(grid_features) - len(valid_patches)}")
print(f"Total patch count: {len(records)}")
print("Class distribution:")
for label in ("hot", "normal", "cool"):
    print(f"  {label}: {class_counts[label]}")
