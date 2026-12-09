import csv
import io
import math
import random
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import ee
import numpy as np


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.70, 21.80, 88.95, 22.05])
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)

image_count = images.size().getInfo()
print(f"Number of Sentinel-2 images found: {image_count}")
if image_count == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.select(["B2", "B3", "B4"]).median()
rgb_reflectance = composite.select(["B4", "B3", "B2"]).multiply(0.0001)
patch_download_image = rgb_reflectance

gmw_asset_id = "projects/sat-io/open-datasets/GMW/annual-extent/GMW_MNG_2020"
gmw_collection = ee.ImageCollection(gmw_asset_id).filterBounds(aoi)
gmw_image_count = gmw_collection.size().getInfo()
print(f"Number of GMW images found: {gmw_image_count}")
if gmw_image_count == 0:
    raise RuntimeError(
        f"No Global Mangrove Watch images found in Earth Engine asset "
        f"{gmw_asset_id!r} for the AOI."
    )

mangrove_mask = (
    gmw_collection.median()
    .select("b1")
    .eq(1)
    .unmask(0, sameFootprint=False)
    .rename("mangrove")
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
target_patch_count = 225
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


def add_mangrove_fraction(feature):
    feature = ee.Feature(feature)
    fraction = mangrove_mask.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        crs=projection,
        scale=pixel_size_m,
        maxPixels=10000,
    ).get("mangrove")
    return feature.set("mangrove_fraction", fraction)


def filtered_patch_features(features):
    return (
        ee.FeatureCollection(features)
        .filter(ee.Filter.eq("pixel_width", patch_size_px))
        .filter(ee.Filter.eq("pixel_height", patch_size_px))
        .filter(ee.Filter.eq("area_m2", patch_size_m**2))
        .map(add_mangrove_fraction)
        .filter(ee.Filter.notNull(["mangrove_fraction"]))
    )


chunk_size = 300
chunk_count = math.ceil(len(grid_features) / chunk_size)
patch_features = []
for chunk_index in range(chunk_count):
    start = chunk_index * chunk_size
    chunk = grid_features[start : start + chunk_size]
    patch_features.extend(filtered_patch_features(chunk).getInfo()["features"])
    print(f"Processed grid chunk {chunk_index + 1}/{chunk_count}")

if not patch_features:
    raise RuntimeError("No valid Sentinel-2 and GMW patches found for the AOI.")

random.Random(42).shuffle(patch_features)
patches_dir = Path(__file__).resolve().parent / "patches32_mangrove"
valid_patches = []
class_counts = {"mangrove": 0, "non-mangrove": 0}

for feature in patch_features:
    properties = feature["properties"]
    mangrove_fraction = float(properties["mangrove_fraction"])
    if mangrove_fraction > 0.7:
        label = "mangrove"
    elif mangrove_fraction < 0.1:
        label = "non-mangrove"
    else:
        continue

    if class_counts[label] >= target_patch_count:
        continue

    patch_geometry = ee.Geometry(feature["geometry"])
    patch_id = properties["patch_id"]
    downloaded = None
    for attempt in range(5):
        try:
            download_url = patch_download_image.getDownloadURL(
                {
                    "region": patch_geometry,
                    "dimensions": f"{patch_size_px}x{patch_size_px}",
                    "crs": "EPSG:32645",
                    "format": "NPY",
                }
            )
            with urlopen(download_url) as response:
                downloaded = np.load(io.BytesIO(response.read()), allow_pickle=False)
            break
        except HTTPError as error:
            if not 500 <= error.code < 600:
                print(f"Warning: skipping patch {patch_id} after HTTP {error.code}.")
                break
            if attempt == 4:
                print(
                    f"Warning: skipping patch {patch_id} after 5 HTTP "
                    f"{error.code} errors."
                )
                break
            time.sleep(2 ** (attempt + 1))

    if downloaded is None:
        continue

    if downloaded.dtype.names is not None:
        missing_bands = {"B4", "B3", "B2"} - set(downloaded.dtype.names)
        if missing_bands:
            raise ValueError(
                f"Downloaded patch is missing bands: {sorted(missing_bands)}"
            )
        patch_array = np.stack(
            [downloaded[band] for band in ("B4", "B3", "B2")],
            axis=-1,
        )
    elif downloaded.ndim == 3 and downloaded.shape[-1] == 3:
        patch_array = downloaded
    else:
        raise ValueError(f"Unexpected downloaded patch shape: {downloaded.shape}")

    if patch_array.shape != (patch_size_px, patch_size_px, 3):
        continue
    patch_array = np.asarray(patch_array, dtype=np.float32)
    if not np.isfinite(patch_array).all():
        continue

    valid_patches.append(
        {
            "array": patch_array,
            "mangrove_fraction": mangrove_fraction,
            "label": label,
        }
    )
    class_counts[label] += 1
    print(
        f"Patch {patch_id}: mangrove_fraction={mangrove_fraction:.4f}, "
        f"label={label}"
    )
    if all(count >= target_patch_count for count in class_counts.values()):
        break

for label, count in class_counts.items():
    print(f"{label} patches after download: {count}")
    if count < target_patch_count:
        print(
            f"Warning: target of {target_patch_count} {label} patches "
            f"was not met; accepted {count}."
        )

if not valid_patches:
    raise RuntimeError("No clean 32x32 RGB patches found for the AOI.")

patches_dir.mkdir(parents=True, exist_ok=True)
records = []
for index, patch in enumerate(valid_patches, start=1):
    filename = f"patch_{index:04d}.npy"
    np.save(patches_dir / filename, patch["array"], allow_pickle=False)
    records.append(
        {
            "filename": filename,
            "mangrove_fraction": patch["mangrove_fraction"],
            "label": patch["label"],
        }
    )

retained_filenames = {record["filename"] for record in records}
for old_patch in patches_dir.glob("patch_*.npy"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "mangrove_fraction", "label"],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"Total clean patches: {len(records)}")
