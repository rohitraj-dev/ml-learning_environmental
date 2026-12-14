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

aoi = ee.Geometry.Rectangle([85.25, 22.00, 85.40, 22.20])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
composites_by_year = {}
rgb_by_year = {}

for year in (2017, 2023):
    images = (
        collection.filterBounds(aoi)
        .filterDate(f"{year}-10-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = images.size().getInfo()
    print(f"{year} Sentinel-2 image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {year}.")

    composite = images.median()
    composites_by_year[year] = composite
    rgb_by_year[year] = composite.select(["B4", "B3", "B2"]).multiply(0.0001)


def ndvi(composite):
    return composite.expression(
        "(nir - red) / (nir + red)",
        {"nir": composite.select("B8"), "red": composite.select("B4")},
    )


ndvi_2017 = ndvi(composites_by_year[2017])
ndvi_2023 = ndvi(composites_by_year[2023])
ndvi_difference = ndvi_2023.subtract(ndvi_2017).rename("NDVI_diff")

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
sampled_point_count = 600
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


sampling_rng = random.Random(42)
for sample_index in range(sampled_point_count):
    center_x = sampling_rng.uniform(x_min, x_max)
    center_y = sampling_rng.uniform(y_min, y_max)
    half_patch_size_m = patch_size_m / 2
    cell = ee.Geometry.Rectangle(
        [
            center_x - half_patch_size_m,
            center_y - half_patch_size_m,
            center_x + half_patch_size_m,
            center_y + half_patch_size_m,
        ],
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
                "patch_id": sample_index + 1,
                "area_m2": patch_area,
                "pixel_width": pixel_dimensions.get("pixel_width"),
                "pixel_height": pixel_dimensions.get("pixel_height"),
            },
        )
    )
print(f"Sampled {len(grid_features)} random patch centers.")


def add_patch_mean_difference(feature):
    feature = ee.Feature(feature)
    mean_diff = ndvi_difference.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        crs=projection,
        scale=pixel_size_m,
        maxPixels=4096,
    ).get("NDVI_diff")
    return feature.set("mean_diff", mean_diff)


def filtered_patch_features(features):
    return (
        ee.FeatureCollection(features)
        .filter(ee.Filter.eq("pixel_width", patch_size_px))
        .filter(ee.Filter.eq("pixel_height", patch_size_px))
        .filter(ee.Filter.eq("area_m2", patch_size_m**2))
        .map(add_patch_mean_difference)
        .filter(ee.Filter.notNull(["mean_diff"]))
    )


chunk_size = 300
chunk_count = math.ceil(len(grid_features) / chunk_size)
patch_features = []
for chunk_index in range(chunk_count):
    start = chunk_index * chunk_size
    chunk = grid_features[start : start + chunk_size]
    patch_features.extend(filtered_patch_features(chunk).getInfo()["features"])
    print(f"Processed grid chunk {chunk_index + 1}/{chunk_count}")
print(f"Full-size patches with valid mean NDVI difference: {len(patch_features)}")

class_labels = ("loss", "stable", "gain")
candidate_groups = {label: [] for label in class_labels}
for feature in patch_features:
    mean_diff = float(feature["properties"]["mean_diff"])
    if mean_diff < -0.0703:
        label = "loss"
    elif mean_diff > -0.0357:
        label = "gain"
    else:
        label = "stable"
    candidate_groups[label].append(feature)

for label in class_labels:
    random.Random(42).shuffle(candidate_groups[label])
    print(f"{label} candidates: {len(candidate_groups[label])}")

available_counts = [
    len(candidate_groups[label])
    for label in class_labels
    if candidate_groups[label]
]
target_per_class = min(available_counts, default=0)
if any(not candidate_groups[label] for label in class_labels):
    print("Warning: one or more classes have no candidates; balancing available classes.")

patches_by_class = {label: [] for label in class_labels}
for label in class_labels:
    for feature in candidate_groups[label]:
        if len(patches_by_class[label]) >= target_per_class:
            break

        properties = feature["properties"]
        patch_geometry = ee.Geometry(feature["geometry"])
        patch_id = properties["patch_id"]
        yearly_rgb = {}
        download_failed = False
        for year in (2017, 2023):
            downloaded = None
            for attempt in range(5):
                try:
                    download_url = rgb_by_year[year].getDownloadURL(
                        {
                            "region": patch_geometry,
                            "dimensions": f"{patch_size_px}x{patch_size_px}",
                            "crs": "EPSG:32645",
                            "format": "NPY",
                        }
                    )
                    with urlopen(download_url) as response:
                        downloaded = np.load(
                            io.BytesIO(response.read()),
                            allow_pickle=False,
                        )
                    break
                except HTTPError as error:
                    if not 500 <= error.code < 600:
                        print(
                            f"Warning: skipping patch {patch_id} after HTTP "
                            f"{error.code} for {year}."
                        )
                        break
                    if attempt == 4:
                        print(
                            f"Warning: skipping patch {patch_id} after 5 HTTP "
                            f"{error.code} errors for {year}."
                        )
                        break
                    time.sleep(2 ** (attempt + 1))

            if downloaded is None:
                download_failed = True
                break

            if downloaded.dtype.names is not None:
                missing_bands = {"B4", "B3", "B2"} - set(downloaded.dtype.names)
                if missing_bands:
                    raise ValueError(
                        f"Downloaded {year} patch is missing bands: "
                        f"{sorted(missing_bands)}"
                    )
                patch_array = np.stack(
                    [downloaded[band] for band in ("B4", "B3", "B2")],
                    axis=-1,
                )
            elif downloaded.ndim == 3 and downloaded.shape[-1] == 3:
                patch_array = downloaded
            else:
                raise ValueError(
                    f"Unexpected downloaded {year} patch shape: {downloaded.shape}"
                )

            if patch_array.shape != (patch_size_px, patch_size_px, 3):
                download_failed = True
                break
            yearly_rgb[year] = np.asarray(patch_array, dtype=np.float32)

        if download_failed:
            continue

        patch_array = np.concatenate(
            [yearly_rgb[2017], yearly_rgb[2023]],
            axis=-1,
        )
        if not np.isfinite(patch_array).all():
            continue

        patches_by_class[label].append(
            {
                "array": patch_array,
                "mean_diff": float(properties["mean_diff"]),
            }
        )

balanced_labels = [label for label in class_labels if candidate_groups[label]]
balanced_count = min(
    (len(patches_by_class[label]) for label in balanced_labels),
    default=0,
)
for label in class_labels:
    patches_by_class[label] = patches_by_class[label][:balanced_count]

patches_dir = Path(__file__).resolve().parent / "patches32_deforest"
patches_dir.mkdir(parents=True, exist_ok=True)
records = []
for label in class_labels:
    for patch in patches_by_class[label]:
        filename = f"patch_{len(records) + 1:04d}.npy"
        np.save(patches_dir / filename, patch["array"], allow_pickle=False)
        records.append(
            {
                "filename": filename,
                "mean_diff": patch["mean_diff"],
                "label": label,
            }
        )

if not records:
    raise RuntimeError("No balanced deforestation patches could be generated.")

retained_filenames = {record["filename"] for record in records}
for old_patch in patches_dir.glob("patch_*.npy"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "mean_diff", "label"],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"Balanced patches per available class: {balanced_count}")
print("Final class counts:")
for label in class_labels:
    print(f"  {label}: {len(patches_by_class[label])}")
