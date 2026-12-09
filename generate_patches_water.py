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

aoi = ee.Geometry.Rectangle([85.20, 23.40, 85.32, 23.50])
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

composite = images.select(["B3", "B8", "B4", "B2"]).median()
ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
rgb_reflectance = composite.select(["B4", "B3", "B2"]).multiply(0.0001)
patch_download_image = rgb_reflectance.addBands(
    composite.select("B8").multiply(0.0001)
).addBands(ndwi)
patch_statistics = ndwi.addBands(rgb_reflectance)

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

water_mask = ndwi.gt(0.1).selfMask().rename("water").toInt()
water_regions = water_mask.reduceToVectors(
    reducer=ee.Reducer.countEvery(),
    geometry=aoi_projected,
    crs=projection,
    scale=pixel_size_m,
    geometryType="polygon",
    maxPixels=1e8,
    tileScale=4,
)


def add_centroid_coordinates(feature):
    feature = ee.Feature(feature)
    centroid = feature.geometry().centroid(maxError=1, proj=projection)
    return feature.set("centroid_coords", centroid.coordinates())


water_centroid_coordinates = (
    water_regions.map(add_centroid_coordinates)
    .aggregate_array("centroid_coords")
    .getInfo()
)
if not water_centroid_coordinates:
    raise RuntimeError("No NDWI water regions found for the AOI.")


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
            "mean_ndwi": means.get("NDWI"),
            "mean_B4": means.get("B4"),
            "mean_B3": means.get("B3"),
            "mean_B2": means.get("B2"),
        }
    )


statistic_names = ["mean_ndwi", "mean_B4", "mean_B3", "mean_B2"]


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

mean_ndwi_values = np.array(
    [feature["properties"]["mean_ndwi"] for feature in patch_features],
    dtype=np.float64,
)
percentiles = np.percentile(mean_ndwi_values, [50, 75, 90, 95, 99])
print(
    "mean_ndwi distribution across all patch_features: "
    f"min={mean_ndwi_values.min():.6f}, "
    f"max={mean_ndwi_values.max():.6f}, "
    f"mean={mean_ndwi_values.mean():.6f}, "
    f"p50={percentiles[0]:.6f}, "
    f"p75={percentiles[1]:.6f}, "
    f"p90={percentiles[2]:.6f}, "
    f"p95={percentiles[3]:.6f}, "
    f"p99={percentiles[4]:.6f}"
)

random.Random(42).shuffle(patch_features)
patches_dir = Path(__file__).resolve().parent / "patches32_water"
valid_patches = []
non_water_features = [
    feature
    for feature in patch_features
    if float(feature["properties"]["mean_ndwi"]) <= 0.1
]

water_candidate_count = target_patch_count + 25
water_rng = random.Random(42)
if len(water_centroid_coordinates) >= water_candidate_count:
    selected_centroids = water_rng.sample(
        water_centroid_coordinates,
        water_candidate_count,
    )
else:
    selected_centroids = list(water_centroid_coordinates)
    while len(selected_centroids) < water_candidate_count:
        x, y = water_rng.choice(water_centroid_coordinates)
        jitter_m = pixel_size_m * 4
        selected_centroids.append(
            (
                x + water_rng.uniform(-jitter_m, jitter_m),
                y + water_rng.uniform(-jitter_m, jitter_m),
            )
        )

water_patch_inputs = [
    ee.Feature(
        ee.Geometry.Rectangle(
            [
                x - patch_size_m / 2,
                y - patch_size_m / 2,
                x + patch_size_m / 2,
                y + patch_size_m / 2,
            ],
            proj=projection,
            geodesic=False,
        ),
        {"patch_id": f"water_{index:04d}"},
    )
    for index, (x, y) in enumerate(selected_centroids, start=1)
]
water_patch_features = []
water_chunk_count = math.ceil(len(water_patch_inputs) / chunk_size)
for chunk_index in range(water_chunk_count):
    start = chunk_index * chunk_size
    chunk = water_patch_inputs[start : start + chunk_size]
    water_patch_features.extend(
        ee.FeatureCollection(chunk)
        .map(add_patch_means)
        .filter(ee.Filter.notNull(statistic_names))
        .getInfo()["features"]
    )
    print(f"Processed water-centroid chunk {chunk_index + 1}/{water_chunk_count}")

download_candidates = [
    {"feature": feature, "label": "water"} for feature in water_patch_features
] + [
    {"feature": feature, "label": "non-water"} for feature in non_water_features
]
random.Random(42).shuffle(download_candidates)
class_counts = {"water": 0, "non-water": 0}

for candidate in download_candidates:
    if all(count >= target_patch_count for count in class_counts.values()):
        break
    intended_label = candidate["label"]
    if class_counts[intended_label] >= target_patch_count:
        continue
    feature = candidate["feature"]
    properties = feature["properties"]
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
                print(
                    f"Warning: skipping patch {patch_id} after HTTP {error.code}."
                )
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
        missing_bands = {"B4", "B3", "B2", "B8", "NDWI"} - set(
            downloaded.dtype.names
        )
        if missing_bands:
            raise ValueError(
                f"Downloaded patch is missing bands: {sorted(missing_bands)}"
            )
        patch_array = np.stack(
            [downloaded[band] for band in ("B4", "B3", "B2")],
            axis=-1,
        )
        ndwi_band = downloaded["NDWI"]
    elif downloaded.ndim == 3 and downloaded.shape[-1] == 5:
        patch_array = downloaded[..., :3]
        ndwi_band = downloaded[..., 4]
    else:
        raise ValueError(f"Unexpected downloaded patch shape: {downloaded.shape}")

    if patch_array.shape != (patch_size_px, patch_size_px, 3):
        continue
    patch_array = np.asarray(patch_array, dtype=np.float32)
    ndwi_band = np.asarray(ndwi_band, dtype=np.float32)
    if ndwi_band.shape != (patch_size_px, patch_size_px):
        continue
    if not np.isfinite(patch_array).all() or not np.isfinite(ndwi_band).all():
        continue

    mean_ndwi = float(np.mean(ndwi_band))
    max_ndwi = float(np.max(ndwi_band))
    label = "water" if max_ndwi > 0.1 else "non-water"
    print(
        f"Patch {patch_id}: mean_ndwi={mean_ndwi:.6f}, "
        f"max_ndwi={max_ndwi:.6f}, label={label}"
    )
    if label != intended_label:
        continue

    valid_patches.append(
        {
            "mean_ndwi": mean_ndwi,
            "max_ndwi": max_ndwi,
            "array": patch_array,
            "label": label,
        }
    )
    class_counts[label] += 1

print(f"Water patches after download: {class_counts['water']}")
print(f"Non-water patches after download: {class_counts['non-water']}")
for label, count in class_counts.items():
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
    mean_ndwi = patch["mean_ndwi"]
    max_ndwi = patch["max_ndwi"]
    label = patch["label"]
    filename = f"patch_{index:04d}.npy"
    np.save(patches_dir / filename, patch["array"], allow_pickle=False)
    records.append(
        {
            "filename": filename,
            "mean_ndwi": mean_ndwi,
            "max_ndwi": max_ndwi,
            "label": label,
        }
    )

retained_filenames = {record["filename"] for record in records}
for old_patch in patches_dir.glob("patch_*.npy"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "mean_ndwi", "max_ndwi", "label"],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"Total clean patches: {len(records)}")
