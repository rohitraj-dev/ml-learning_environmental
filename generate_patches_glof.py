import concurrent.futures
import csv
import io
import math
import random
import time
from pathlib import Path
from urllib.error import URLError, HTTPError
from urllib.request import urlopen

import ee
import numpy as np


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.15, 27.88, 88.22, 27.95])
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

composite = images.select(["B4", "B3", "B2", "B8"]).median()
ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
patch_download_image = composite.select(["B4", "B3", "B2"]).addBands(ndwi)


def get_patch_download_url(download_params):
    return patch_download_image.getDownloadURL(download_params)


seed = 42
sample_count = 1000
patch_size_px = 32
pixel_size_m = 10
patch_size_m = patch_size_px * pixel_size_m
half_patch_size_m = patch_size_m / 2
projection = ee.Projection("EPSG:32645")
random_points = ee.FeatureCollection.randomPoints(
    region=aoi,
    points=sample_count,
    seed=seed,
    maxError=1,
).toList(sample_count)


def make_patch(index):
    index = ee.Number(index)
    point = ee.Feature(random_points.get(index)).geometry()
    coordinates = ee.List(point.transform(projection, maxError=1).coordinates())
    x = ee.Number(coordinates.get(0))
    y = ee.Number(coordinates.get(1))
    patch = ee.Geometry.Rectangle(
        [
            x.subtract(half_patch_size_m),
            y.subtract(half_patch_size_m),
            x.add(half_patch_size_m),
            y.add(half_patch_size_m),
        ],
        proj=projection,
        geodesic=False,
    )
    return ee.Feature(patch, {"patch_id": index.add(1)})


chunk_size = 300
chunk_count = math.ceil(sample_count / chunk_size)
patch_features = []
for chunk_index in range(chunk_count):
    start = chunk_index * chunk_size
    end = min(start + chunk_size, sample_count)
    indices = ee.List.sequence(start, end - 1)
    chunk_features = ee.FeatureCollection(indices.map(make_patch))
    patch_features.extend(chunk_features.getInfo()["features"])
    print(f"Prepared patch chunk {chunk_index + 1}/{chunk_count}")

if not patch_features:
    raise RuntimeError("No random patch centers were generated for the AOI.")

patches_dir = Path(__file__).resolve().parent / "patches32_glof"
valid_patches = []
skipped_patch_ids = []
download_chunk_count = math.ceil(len(patch_features) / chunk_size)
processed_patch_count = 0
for chunk_index in range(download_chunk_count):
    start = chunk_index * chunk_size
    chunk = patch_features[start : start + chunk_size]
    for feature in chunk:
        processed_patch_count += 1
        if processed_patch_count % 50 == 0:
            print(f"Processing patch {processed_patch_count}/{sample_count}")
        patch_id = int(feature["properties"]["patch_id"])
        patch_geometry = ee.Geometry(feature["geometry"])
        downloaded = None
        for attempt in range(3):
            try:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    future = executor.submit(
                        get_patch_download_url,
                        {
                            "region": patch_geometry,
                            "dimensions": f"{patch_size_px}x{patch_size_px}",
                            "crs": "EPSG:32645",
                            "format": "NPY",
                        },
                    )
                    download_url = future.result(timeout=30)
                finally:
                    executor.shutdown(wait=False)
                with urlopen(download_url, timeout=30) as response:
                    downloaded = np.load(
                        io.BytesIO(response.read()),
                        allow_pickle=False,
                    )
                break
            except (
                concurrent.futures.TimeoutError,
                ee.EEException,
                HTTPError,
                URLError,
                TimeoutError,
                OSError,
                ValueError,
            ) as error:
                if attempt == 2:
                    print(
                        f"Warning: patch {patch_id} failed after 3 attempts: "
                        f"{error}"
                    )
                else:
                    time.sleep(1)

        if downloaded is None:
            skipped_patch_ids.append(patch_id)
            continue

        if downloaded.dtype.names is not None:
            missing_bands = {"B4", "B3", "B2", "NDWI"} - set(
                downloaded.dtype.names
            )
            if missing_bands:
                raise ValueError(
                    f"Downloaded patch {patch_id} is missing bands: "
                    f"{sorted(missing_bands)}"
                )
            rgb = np.stack(
                [downloaded[band] for band in ("B4", "B3", "B2")],
                axis=-1,
            )
            ndwi_band = downloaded["NDWI"]
        elif downloaded.ndim == 3 and downloaded.shape[-1] == 4:
            rgb = downloaded[..., :3]
            ndwi_band = downloaded[..., 3]
        else:
            raise ValueError(
                f"Unexpected downloaded patch shape: {downloaded.shape}"
            )

        if (
            rgb.shape != (patch_size_px, patch_size_px, 3)
            or ndwi_band.shape != (patch_size_px, patch_size_px)
        ):
            continue
        rgb = np.asarray(rgb, dtype=np.float32)
        ndwi_band = np.asarray(ndwi_band, dtype=np.float32)
        if not np.isfinite(rgb).all() or not np.isfinite(ndwi_band).all():
            continue

        mean_ndwi = float(np.mean(ndwi_band))
        max_ndwi = float(np.max(ndwi_band))
        label = "lake" if max_ndwi > 0.1 else "non-lake"
        valid_patches.append(
            {
                "patch_id": patch_id,
                "label": label,
                "mean_ndwi": mean_ndwi,
                "max_ndwi": max_ndwi,
                "rgb": rgb,
            }
        )
    print(f"Downloaded patch chunk {chunk_index + 1}/{download_chunk_count}")

print(f"Skipped patches after retries: {skipped_patch_ids}")

class_patches = {
    label: [patch for patch in valid_patches if patch["label"] == label]
    for label in ("lake", "non-lake")
}
balanced_count = min(len(class_patches["lake"]), len(class_patches["non-lake"]))
if balanced_count == 0:
    raise RuntimeError(
        "Could not balance patches: at least one class has no valid samples."
    )

rng = random.Random(seed)
balanced_patches = []
for patches in class_patches.values():
    rng.shuffle(patches)
    balanced_patches.extend(patches[:balanced_count])
balanced_patches.sort(key=lambda patch: patch["patch_id"])

patches_dir.mkdir(parents=True, exist_ok=True)
records = []
for patch in balanced_patches:
    patch_id = patch["patch_id"]
    np.save(
        patches_dir / f"patch_{patch_id:04d}.npy",
        patch["rgb"],
        allow_pickle=False,
    )
    records.append(
        {
            "patch_id": patch_id,
            "label": patch["label"],
            "mean_ndwi": patch["mean_ndwi"],
            "max_ndwi": patch["max_ndwi"],
        }
    )

retained_filenames = {
    f"patch_{record['patch_id']:04d}.npy" for record in records
}
for old_patch in patches_dir.glob("patch_*.npy"):
    if old_patch.name not in retained_filenames:
        old_patch.unlink()

with (patches_dir / "labels.csv").open(
    "w",
    newline="",
    encoding="utf-8",
) as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["patch_id", "label", "mean_ndwi", "max_ndwi"],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"Balanced patches per class: {balanced_count}")
print(f"Total patches saved: {len(records)}")
