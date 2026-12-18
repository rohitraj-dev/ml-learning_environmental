import concurrent.futures
import csv
import io
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([77.00, 9.15, 77.55, 9.65])
images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi)
    .filterDate("2024-01-01", "2024-04-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)


def get_info_with_timeout(ee_object, timeout=30):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(ee_object.getInfo)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        future.cancel()
        raise
    finally:
        executor.shutdown(wait=False)


image_count = get_info_with_timeout(images.size())
if image_count == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

sentinel = images.select(["B4", "B3", "B2", "B8"]).median()
ndvi = sentinel.normalizedDifference(["B8", "B4"]).rename("NDVI")
composite = sentinel.select(["B4", "B3", "B2"]).addBands(ndvi)

patch_size_px = 32
pixel_size_m = 10
half_patch_size_m = patch_size_px * pixel_size_m / 2
projection = ee.Projection("EPSG:32643")

sample_points = composite.sample(
    region=aoi,
    scale=pixel_size_m,
    numPixels=600,
    geometries=True,
    seed=42,
)


def make_patch_feature(feature):
    feature = ee.Feature(feature)
    projected_point = feature.geometry().transform(projection, maxError=1)
    coordinates = ee.List(projected_point.coordinates())
    x = ee.Number(coordinates.get(0))
    y = ee.Number(coordinates.get(1))
    patch_geometry = ee.Geometry.Rectangle(
        [
            x.subtract(half_patch_size_m),
            y.subtract(half_patch_size_m),
            x.add(half_patch_size_m),
            y.add(half_patch_size_m),
        ],
        proj=projection,
        geodesic=False,
    )
    return ee.Feature(patch_geometry, {"NDVI": feature.get("NDVI")})


patch_features = sample_points.map(make_patch_feature)
print(
    "Fetching patch features started at "
    f"{datetime.now().astimezone().isoformat(timespec='seconds')}"
)
start_time = time.perf_counter()
patch_feature_data = get_info_with_timeout(patch_features, timeout=120)["features"]
elapsed_seconds = time.perf_counter() - start_time
print(
    "Fetched patch features at "
    f"{datetime.now().astimezone().isoformat(timespec='seconds')}; "
    f"elapsed {elapsed_seconds:.2f} seconds"
)
if not patch_feature_data:
    raise RuntimeError("No valid sample points were generated for the AOI.")

rgb_uint8 = (
    composite.select(["B4", "B3", "B2"])
    .divide(10000)
    .clamp(0, 1)
    .multiply(255)
    .round()
    .toUint8()
)
patches_to_save = []


def download_patch(patch_geometry):
    download_url = rgb_uint8.getDownloadURL(
        {
            "region": patch_geometry,
            "dimensions": f"{patch_size_px}x{patch_size_px}",
            "crs": "EPSG:32643",
            "format": "NPY",
        }
    )
    with urlopen(download_url, timeout=30) as response:
        downloaded = np.load(io.BytesIO(response.read()), allow_pickle=False)

    if downloaded.dtype.names is not None:
        missing_bands = {"B4", "B3", "B2"} - set(downloaded.dtype.names)
        if missing_bands:
            raise ValueError(
                f"Downloaded patch is missing bands: {sorted(missing_bands)}"
            )
        rgb = np.stack(
            [downloaded[band] for band in ("B4", "B3", "B2")],
            axis=-1,
        )
    elif downloaded.shape == (patch_size_px, patch_size_px, 3):
        rgb = downloaded
    else:
        raise ValueError(f"Unexpected downloaded patch shape: {downloaded.shape}")

    if rgb.shape != (patch_size_px, patch_size_px, 3):
        raise ValueError(f"Unexpected RGB patch shape: {rgb.shape}")
    return np.asarray(rgb, dtype=np.uint8)


executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
try:
    for batch_start in range(0, len(patch_feature_data), 4):
        batch = patch_feature_data[batch_start : batch_start + 4]
        batch_futures = [
            (
                feature,
                executor.submit(
                    download_patch,
                    ee.Geometry(feature["geometry"]),
                ),
            )
            for feature in batch
        ]
        for feature, future in batch_futures:
            patch_id = len(patches_to_save) + 1
            try:
                rgb = future.result(timeout=30)
            except concurrent.futures.TimeoutError as error:
                future.cancel()
                raise TimeoutError(
                    f"Timed out downloading patch {patch_id} after 30 seconds."
                ) from error

            properties = feature["properties"]
            ndvi_value = float(properties["NDVI"])
            if not np.isfinite(ndvi_value):
                raise ValueError(f"Sample {patch_id} has a non-finite NDVI value.")
            label = int(ndvi_value > 0.5)
            patches_to_save.append(
                {
                    "filename": f"patch_{patch_id:04d}.npy",
                    "label": label,
                    "ndvi_value": ndvi_value,
                    "rgb": rgb,
                }
            )
        print(
            f"Downloaded patches "
            f"{batch_start + 1}-{batch_start + len(batch)}"
            f"/{len(patch_feature_data)}"
        )
finally:
    executor.shutdown(wait=False, cancel_futures=True)

patches_dir = Path(__file__).resolve().parent / "patches32_wildlife"
patches_dir.mkdir(parents=True, exist_ok=True)
label_counts = {0: 0, 1: 0}
with (patches_dir / "labels.csv").open(
    "w",
    newline="",
    encoding="utf-8",
) as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["filename", "label", "ndvi_value"])
    for patch in patches_to_save:
        np.save(
            patches_dir / patch["filename"],
            patch["rgb"],
            allow_pickle=False,
        )
        writer.writerow(
            [patch["filename"], patch["label"], patch["ndvi_value"]]
        )
        label_counts[patch["label"]] += 1

with (patches_dir / "label_map.json").open("w", encoding="utf-8") as json_file:
    json.dump({"0": "non-habitat", "1": "habitat"}, json_file, indent=2)
    json_file.write("\n")

print(
    "Label distribution: "
    f"0 (non-habitat)={label_counts[0]}, "
    f"1 (habitat)={label_counts[1]}"
)
