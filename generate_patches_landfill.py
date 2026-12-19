import csv
import json
from pathlib import Path

import ee
import numpy as np
from sklearn.model_selection import train_test_split


AOI_BOUNDS = [77.316, 28.618, 77.332, 28.630]
PATCH_SIZE = 32
STRIDE = 16
OUTPUT_DIR = Path(__file__).resolve().parent / "patches32_landfill"
MASK_PATH = Path(__file__).resolve().parent / "landfill_mask.npy"


def fetch_arrays():
    ee.Initialize(project="ml-learning-env")
    aoi = ee.Geometry.Rectangle(AOI_BOUNDS)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    if collection.size().getInfo() == 0:
        raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

    native_proj = collection.first().select("B4").projection()
    composite = (
        collection.select(["B2", "B3", "B4", "B8", "B11"])
        .median()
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

    sampled = (
        composite.select(["B4", "B3", "B2"])
        .addBands([ndvi, bsi])
        .reproject(native_proj)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    properties = sampled["properties"]
    rgb_array = np.stack(
        [np.asarray(properties[band]) for band in ("B4", "B3", "B2")],
        axis=-1,
    )
    ndvi_array = np.asarray(properties["NDVI"], dtype=float)
    bsi_array = np.asarray(properties["BSI"], dtype=float)
    if rgb_array.shape[:2] != ndvi_array.shape or ndvi_array.shape != bsi_array.shape:
        raise RuntimeError("Sampled RGB, NDVI, and BSI arrays do not have matching shapes.")
    if not np.isfinite(rgb_array).all():
        raise ValueError("Sampled RGB array contains non-finite reflectance values.")
    if np.any(rgb_array < 0) or np.any(rgb_array > np.iinfo(np.uint16).max):
        raise ValueError("Sampled RGB values are outside the uint16 reflectance range.")
    return np.rint(rgb_array).astype(np.uint16), ndvi_array, bsi_array


def stratified_splits(records):
    train_records, remaining_records = train_test_split(
        records,
        test_size=0.30,
        random_state=42,
        stratify=[record["label"] for record in records],
    )
    val_records, test_records = train_test_split(
        remaining_records,
        test_size=0.50,
        random_state=42,
        stratify=[record["label"] for record in remaining_records],
    )
    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def main():
    rgb_array, ndvi_array, bsi_array = fetch_arrays()
    mask = np.load(MASK_PATH, allow_pickle=False)
    if mask.shape != ndvi_array.shape:
        raise ValueError(
            f"Landfill mask shape {mask.shape} does not match sampled grid "
            f"shape {ndvi_array.shape}."
        )
    mask = mask.astype(bool, copy=False)

    records = []
    patches = []
    patch_index = 0
    height, width = mask.shape
    for row in range(0, height - PATCH_SIZE + 1, STRIDE):
        for column in range(0, width - PATCH_SIZE + 1, STRIDE):
            patch_index += 1
            row_end = row + PATCH_SIZE
            column_end = column + PATCH_SIZE
            patch_mask = mask[row:row_end, column:column_end]
            label = int(np.count_nonzero(patch_mask) / patch_mask.size >= 0.5)
            filename = f"patch_{patch_index:04d}.npy"
            patch = rgb_array[row:row_end, column:column_end]
            if patch.shape != (PATCH_SIZE, PATCH_SIZE, 3):
                raise RuntimeError(f"Unexpected RGB patch shape: {patch.shape}.")
            patches.append(patch)
            records.append({"filename": filename, "label": label})

    if not records:
        raise RuntimeError(
            f"Grid shape {mask.shape} is too small for a {PATCH_SIZE}x{PATCH_SIZE} patch."
        )

    label_counts = {
        label: sum(record["label"] == label for record in records)
        for label in (0, 1)
    }
    splits = stratified_splits(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for record, patch in zip(records, patches):
        np.save(OUTPUT_DIR / record["filename"], patch, allow_pickle=False)

    with (OUTPUT_DIR / "labels.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(records)

    for split_name, split_records in splits.items():
        with (OUTPUT_DIR / f"{split_name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["filename", "label"])
            writer.writeheader()
            writer.writerows(split_records)

    with (OUTPUT_DIR / "label_map.json").open("w", encoding="utf-8") as json_file:
        json.dump({"0": "non_landfill", "1": "landfill"}, json_file, indent=2)
        json_file.write("\n")

    print(f"Total patches: {len(records)}")
    print(f"Label 1 (landfill): {label_counts[1]}")
    print(f"Label 0 (non-landfill): {label_counts[0]}")


if __name__ == "__main__":
    main()
