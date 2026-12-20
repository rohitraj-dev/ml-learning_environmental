import csv
import json
import shutil
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from sklearn.model_selection import train_test_split


SITES = [
    {"name": "ghazipur", "aoi": [77.316, 28.618, 77.332, 28.630]},
    {"name": "bhalswa", "aoi": [77.153, 28.738, 77.163, 28.748]},
    {"name": "okhla", "aoi": [77.280, 28.506, 77.290, 28.516]},
]
ROI_BOXES = {
    "bhalswa": (55, 85, 15, 55),
    "okhla": (88, 108, 15, 50),
}
PATCH_SIZE = 32
STRIDE = 16
OUTPUT_DIR = Path(__file__).resolve().parent / "patches32_landfill"
OUTPUT_ROOT = Path(__file__).resolve().parent


def fetch_site_arrays(site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f'{site["name"]} Sentinel-2 image count: {image_count}')
    if image_count == 0:
        raise RuntimeError(f'No Sentinel-2 images found for {site["name"]}.')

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
        .addBands([ndvi, bsi, composite.select("B11")])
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
    b11_array = np.asarray(properties["B11"], dtype=float)
    if (
        rgb_array.shape[:2] != ndvi_array.shape
        or ndvi_array.shape != bsi_array.shape
        or bsi_array.shape != b11_array.shape
    ):
        raise RuntimeError(
            f'Sampled RGB, NDVI, BSI, and B11 arrays do not match for '
            f'{site["name"]}.'
        )
    if not np.isfinite(rgb_array).all():
        raise ValueError(
            f'Sampled RGB array contains non-finite values for {site["name"]}.'
        )
    if np.any(rgb_array < 0) or np.any(rgb_array > np.iinfo(np.uint16).max):
        raise ValueError(
            f'Sampled RGB values are outside uint16 range for {site["name"]}.'
        )
    return np.rint(rgb_array).astype(np.uint16), ndvi_array, bsi_array, b11_array


def detect_largest_component(ndvi_array, bsi_array, b11_array, roi_box=None):
    if ndvi_array.shape != bsi_array.shape or ndvi_array.shape != b11_array.shape:
        raise ValueError("NDVI, BSI, and B11 arrays must have matching shapes.")
    if not np.isfinite(b11_array).all():
        raise ValueError("B11 array must contain only finite values.")
    b11_std = b11_array.std()
    if b11_std == 0:
        raise ValueError("B11 standard deviation is zero; cannot compute z-scores.")
    b11_zscore = (b11_array - b11_array.mean()) / b11_std
    threshold_mask = (
        np.isfinite(ndvi_array)
        & np.isfinite(bsi_array)
        & np.isfinite(b11_zscore)
        & (ndvi_array < 0.15)
        & (bsi_array > 0.0)
        & (b11_zscore > 0.0)
    )
    if roi_box is not None:
        if len(roi_box) != 4 or any(type(value) is not int for value in roi_box):
            raise ValueError(
                "ROI box must contain integer "
                "(row_start, row_stop, col_start, col_stop) coordinates."
            )
        row_start, row_stop, col_start, col_stop = roi_box
        if (
            row_start < 0
            or col_start < 0
            or row_start >= row_stop
            or col_start >= col_stop
            or row_stop > threshold_mask.shape[0]
            or col_stop > threshold_mask.shape[1]
        ):
            raise ValueError(
                f"ROI box {roi_box} is empty or outside image shape "
                f"{threshold_mask.shape}."
            )
        roi_mask = np.zeros_like(threshold_mask)
        roi_mask[row_start:row_stop, col_start:col_stop] = True
        threshold_mask &= roi_mask

    opened_mask = ndimage.binary_opening(
        threshold_mask,
        structure=np.ones((3, 3)),
        iterations=3,
    )
    component_labels, component_count = ndimage.label(
        opened_mask,
        structure=np.ones((3, 3), dtype=int),
    )
    selected_mask = np.zeros(threshold_mask.shape, dtype=bool)
    MIN_COMPONENT_PIXELS = 50
    if component_count:
        component_sizes = np.bincount(
            component_labels.ravel(),
            minlength=component_count + 1,
        )[1:]
        component_zscore_sums = np.bincount(
            component_labels.ravel(),
            weights=b11_zscore.ravel(),
            minlength=component_count + 1,
        )[1:]
        component_mean_zscores = component_zscore_sums / component_sizes
        eligible = component_sizes >= MIN_COMPONENT_PIXELS
        if eligible.any():
            eligible_scores = np.where(eligible, component_mean_zscores, -np.inf)
            selected_id = int(np.argmax(eligible_scores)) + 1
            selected_mask = component_labels == selected_id
    return threshold_mask, selected_mask


def save_blob_figure(site_name, rgb_array, threshold_mask, largest_mask):
    rgb_display = np.clip(rgb_array / 3000.0, 0, 1)
    red_overlay = np.zeros((*largest_mask.shape, 4), dtype=float)
    red_overlay[largest_mask] = (1, 0, 0, 0.55)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb_display)
    axes[0].set_title("Sentinel-2 True Color RGB")
    axes[1].imshow(threshold_mask, cmap="gray")
    axes[1].set_title("NDVI < 0.15, BSI > 0, B11 z-score > 0")
    axes[2].imshow(rgb_display)
    axes[2].imshow(red_overlay)
    axes[2].set_title("Largest Connected Component")
    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    figure_path = OUTPUT_ROOT / f"landfill_blob_{site_name}.png"
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved blob detection figure to: {figure_path}")


def create_site_patches(site_name, stacked_array, mask):
    if stacked_array.shape[:2] != mask.shape:
        raise ValueError(f"Patch input and mask shapes do not match for {site_name}.")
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
            label = int(np.count_nonzero(patch_mask) / patch_mask.size >= 0.2)
            filename = f"{site_name}_patch_{patch_index:04d}.npy"
            patch = stacked_array[row:row_end, column:column_end]
            if patch.shape != (PATCH_SIZE, PATCH_SIZE, 6):
                raise RuntimeError(f"Unexpected 6-channel patch shape: {patch.shape}.")
            patches.append(patch)
            records.append({"filename": filename, "label": label})
    return records, patches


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


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["filename", "label"],
        )
        writer.writeheader()
        writer.writerows(records)


def main():
    ee.Initialize(project="ml-learning-env")
    all_records = []
    all_patches = []
    site_patch_counts = {}

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for site in SITES:
        site_name = site["name"]
        rgb_array, ndvi_array, bsi_array, b11_array = fetch_site_arrays(site)
        stacked_array = np.concatenate(
            [
                rgb_array.astype(np.float32),
                ndvi_array[..., None],
                bsi_array[..., None],
                b11_array[..., None],
            ],
            axis=-1,
        )
        threshold_mask, largest_mask = detect_largest_component(
            ndvi_array,
            bsi_array,
            b11_array,
            roi_box=ROI_BOXES.get(site_name),
        )
        save_blob_figure(site_name, rgb_array, threshold_mask, largest_mask)

        site_records, site_patches = create_site_patches(
            site_name,
            stacked_array,
            largest_mask,
        )
        site_patch_counts[site_name] = len(site_records)
        all_records.extend(site_records)
        all_patches.extend(site_patches)

    if not all_records:
        raise RuntimeError("No 32x32 patches could be generated for any site.")

    label_counts = {
        label: sum(record["label"] == label for record in all_records)
        for label in (0, 1)
    }
    print(f"Label 1 (landfill): {label_counts[1]}")
    if label_counts[1] < 6:
        raise RuntimeError(
            f"Too few landfill-labeled patches ({label_counts[1]}) for "
            "stratified splitting — lower patch label threshold or increase "
            "ROI coverage"
        )

    splits = stratified_splits(all_records)
    for record, patch in zip(all_records, all_patches):
        np.save(OUTPUT_DIR / record["filename"], patch, allow_pickle=False)

    write_csv(OUTPUT_DIR / "labels.csv", all_records)
    for split_name, split_records in splits.items():
        write_csv(OUTPUT_DIR / f"{split_name}.csv", split_records)
    with (OUTPUT_DIR / "label_map.json").open("w", encoding="utf-8") as json_file:
        json.dump({"0": "non_landfill", "1": "landfill"}, json_file, indent=2)
        json_file.write("\n")

    print(f"Total patches: {len(all_records)}")
    print(f"Label 0 (non-landfill): {label_counts[0]}")
    print("Per-site patch counts:")
    for site_name, patch_count in site_patch_counts.items():
        print(f"  {site_name}: {patch_count}")


if __name__ == "__main__":
    main()
