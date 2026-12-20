import csv
from pathlib import Path

import ee
import numpy as np
from scipy import ndimage

from detect_sand_ponds import detect_components
from explore_sandmining_sites import BANDS, SITES


OUTPUT_DIR = Path(__file__).resolve().parent
PATCH_OUTPUT_DIR = OUTPUT_DIR / "patches32_sandmining"
PATCH_SIZE = 32
NEGATIVE_PATCHES_PER_SITE = 5
MIN_POND_CENTROID_DISTANCE = 20
PATCH_BANDS = ("B4", "B3", "B2", "NDVI", "BSI", "B11")


def fetch_site_arrays(site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f'{site["name"]} image count: {image_count}')
    if image_count == 0:
        raise RuntimeError(f'No Sentinel-2 images found for {site["name"]}.')

    native_projection = collection.first().select("B4").projection()
    composite = collection.select(list(BANDS)).median().reproject(native_projection)
    ndvi = composite.expression(
        "(NIR - RED) / (NIR + RED)",
        {"NIR": composite.select("B8"), "RED": composite.select("B4")},
    ).rename("NDVI")
    ndwi = composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": composite.select("B3"), "NIR": composite.select("B8")},
    ).rename("NDWI")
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
        composite.addBands([ndvi, ndwi, bsi])
        .select([*BANDS, "NDVI", "NDWI", "BSI"])
        .reproject(native_projection)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        band: np.asarray(values, dtype=float)
        for band, values in sampled["properties"].items()
    }
    shape = arrays["NDWI"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise RuntimeError(f"Sampled bands and indices do not align for {site['name']}.")
    return arrays


def build_sand_zone(ndvi, bsi):
    sand_mask = (ndvi < 0.25) & (bsi > 0.05)
    return ndimage.binary_dilation(
        sand_mask,
        structure=np.ones((5, 5)),
        iterations=2,
    )


def patch_bounds(center, image_shape):
    height, width = image_shape[:2]
    if height < PATCH_SIZE or width < PATCH_SIZE:
        raise RuntimeError(
            f"Cannot extract {PATCH_SIZE}x{PATCH_SIZE} patches from "
            f"an image of shape {height}x{width}."
        )
    row_start = int(round(float(center[0]))) - PATCH_SIZE // 2
    col_start = int(round(float(center[1]))) - PATCH_SIZE // 2
    row_start = min(max(row_start, 0), height - PATCH_SIZE)
    col_start = min(max(col_start, 0), width - PATCH_SIZE)
    return row_start, row_start + PATCH_SIZE, col_start, col_start + PATCH_SIZE


def extract_patch(image, center):
    row_start, row_end, col_start, col_end = patch_bounds(center, image.shape)
    return image[row_start:row_end, col_start:col_end, :]


def negative_center_candidates(sand_zone, main_channel_mask, pond_centroids):
    height, width = sand_zone.shape
    eligible = sand_zone & ~main_channel_mask
    rows, cols = np.ogrid[:height, :width]
    for centroid in pond_centroids:
        distance_squared = (rows - centroid[0]) ** 2 + (cols - centroid[1]) ** 2
        eligible &= distance_squared > MIN_POND_CENTROID_DISTANCE**2

    coordinates = np.argwhere(eligible)
    if coordinates.size == 0:
        return coordinates

    # Exclude centers whose extracted patch would contain any main-channel pixels.
    integral = np.pad(main_channel_mask.astype(np.int64), ((1, 0), (1, 0)))
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    row_starts = np.clip(
        coordinates[:, 0] - PATCH_SIZE // 2,
        0,
        height - PATCH_SIZE,
    )
    col_starts = np.clip(
        coordinates[:, 1] - PATCH_SIZE // 2,
        0,
        width - PATCH_SIZE,
    )
    row_ends = row_starts + PATCH_SIZE
    col_ends = col_starts + PATCH_SIZE
    channel_pixel_counts = (
        integral[row_ends, col_ends]
        - integral[row_starts, col_ends]
        - integral[row_ends, col_starts]
        + integral[row_starts, col_starts]
    )
    return coordinates[channel_pixel_counts == 0]


def generate_site_patches(site, arrays, rng):
    labels, main_channel_label, pond_labels, _, _ = detect_components(
        arrays["NDWI"],
        arrays["NDVI"],
        arrays["BSI"],
    )
    main_channel_mask = labels == main_channel_label
    sand_zone = build_sand_zone(arrays["NDVI"], arrays["BSI"])
    patch_image = np.stack([arrays[band] for band in PATCH_BANDS], axis=-1)
    if patch_image.shape[0] < PATCH_SIZE or patch_image.shape[1] < PATCH_SIZE:
        raise RuntimeError(
            f'{site["name"]} image is too small for {PATCH_SIZE}x{PATCH_SIZE} patches.'
        )

    pond_centroids = []
    positive_rows = []
    for index, label in enumerate(pond_labels, start=1):
        pond_mask = labels == label
        centroid = np.argwhere(pond_mask).mean(axis=0)
        pond_centroids.append(centroid)
        filename = f"{site['name']}_pos_{index}.npy"
        np.save(PATCH_OUTPUT_DIR / filename, extract_patch(patch_image, centroid))
        positive_rows.append(
            {"filename": filename, "site": site["name"], "label": 1}
        )

    negative_centers = negative_center_candidates(
        sand_zone,
        main_channel_mask,
        pond_centroids,
    )
    if len(negative_centers) < NEGATIVE_PATCHES_PER_SITE:
        raise RuntimeError(
            f'{site["name"]} has only {len(negative_centers)} valid negative '
            f"patch centers; {NEGATIVE_PATCHES_PER_SITE} are required."
        )

    selected_indices = rng.choice(
        len(negative_centers),
        size=NEGATIVE_PATCHES_PER_SITE,
        replace=False,
    )
    negative_rows = []
    for index, center_index in enumerate(selected_indices, start=1):
        filename = f"{site['name']}_neg_{index}.npy"
        center = negative_centers[center_index]
        np.save(PATCH_OUTPUT_DIR / filename, extract_patch(patch_image, center))
        negative_rows.append(
            {"filename": filename, "site": site["name"], "label": 0}
        )
    return positive_rows, negative_rows


def main():
    ee.Initialize(project="ml-learning-env")
    PATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng()
    label_rows = []

    for site in SITES:
        arrays = fetch_site_arrays(site)
        positive_rows, negative_rows = generate_site_patches(site, arrays, rng)
        label_rows.extend(positive_rows)
        label_rows.extend(negative_rows)

    labels_path = PATCH_OUTPUT_DIR / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as labels_file:
        writer = csv.DictWriter(
            labels_file,
            fieldnames=("filename", "site", "label"),
        )
        writer.writeheader()
        writer.writerows(label_rows)

    positive_count = sum(row["label"] == 1 for row in label_rows)
    negative_count = sum(row["label"] == 0 for row in label_rows)
    print(
        f"Generated {positive_count} positive and {negative_count} negative patches."
    )


if __name__ == "__main__":
    main()
