import csv
from pathlib import Path

import ee
import numpy as np


SITES = {
    "bellandur": {"aoi": [77.6420, 12.9277, 77.6807, 12.9464], "label": 2},
    "jakkur": {"aoi": [77.6072, 13.0810, 77.6154, 13.0890], "label": 0},
    "dal_lake": {"aoi": [74.8167, 34.0833, 74.8833, 34.1500], "label": 2},
    "sukhna_lake": {"aoi": [76.8100, 30.7358, 76.8342, 30.7483], "label": 1},
}

OUTPUT_DIR = Path(__file__).resolve().parent / "patches32_waterquality"
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
PATCH_SIZE = 32
PATCH_STRIDE = 16
NODATA = -9999
BANDS = ("B4", "B3", "B2", "NDWI", "NDCI", "NDTI")


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def fetch_site_array(aoi, site_name):
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"{site_name}: Sentinel-2 image count={image_count}")
    if image_count == 0:
        raise RuntimeError(
            f"No Sentinel-2 images found for {site_name} in 2024 "
            "with less than 20% cloud cover."
        )

    native_projection = collection.first().select("B3").projection()
    composite = (
        collection.map(mask_clouds)
        .median()
        .clip(aoi)
        .reproject(native_projection)
    )
    ndwi = composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": composite.select("B3"), "NIR": composite.select("B8")},
    ).rename("NDWI")
    ndci = composite.normalizedDifference(["B5", "B4"]).rename("NDCI")
    ndti = composite.normalizedDifference(["B4", "B3"]).rename("NDTI")

    samples = (
        composite.select(["B4", "B3", "B2"])
        .addBands([ndwi, ndci, ndti])
        .select(list(BANDS))
        .unmask(NODATA)
        .reproject(native_projection)
        .sampleRectangle(region=aoi, defaultValue=NODATA, properties=[])
        .getInfo()
    )
    band_arrays = []
    for band in BANDS:
        band_array = np.asarray(samples["properties"][band], dtype=np.float32)
        band_array[band_array == NODATA] = np.nan
        band_arrays.append(band_array)
    return np.stack(band_arrays, axis=-1)


def extract_water_patches(image_array):
    ndwi = image_array[:, :, BANDS.index("NDWI")]
    valid_pixels = np.isfinite(image_array).all(axis=-1)
    water_pixels = valid_pixels & (ndwi > -0.1)

    patches = []
    height, width, _ = image_array.shape
    for row in range(0, height - PATCH_SIZE + 1, PATCH_STRIDE):
        for column in range(0, width - PATCH_SIZE + 1, PATCH_STRIDE):
            water_window = water_pixels[
                row : row + PATCH_SIZE, column : column + PATCH_SIZE
            ]
            if water_window.all():
                patches.append(
                    image_array[
                        row : row + PATCH_SIZE,
                        column : column + PATCH_SIZE,
                        :,
                    ]
                )
    return patches


def save_site_patches(site_name, site, patches):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = []
    for patch_index, patch in enumerate(patches):
        filename = f"{site_name}_patch_{patch_index:06d}.npy"
        np.save(OUTPUT_DIR / filename, patch)
        labels.append(
            {"filename": filename, "site": site_name, "label": site["label"]}
        )
    return labels


def main():
    ee.Initialize(project="ml-learning-env")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = []
    for site_name, site in SITES.items():
        aoi = ee.Geometry.Rectangle(site["aoi"])
        image_array = fetch_site_array(aoi, site_name)
        patches = extract_water_patches(image_array)
        labels.extend(save_site_patches(site_name, site, patches))
        print(f"{site_name}: total patches={len(patches)}")

    labels_path = OUTPUT_DIR / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("filename", "site", "label"))
        writer.writeheader()
        writer.writerows(labels)
    print(f"Saved {len(labels)} patch labels to {labels_path}")


if __name__ == "__main__":
    main()
