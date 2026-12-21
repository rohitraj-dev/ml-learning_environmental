import csv
import math
from pathlib import Path

import ee
import numpy as np
from skimage.filters import threshold_otsu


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
MAX_SAMPLED_ELEMENTS = 262144
TILE_PIXELS = 400


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def split_aoi_tiles(aoi_bounds, target_pixels=TILE_PIXELS):
    west, south, east, north = aoi_bounds
    latitude = (south + north) / 2.0
    width_m = (east - west) * 111320.0 * math.cos(math.radians(latitude))
    height_m = (north - south) * 111320.0
    columns = max(1, math.ceil(width_m / (10.0 * target_pixels)))
    rows = max(1, math.ceil(height_m / (10.0 * target_pixels)))

    tiles = []
    for row in range(rows):
        tile_south = south + (north - south) * row / rows
        tile_north = south + (north - south) * (row + 1) / rows
        tile_row = []
        for column in range(columns):
            tile_west = west + (east - west) * column / columns
            tile_east = west + (east - west) * (column + 1) / columns
            tile_row.append([tile_west, tile_south, tile_east, tile_north])
        tiles.append(tile_row)
    return tiles


def fetch_site_array(aoi, aoi_bounds, site_name):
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

    tiled_image = (
        composite.select(["B4", "B3", "B2"])
        .addBands([ndwi, ndci, ndti])
        .select(list(BANDS))
        .unmask(NODATA)
        .reproject(native_projection)
    )

    tile_grid = split_aoi_tiles(aoi_bounds)
    sampled_grid = []
    for tile_row in tile_grid:
        sampled_row = []
        for tile_bounds in tile_row:
            tile_aoi = ee.Geometry.Rectangle(tile_bounds)
            samples = (
                tiled_image.sampleRectangle(
                    region=tile_aoi,
                    defaultValue=NODATA,
                    properties=[],
                )
                .getInfo()
            )
            tile_bands = {}
            for band in BANDS:
                band_array = np.asarray(
                    samples["properties"][band], dtype=np.float32
                )
                band_array[band_array == NODATA] = np.nan
                tile_bands[band] = band_array
            sampled_row.append(tile_bands)
        sampled_grid.append(sampled_row)

    stitched_bands = []
    for band in BANDS:
        stitched_rows = []
        for sampled_row in sampled_grid:
            stitched_rows.append(
                np.hstack([tile_bands[band] for tile_bands in sampled_row])
            )
        stitched_bands.append(np.vstack(stitched_rows))
    return np.stack(stitched_bands, axis=-1)


def extract_water_patches(image_array):
    ndwi = image_array[:, :, BANDS.index("NDWI")]
    valid_pixels = np.isfinite(image_array).all(axis=-1)
    finite_ndwi = ndwi[np.isfinite(ndwi)]
    if finite_ndwi.size == 0:
        raise RuntimeError("Cannot compute adaptive NDWI threshold: no valid pixels")
    if np.unique(finite_ndwi).size == 1:
        water_threshold = float(finite_ndwi[0])
    else:
        water_threshold = float(threshold_otsu(finite_ndwi))
    water_pixels = valid_pixels & (ndwi > water_threshold)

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
    return patches, water_threshold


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
        image_array = fetch_site_array(aoi, site["aoi"], site_name)
        patches, water_threshold = extract_water_patches(image_array)
        labels.extend(save_site_patches(site_name, site, patches))
        print(
            f"{site_name}: NDWI Otsu threshold={water_threshold:.6f}, "
            f"total patches={len(patches)}"
        )

    labels_path = OUTPUT_DIR / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("filename", "site", "label"))
        writer.writeheader()
        writer.writerows(labels)
    print(f"Saved {len(labels)} patch labels to {labels_path}")


if __name__ == "__main__":
    main()
