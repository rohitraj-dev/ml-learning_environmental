from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


SITES = [
    {"name": "bhadawar_katni", "aoi": [80.5618, 23.6888, 80.5718, 23.6988]},
]
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
OUTPUT_DIR = Path(__file__).resolve().parent
GRID_SPACING = 10


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def fetch_rgb(aoi_coordinates):
    aoi = ee.Geometry.Rectangle(aoi_coordinates)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    if image_count == 0:
        raise RuntimeError("No Sentinel-2 images found for the requested site.")

    native_projection = collection.first().select("B4").projection()
    composite = (
        collection.map(mask_clouds)
        .select(["B4", "B3", "B2"])
        .median()
        .reproject(native_projection)
    )
    sampled = (
        composite.sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    bands = sampled["properties"]
    rgb = np.stack(
        [np.asarray(bands[band], dtype=float) for band in ("B4", "B3", "B2")],
        axis=-1,
    )
    return np.clip(rgb / 3000.0, 0, 1)


def save_pixel_grid(site_name, rgb):
    rows, cols = rgb.shape[:2]
    fig, axis = plt.subplots(figsize=(max(10, cols / 20), max(10, rows / 20)))
    axis.imshow(rgb, interpolation="nearest")
    column_ticks = np.arange(0, cols, GRID_SPACING)
    row_ticks = np.arange(0, rows, GRID_SPACING)
    axis.set_xticks(column_ticks)
    axis.set_yticks(row_ticks)
    axis.set_xticklabels(column_ticks, fontsize=8, rotation=90)
    axis.set_yticklabels(row_ticks, fontsize=8)
    axis.grid(True, color="yellow", linewidth=0.5, alpha=0.8)
    axis.set_xlabel("Column index")
    axis.set_ylabel("Row index")
    axis.set_title(f"{site_name} ({rows} rows x {cols} columns)")

    output_path = OUTPUT_DIR / f"pixel_grid_{site_name}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path.name}")


def main():
    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        rgb = fetch_rgb(site["aoi"])
        save_pixel_grid(site["name"], rgb)


if __name__ == "__main__":
    main()
