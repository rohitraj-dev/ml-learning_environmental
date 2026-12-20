from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


SITES = [
    {"name": "son_obra", "aoi": [82.960, 24.440, 82.980, 24.460]},
    {"name": "yamuna_loni", "aoi": [77.224, 28.762, 77.244, 28.782]},
    {"name": "cauvery_mayanur", "aoi": [78.207917, 10.951250, 78.242139, 10.965972]},
]
BANDS = ("B2", "B3", "B4", "B8", "B11")
INDICES = ("NDVI", "NDWI", "BSI")
OUTPUT_DIR = Path(__file__).resolve().parent
GRID_SPACING = 10

ROI_PAIRS = {
    "son_obra": {"true": (85, 120, 0, 20), "false": (85, 100, 95, 115)},
    "yamuna_loni": {"true": (130, 155, 30, 80), "false": (0, 30, 0, 30)},
    "cauvery_mayanur": {"true": (20, 60, 140, 220), "false": (100, 160, 290, 377)},
}


def fetch_site_arrays(site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {site['name']}.")

    native_projection = collection.first().select("B4").projection()
    reprojected_composite = (
        collection.select(list(BANDS)).median().reproject(native_projection)
    )
    ndvi = reprojected_composite.expression(
        "(NIR - RED) / (NIR + RED)",
        {"NIR": reprojected_composite.select("B8"),
         "RED": reprojected_composite.select("B4")},
    ).rename("NDVI")
    ndwi = reprojected_composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": reprojected_composite.select("B3"),
         "NIR": reprojected_composite.select("B8")},
    ).rename("NDWI")
    bsi = reprojected_composite.expression(
        "((SWIR + RED) - (NIR + BLUE)) / "
        "((SWIR + RED) + (NIR + BLUE))",
        {"SWIR": reprojected_composite.select("B11"),
         "RED": reprojected_composite.select("B4"),
         "NIR": reprojected_composite.select("B8"),
         "BLUE": reprojected_composite.select("B2")},
    ).rename("BSI")

    sampled = (
        reprojected_composite.addBands([ndvi, ndwi, bsi])
        .select([*BANDS, *INDICES])
        .reproject(native_projection)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in sampled["properties"].items()
    }
    shape = arrays["B4"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise RuntimeError(f"Sampled bands and indices do not align for {site['name']}.")

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)
    return {
        "rgb": rgb,
        "arrays": arrays,
        "native_projection": native_projection,
        "reprojected_composite": reprojected_composite,
        "image_count": image_count,
        "shape": shape,
    }


def save_pixel_grid(site_name, rgb):
    rows, cols = rgb.shape[:2]
    fig, axis = plt.subplots(
        figsize=(max(10, cols / 20), max(10, rows / 20))
    )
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


def roi_values(arrays, roi):
    row_start, row_stop, col_start, col_stop = roi
    if row_start >= row_stop or col_start >= col_stop:
        raise ValueError(f"Invalid ROI bounds: {roi}")
    return {
        name: arrays[name][row_start:row_stop, col_start:col_stop]
        for name in (*INDICES, *BANDS)
    }


def print_roi_statistics(site_name, arrays, roi_pairs):
    true_roi = roi_pairs["true"]
    false_roi = roi_pairs["false"]
    if true_roi is None or false_roi is None:
        print(f"{site_name}: ROI pair incomplete; add true and false tuples to ROI_PAIRS.")
        return

    true_values = roi_values(arrays, true_roi)
    false_values = roi_values(arrays, false_roi)
    print(f"\n{site_name} ROI statistics")
    print("region  metric  mean  std")
    for name in (*INDICES, *BANDS):
        true_mean = true_values[name].mean()
        true_std = true_values[name].std()
        false_mean = false_values[name].mean()
        false_std = false_values[name].std()
        print(
            f"true    {name:<5} {true_mean:.6f} {true_std:.6f}"
        )
        print(
            f"false   {name:<5} {false_mean:.6f} {false_std:.6f}"
        )
        print(
            f"diff    {name:<5} "
            f"{(true_mean - false_mean):.6f} "
            f"{(true_std - false_std):.6f}"
        )


def main():
    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        site_name = site["name"]
        fetched = fetch_site_arrays(site)
        print(
            f"{site_name}: image count={fetched['image_count']}, "
            f"shape={fetched['shape']}"
        )
        print(f"{site_name} native projection: {fetched['native_projection'].getInfo()}")
        print(
            f"{site_name} reprojected composite bands: "
            f"{fetched['reprojected_composite'].bandNames().getInfo()}"
        )
        save_pixel_grid(site_name, fetched["rgb"])
        print_roi_statistics(
            site_name,
            fetched["arrays"],
            ROI_PAIRS[site_name],
        )


if __name__ == "__main__":
    main()
