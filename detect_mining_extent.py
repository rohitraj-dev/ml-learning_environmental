from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import label, regionprops


SITES = [
    {"name": "bhadawar_katni", "aoi": [80.5518, 23.6838, 80.5818, 23.7038]},
]
BANDS = ("B2", "B3", "B4", "B8", "B11")
OUTPUT_DIR = Path(__file__).resolve().parent
MIN_COMPONENT_SIZE = 50
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def fetch_site_arrays(site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f'{site["name"]} image count: {image_count}')
    if image_count == 0:
        raise RuntimeError(f'No Sentinel-2 images found for {site["name"]}.')

    native_projection = collection.first().select("B4").projection()
    composite = (
        collection.map(mask_clouds)
        .select(list(BANDS))
        .median()
        .reproject(native_projection)
    )
    ndvi = composite.expression(
        "(NIR - RED) / (NIR + RED)",
        {"NIR": composite.select("B8"), "RED": composite.select("B4")},
    ).rename("NDVI")

    sampled = (
        composite.addBands([ndvi])
        .select([*BANDS, "NDVI"])
        .reproject(native_projection)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        band: np.asarray(values, dtype=float)
        for band, values in sampled["properties"].items()
    }
    shape = arrays["NDVI"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise RuntimeError(f"Sampled bands and indices do not align for {site['name']}.")

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    arrays["rgb"] = np.clip(rgb / 3000.0, 0, 1)
    arrays["brightness"] = (
        arrays["B2"] + arrays["B3"] + arrays["B4"]
    ) / 3.0
    return arrays


def detect_components(ndvi, brightness, red, green, blue):
    candidate_mask = (ndvi < 0.20) & (brightness > 1400)
    labels = label(candidate_mask, connectivity=2)
    kept_mask = np.zeros(candidate_mask.shape, dtype=bool)

    candidate_pits = []
    for region in regionprops(labels):
        if region.area >= MIN_COMPONENT_SIZE:
            component_mask = labels == region.label
            kept_mask |= component_mask
            candidate_pits.append(
                {
                    "size": int(region.area),
                    "centroid": region.centroid,
                    "mean_ndvi": float(ndvi[component_mask].mean()),
                    "mean_brightness": float(brightness[component_mask].mean()),
                    "eccentricity": float(region.eccentricity),
                    "solidity": float(region.solidity),
                    "extent": float(region.extent),
                    "mean_red": float(red[component_mask].mean()),
                    "mean_green": float(green[component_mask].mean()),
                    "mean_blue": float(blue[component_mask].mean()),
                    "bbox": region.bbox,
                }
            )

    return candidate_mask, kept_mask, labels, candidate_pits


def save_visualization(site_name, rgb, kept_mask, candidate_pits):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")

    axes[1].imshow(rgb)
    overlay = np.zeros((*kept_mask.shape, 4), dtype=float)
    overlay[kept_mask] = (1.0, 0.0, 0.0, 0.45)
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("Candidate mining mask")

    for component_index, pit in enumerate(candidate_pits, start=1):
        row, col = pit["centroid"]
        for axis in axes:
            axis.annotate(
                str(component_index),
                xy=(col, row),
                xytext=(4, 4),
                textcoords="offset points",
                color="yellow",
                fontsize=10,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "black", "alpha": 0.8},
            )

    for axis in axes:
        axis.axis("off")
    fig.suptitle(site_name)
    fig.tight_layout()
    output_path = OUTPUT_DIR / f"mining_extent_{site_name}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path.name}")


def save_candidate_pit_crops(rgb, candidate_pits):
    padding = 30
    rows, cols = rgb.shape[:2]
    for pit_index, pit in enumerate(candidate_pits, start=1):
        min_row, min_col, max_row, max_col = pit["bbox"]
        row_start = max(0, min_row - padding)
        row_stop = min(rows, max_row + padding)
        col_start = max(0, min_col - padding)
        col_stop = min(cols, max_col + padding)

        fig, axis = plt.subplots(figsize=(8, 8))
        axis.imshow(rgb[row_start:row_stop, col_start:col_stop])
        axis.set_title(f"candidate pit {pit_index}")
        axis.axis("off")
        fig.tight_layout()
        output_path = OUTPUT_DIR / f"pit_crop_{pit_index}.png"
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {output_path.name}")


def report_components(site_name, candidate_mask, candidate_pits):
    print(
        f"{site_name}: candidate pixels={np.count_nonzero(candidate_mask)}, "
        f"candidate_pits={len(candidate_pits)}"
    )
    for component_number, region in enumerate(candidate_pits, start=1):
        row, col = region["centroid"]
        print(
            f"Component {component_number}: "
            f"size={region['size']} pixels, "
            f"centroid (row, col)=({row:.1f}, {col:.1f}), "
            f"mean NDVI={region['mean_ndvi']:.6f}, "
            f"mean brightness={region['mean_brightness']:.6f}, "
            f"eccentricity={region['eccentricity']:.3f}, "
            f"solidity={region['solidity']:.3f}, "
            f"extent={region['extent']:.3f}, "
            f"mean R/G/B=({region['mean_red']:.2f}, "
            f"{region['mean_green']:.2f}, {region['mean_blue']:.2f})"
        )


def main():
    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        arrays = fetch_site_arrays(site)
        candidate_mask, kept_mask, _, candidate_pits = detect_components(
            arrays["NDVI"],
            arrays["brightness"],
            arrays["B4"],
            arrays["B3"],
            arrays["B2"],
        )
        report_components(site["name"], candidate_mask, candidate_pits)
        save_visualization(site["name"], arrays["rgb"], kept_mask, candidate_pits)
        save_candidate_pit_crops(arrays["rgb"], candidate_pits)


if __name__ == "__main__":
    main()
