from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


SITES = [
    {"name": "son_obra", "aoi": [82.960, 24.440, 82.980, 24.460]},
    {"name": "yamuna_loni", "aoi": [77.224, 28.762, 77.244, 28.782]},
    {"name": "cauvery_mayanur", "aoi": [78.207917, 10.951250, 78.242139, 10.965972]},
]
OUTPUT_DIR = Path(__file__).resolve().parent
MIN_COMPONENT_SIZE = 30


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
    composite = (
        collection.select(["B2", "B3", "B4", "B8", "B11"])
        .median()
        .reproject(native_projection)
    )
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
        composite.select(["B4", "B3", "B2"])
        .addBands([ndvi, ndwi, bsi, composite.select("B11")])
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
        raise RuntimeError(
            f"Sampled bands and indices do not align for {site['name']}."
        )

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    arrays["rgb"] = np.clip(rgb / 3000.0, 0, 1)
    return arrays


def create_masks(arrays):
    water_mask = np.isfinite(arrays["NDWI"]) & (arrays["NDWI"] > 0.0)
    water_buffer_mask = ndimage.binary_dilation(
        water_mask,
        structure=np.ones((3, 3), dtype=bool),
        iterations=8,
    )
    sand_candidate_mask = (
        np.isfinite(arrays["NDVI"])
        & np.isfinite(arrays["BSI"])
        & (arrays["NDVI"] < 0.25)
        & (arrays["BSI"] > 0.05)
        & water_buffer_mask
        & ~water_mask
    )

    labels, component_count = ndimage.label(
        sand_candidate_mask,
        structure=np.ones((3, 3), dtype=bool),
    )
    component_sizes = np.bincount(labels.ravel())
    keep_component = component_sizes >= MIN_COMPONENT_SIZE
    keep_component[0] = False
    sand_mask = keep_component[labels] if component_count else sand_candidate_mask
    return water_buffer_mask, sand_mask


def save_visualization(site_name, rgb, water_buffer_mask, sand_mask):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB (B4, B3, B2)")

    axes[1].imshow(water_buffer_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Dilated water mask (8 pixels)")

    axes[2].imshow(rgb)
    overlay = np.zeros((*sand_mask.shape, 4), dtype=float)
    overlay[sand_mask] = (1, 0, 0, 0.55)
    axes[2].imshow(overlay)
    axes[2].set_title("Sand mask overlay")

    for axis in axes:
        axis.axis("off")
    fig.suptitle(site_name)
    fig.tight_layout()
    output_path = OUTPUT_DIR / f"sandmining_mask_{site_name}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path.name} ({int(sand_mask.sum())} sand pixels)")


def main():
    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        arrays = fetch_site_arrays(site)
        water_buffer_mask, sand_mask = create_masks(arrays)
        save_visualization(
            site["name"],
            arrays["rgb"],
            water_buffer_mask,
            sand_mask,
        )


if __name__ == "__main__":
    main()
