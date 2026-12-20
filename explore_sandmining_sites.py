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
OUTPUT_DIR = Path(__file__).resolve().parent


def explore_site(site):
    ee.Initialize(project="ml-learning-env")

    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"{site['name']} image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {site['name']}.")

    native_projection = collection.first().select("B4").projection()
    composite = collection.select(list(BANDS)).median().reproject(native_projection)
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
        composite.addBands([ndwi, bsi])
        .select([*BANDS, "NDWI", "BSI"])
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
    print(f"{site['name']} array shape: {shape}")

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)
    rgb_path = OUTPUT_DIR / f"{site['name']}_rgb.png"
    plt.imsave(rgb_path, rgb)

    fig, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(arrays["NDWI"].ravel(), arrays["BSI"].ravel(), s=2, alpha=0.35)
    axis.set_xlabel("NDWI")
    axis.set_ylabel("BSI")
    axis.set_title(f"{site['name']}: NDWI vs BSI")
    scatter_path = OUTPUT_DIR / f"{site['name']}_ndwi_bsi_scatter.png"
    fig.savefig(scatter_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    for band in ("NDWI", "BSI", "B11"):
        values = arrays[band]
        print(
            f"{site['name']} {band} min/max/mean: "
            f"{values.min():.6f} / {values.max():.6f} / {values.mean():.6f}"
        )
    print(f"Saved {rgb_path.name} and {scatter_path.name}")


def main():
    for site in SITES:
        explore_site(site)


if __name__ == "__main__":
    main()
