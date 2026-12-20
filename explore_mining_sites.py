from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


SITES = [
    {"name": "bhadawar_katni", "aoi": [80.5618, 23.6888, 80.5718, 23.6988]},
]
BANDS = ("B2", "B3", "B4", "B8", "B11")
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
OUTPUT_DIR = Path(__file__).resolve().parent


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def explore_site(site):
    ee.Initialize(project="ml-learning-env")

    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"{site['name']} image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {site['name']}.")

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
    valid_mask = ndvi.mask().And(bsi.mask()).unmask(0).rename("VALID")

    sampled = (
        composite.addBands([ndvi, bsi, valid_mask])
        .select([*BANDS, "NDVI", "BSI", "VALID"])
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
    print(f"{site['name']} array shape: {shape}")

    valid_pixels = (
        (arrays["VALID"] > 0)
        & np.isfinite(arrays["NDVI"])
        & np.isfinite(arrays["BSI"])
    )
    if not np.any(valid_pixels):
        raise RuntimeError(f"No clear Sentinel-2 pixels found for {site['name']}.")

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)
    rgb[~valid_pixels] = 0
    rgb_path = OUTPUT_DIR / f"{site['name']}_rgb.png"
    plt.imsave(rgb_path, rgb)

    fig, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(
        arrays["NDVI"][valid_pixels],
        arrays["BSI"][valid_pixels],
        s=2,
        alpha=0.35,
    )
    axis.set_xlabel("NDVI")
    axis.set_ylabel("BSI")
    axis.set_title(f"{site['name']}: NDVI vs BSI")
    scatter_path = OUTPUT_DIR / f"{site['name']}_ndvi_bsi_scatter.png"
    fig.savefig(scatter_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    for band in ("NDVI", "BSI"):
        values = arrays[band][valid_pixels]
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
