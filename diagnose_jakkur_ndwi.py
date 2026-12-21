from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np


AOI_BOUNDS = [77.6072, 13.0810, 77.6154, 13.0890]
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
OUTPUT_PATH = Path(__file__).resolve().parent / "jakkur_ndwi_heatmap.png"


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def fetch_ndwi_array(aoi):
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"Jakkur Sentinel-2 image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(
            "No Sentinel-2 images found for Jakkur in 2024 "
            "with less than 20% cloud cover."
        )

    nativeProj = collection.first().select("B3").projection()
    composite = (
        collection.map(mask_clouds)
        .median()
        .clip(aoi)
        .reproject(nativeProj)
    )
    ndwi = composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": composite.select("B3"), "NIR": composite.select("B8")},
    ).rename("NDWI")
    sampled = (
        ndwi.unmask(-9999)
        .reproject(nativeProj)
        .sampleRectangle(region=aoi, defaultValue=-9999, properties=[])
        .getInfo()
    )
    ndwi_array = np.asarray(sampled["properties"]["NDWI"], dtype=float)
    ndwi_array[ndwi_array == -9999] = np.nan
    return ndwi_array


def main():
    ee.Initialize(project="ml-learning-env")
    aoi = ee.Geometry.Rectangle(AOI_BOUNDS)
    ndwi_array = fetch_ndwi_array(aoi)

    figure, axis = plt.subplots(figsize=(8, 7))
    heatmap = axis.imshow(
        ndwi_array,
        cmap="RdBu",
        vmin=-0.5,
        vmax=0.5,
    )
    axis.set_title("Jakkur NDWI (Sentinel-2, 2024)")
    axis.axis("off")
    figure.colorbar(heatmap, ax=axis, label="NDWI")
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
