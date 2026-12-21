import ee
import numpy as np


AOI_BOUNDS = [77.6072, 13.0810, 77.6154, 13.0890]
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)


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
    valid_values = ndwi_array[~np.isnan(ndwi_array)]

    print(f"Array shape: {ndwi_array.shape}")
    print(f"Array dtype: {ndwi_array.dtype}")
    print(f"NaN count: {np.isnan(ndwi_array).sum()}")
    if valid_values.size:
        print(f"Min (ignoring NaN): {valid_values.min()}")
        print(f"Max (ignoring NaN): {valid_values.max()}")
        print(f"Mean (ignoring NaN): {valid_values.mean()}")
    else:
        print("Min (ignoring NaN): nan")
        print("Max (ignoring NaN): nan")
        print("Mean (ignoring NaN): nan")


if __name__ == "__main__":
    main()
