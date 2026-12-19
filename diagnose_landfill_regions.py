import ee
import numpy as np


SITES = {
    "bhalswa": [77.153, 28.738, 77.163, 28.748],
    "okhla": [77.280, 28.506, 77.290, 28.516],
}
BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")

PIXEL_BOXES = {
    "bhalswa": {
        "true_mound": (55, 85, 15, 55),
        "false_positive": (5, 40, 65, 95),
    },
    "okhla": {
        "true_mound": (88, 108, 15, 50),
        "false_positive": (10, 65, 65, 85),
    },
}


def fetch_site_arrays(site_name, aoi_coordinates):
    aoi = ee.Geometry.Rectangle(aoi_coordinates)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"{site_name} Sentinel-2 image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {site_name}.")

    native_proj = collection.first().select("B4").projection()
    composite = collection.select(list(BANDS)).median().reproject(native_proj)
    ndvi = composite.expression(
        "(NIR - RED) / (NIR + RED)",
        {"NIR": composite.select("B8"), "RED": composite.select("B4")},
    ).rename("NDVI")
    bsi = composite.expression(
        "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
        {
            "SWIR": composite.select("B11"),
            "RED": composite.select("B4"),
            "NIR": composite.select("B8"),
            "BLUE": composite.select("B2"),
        },
    ).rename("BSI")
    ndbi = composite.expression(
        "(SWIR - NIR) / (SWIR + NIR)",
        {"SWIR": composite.select("B11"), "NIR": composite.select("B8")},
    ).rename("NDBI")

    sampled = (
        composite.select(list(BANDS))
        .addBands([ndvi, bsi, ndbi])
        .reproject(native_proj)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in sampled["properties"].items()
    }
    expected_shape = arrays["NDVI"].shape
    if any(array.shape != expected_shape for array in arrays.values()):
        raise RuntimeError(f"Sampled bands and indices do not align for {site_name}.")
    print(f"{site_name} shape:", arrays["NDVI"].shape)
    return arrays


def validate_box(site_name, region_name, box, shape):
    row_start, row_stop, col_start, col_stop = box
    if (
        row_start < 0
        or col_start < 0
        or row_stop > shape[0]
        or col_stop > shape[1]
        or row_start >= row_stop
        or col_start >= col_stop
    ):
        raise ValueError(
            f"{site_name}/{region_name} box {box} is empty or outside "
            f"the sampled image shape {shape}."
        )
    return row_start, row_stop, col_start, col_stop


def print_results():
    print(f"{'Site':<10} {'Region':<16} {'Metric':<7} {'Mean':>12} {'Std':>12}")
    print("-" * 61)

    for site_name, aoi in SITES.items():
        arrays = fetch_site_arrays(site_name, aoi)
        shape = arrays["NDVI"].shape
        for region_name, box in PIXEL_BOXES[site_name].items():
            if any(v is None for v in box):
                continue
            row_start, row_stop, col_start, col_stop = validate_box(
                site_name, region_name, box, shape,
            )
            for metric in ("NDVI", "BSI", *BANDS, "NDBI"):
                region_values = arrays[metric][
                    row_start:row_stop, col_start:col_stop,
                ]
                values = region_values[np.isfinite(region_values)]
                if values.size == 0:
                    raise ValueError(
                        f"No finite {metric} values in {site_name}/{region_name}."
                    )
                print(
                    f"{site_name:<10} {region_name:<16} {metric:<7} "
                    f"{values.mean():>12.4f} {values.std():>12.4f}"
                )


def main():
    ee.Initialize(project="ml-learning-env")
    print_results()


if __name__ == "__main__":
    main()
