from pathlib import Path
from urllib.request import urlopen

import ee


SITES = {
    "bellandur": {"aoi": [77.6420, 12.9277, 77.6807, 12.9464]},
    "jakkur": {"aoi": [77.6072, 13.0810, 77.6154, 13.0890]},
    "dal_lake": {"aoi": [74.8167, 34.0833, 74.8833, 34.1500]},
    "sukhna_lake": {"aoi": [76.8100, 30.7358, 76.8342, 30.7483]},
}

OUTPUT_DIR = Path(__file__).resolve().parent
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
INDEX_BANDS = ("NDWI", "NDCI", "NDTI")


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def export_rgb_preview(composite, aoi, site_name):
    thumbnail_url = composite.getThumbURL(
        {
            "bands": ["B4", "B3", "B2"],
            "min": 0,
            "max": 3000,
            "region": aoi,
            "dimensions": 1024,
            "format": "png",
        }
    )
    output_path = OUTPUT_DIR / f"{site_name}_rgb.png"
    with urlopen(thumbnail_url, timeout=60) as response:
        output_path.write_bytes(response.read())
    print(f"Saved {output_path.name}")


def report_index_statistics(indices, aoi, site_name):
    reducer = ee.Reducer.minMax().combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True,
    )
    statistics = indices.reduceRegion(
        reducer=reducer,
        geometry=aoi,
        scale=20,
        maxPixels=1e8,
        tileScale=4,
    ).getInfo()

    print(f"{site_name}:")
    for band in INDEX_BANDS:
        minimum = statistics.get(f"{band}_min")
        mean = statistics.get(f"{band}_mean")
        maximum = statistics.get(f"{band}_max")
        if minimum is None or mean is None or maximum is None:
            print(f"  {band}: no valid pixels")
        else:
            print(
                f"  {band}: min={minimum:.4f}, "
                f"mean={mean:.4f}, max={maximum:.4f}"
            )


def explore_site(site_name, site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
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

    nativeProj = collection.first().select("B3").projection()
    composite = (
        collection.map(mask_clouds)
        .median()
        .clip(aoi)
        .reproject(nativeProj)
    )
    indices = composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": composite.select("B3"), "NIR": composite.select("B8")},
    ).rename("NDWI")
    ndci = composite.normalizedDifference(["B5", "B4"]).rename("NDCI")
    ndti = composite.normalizedDifference(["B4", "B3"]).rename("NDTI")
    indices = indices.addBands([ndci, ndti]).clip(aoi)

    export_rgb_preview(composite, aoi, site_name)
    report_index_statistics(indices, aoi, site_name)


def main():
    ee.Initialize(project="ml-learning-env")
    for site_name, site in SITES.items():
        explore_site(site_name, site)


if __name__ == "__main__":
    main()
