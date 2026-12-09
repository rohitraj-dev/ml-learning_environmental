import ee


ee.Initialize(project="ml-learning-env")

AOI_BOUNDS = [88.70, 21.80, 88.95, 22.05]
AOI = ee.Geometry.Rectangle(AOI_BOUNDS)
GMW_ASSET_ID = "projects/sat-io/open-datasets/GMW/annual-extent/GMW_MNG_2020"

gmw_collection = ee.ImageCollection(GMW_ASSET_ID).filterBounds(AOI)
image_count = gmw_collection.size().getInfo()
if image_count == 0:
    raise RuntimeError(
        f"No Global Mangrove Watch images found in Earth Engine asset "
        f"{GMW_ASSET_ID!r} for the requested AOI."
    )

gmw = gmw_collection.median().clip(AOI)
band_names = gmw.bandNames().getInfo()
print(f"GMW asset: {GMW_ASSET_ID}")
print(f"Band names: {band_names}")

mangrove_pixels = (
    gmw.select("b1")
    .eq(1)
    .reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=AOI,
        scale=1000,
        maxPixels=1e8,
        tileScale=4,
    )
    .get("b1")
    .getInfo()
)
if mangrove_pixels is None:
    raise RuntimeError(
        "No Global Mangrove Watch pixels were returned for the requested AOI."
    )

print(f"Mangrove-labeled pixels at 1 km scale: {int(mangrove_pixels)}")
