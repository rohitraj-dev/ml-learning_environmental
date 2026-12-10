from pathlib import Path

import ee
import folium


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.00, 21.60, 88.20, 21.75])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
ndwi_by_year = {}

for year in (2017, 2023):
    images = (
        collection.filterBounds(aoi)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    if images.size().getInfo() == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {year}.")

    composite = images.select(["B3", "B8"]).median()
    ndwi_by_year[year] = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")

difference = ndwi_by_year[2023].subtract(ndwi_by_year[2017]).rename("NDWI_difference")
statistics = difference.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(reducer2=ee.Reducer.mean(), sharedInputs=True)
    .combine(reducer2=ee.Reducer.stdDev(), sharedInputs=True),
    geometry=aoi,
    scale=10,
    maxPixels=1e8,
    tileScale=4,
).getInfo()
print(f"NDWI difference minimum: {statistics['NDWI_difference_min']:.4f}")
print(f"NDWI difference maximum: {statistics['NDWI_difference_max']:.4f}")
print(f"NDWI difference mean: {statistics['NDWI_difference_mean']:.4f}")
print(f"NDWI difference standard deviation: {statistics['NDWI_difference_stdDev']:.4f}")

visualization = {
    "min": -1,
    "max": 1,
    "palette": ["d73027", "ffffbf", "1a9850"],
}
ndwi_map = folium.Map(location=[21.675, 88.10], zoom_start=10)
tile_url = difference.getMapId(visualization)["tile_fetcher"].url_format
folium.TileLayer(
    tiles=tile_url,
    attr="Google Earth Engine",
    name="NDWI difference (2023 - 2017)",
    overlay=True,
    control=True,
).add_to(ndwi_map)
folium.LayerControl().add_to(ndwi_map)

output_path = Path(__file__).resolve().parent / "coastal_diff_map.html"
ndwi_map.save(str(output_path))
