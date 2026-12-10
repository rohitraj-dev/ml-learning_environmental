from pathlib import Path

import ee
import folium


ee.Initialize(project="ml-learning-env")

aoi = ee.Geometry.Rectangle([88.00, 21.60, 88.20, 21.75])
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
visualization = {"min": -1, "max": 1, "palette": ["8c510a", "f5f5f5", "2166ac"]}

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
    ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
    mean_ndwi = ndwi.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi,
        scale=10,
        maxPixels=1e8,
        tileScale=4,
    ).getInfo()["NDWI"]
    print(f"{year} mean NDWI: {mean_ndwi:.4f}")
    ndwi_by_year[year] = ndwi

ndwi_map = folium.Map(location=[21.675, 88.10], zoom_start=10)
for year, ndwi in ndwi_by_year.items():
    tile_url = ndwi.getMapId(visualization)["tile_fetcher"].url_format
    folium.TileLayer(
        tiles=tile_url,
        attr="Google Earth Engine",
        name=f"NDWI {year}",
        overlay=True,
        control=True,
    ).add_to(ndwi_map)

folium.LayerControl().add_to(ndwi_map)
output_path = Path(__file__).resolve().parent / "coastal_ndwi_map.html"
ndwi_map.save(str(output_path))
