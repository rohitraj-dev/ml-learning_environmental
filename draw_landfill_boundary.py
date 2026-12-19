from pathlib import Path

import ee
import folium
import geemap
from folium.plugins import Draw
from geemap.ee_tile_layers import EEFoliumTileLayer


ee.Initialize(project="ml-learning-env")

CENTER = [28.6235, 77.324]
OUTPUT_PATH = Path(__file__).resolve().parent / "draw_landfill_boundary.html"
AOI = ee.Geometry.Point([CENTER[1], CENTER[0]]).buffer(2_000)

images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2024-01-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
)
if images.size().getInfo() == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.median().select(["B4", "B3", "B2"])

landfill_map = folium.Map(location=CENTER, zoom_start=17)
EEFoliumTileLayer(
    composite,
    {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000},
    "Sentinel-2 2023 True Color",
).add_to(landfill_map)
Draw(
    export=False,
    draw_options={
        "polyline": False,
        "polygon": {"allowIntersection": False},
        "rectangle": False,
        "circle": False,
        "marker": False,
        "circlemarker": False,
    },
).add_to(landfill_map)
folium.LatLngPopup().add_to(landfill_map)

print("Draw a polygon around the landfill mound, then run export_landfill_polygon.py")
landfill_map.save(str(OUTPUT_PATH))
print(f"Saved map to: {OUTPUT_PATH}")
