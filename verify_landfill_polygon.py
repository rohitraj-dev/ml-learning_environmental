from pathlib import Path

import ee
import geemap


ee.Initialize(project="ml-learning-env")

polygon_coords = [
    [77.3229, 28.6166],
    [77.3273, 28.6213],
    [77.3310, 28.6255],
    [77.3339, 28.6289],
    [77.3284, 28.6301],
    [77.3247, 28.6290],
    [77.3178, 28.6267],
    [77.3195, 28.6236],
    [77.3204, 28.6212],
    [77.3229, 28.6166],
]
landfill_polygon = ee.Geometry.Polygon([polygon_coords])
AOI = ee.Geometry.Rectangle([77.310, 28.610, 77.345, 28.635])

images = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate("2023-01-01", "2024-01-01")
)
if images.size().getInfo() == 0:
    raise RuntimeError("No Sentinel-2 images found for the AOI and date range.")

composite = images.median().select(["B4", "B3", "B2"])
landfill_map = geemap.Map(center=[28.6225, 77.3275], zoom=14)
landfill_map.addLayer(
    composite,
    {"min": 0, "max": 3000},
    "Sentinel-2 2023 True Color",
)
landfill_map.addLayer(
    landfill_polygon,
    {"color": "FF0000", "fillColor": "00000000", "width": 3},
    "Landfill boundary",
)

output_path = Path(__file__).resolve().parent / "verify_landfill_polygon.html"
landfill_map.to_html(str(output_path))
print(f"Saved map to: {output_path}")
