import ee
import numpy as np
import matplotlib.pyplot as plt

SITES = {
    "bhalswa": [77.153, 28.738, 77.163, 28.748],
    "okhla": [77.280, 28.506, 77.290, 28.516],
}


def fetch_rgb(site_name, aoi_coordinates):
    aoi = ee.Geometry.Rectangle(aoi_coordinates)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    native_proj = collection.first().select("B4").projection()
    composite = collection.select(["B4", "B3", "B2"]).median().reproject(native_proj)
    sampled = composite.reproject(native_proj).sampleRectangle(
        region=aoi, defaultValue=0, properties=[]
    ).getInfo()
    r = np.asarray(sampled["properties"]["B4"], dtype=float)
    g = np.asarray(sampled["properties"]["B3"], dtype=float)
    b = np.asarray(sampled["properties"]["B2"], dtype=float)
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)
    return rgb


def main():
    ee.Initialize(project="ml-learning-env")
    for site_name, aoi in SITES.items():
        rgb = fetch_rgb(site_name, aoi)
        rows, cols = rgb.shape[0], rgb.shape[1]
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(rgb)
        ax.set_xticks(np.arange(0, cols, 5))
        ax.set_yticks(np.arange(0, rows, 5))
        ax.set_xticklabels(np.arange(0, cols, 5), fontsize=6, rotation=90)
        ax.set_yticklabels(np.arange(0, rows, 5), fontsize=6)
        ax.grid(True, color="yellow", linewidth=0.3, alpha=0.6)
        ax.set_title(f"{site_name} ({rows} rows x {cols} cols)")
        out_path = f"pixel_grid_{site_name}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved {out_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()