from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


LEASE_BBOX = {
    "name": "chhaparwah_utcl_lease",
    "bounds": [80.577727, 23.655492, 80.586099, 23.659854],
}
ILLEGAL_SITE = {
    "name": "bhadawar_illegal_cluster",
    "center": [80.5668, 23.6938],
}
IMAGE_BOUNDS = [80.565, 23.650, 80.595, 23.700]
BANDS = ("B4", "B3", "B2")
CLOUD_SCL_CLASSES = (3, 8, 9, 10, 11)
OUTPUT_PATH = Path(__file__).resolve().parent / "lease_vs_illegal_context.png"


def mask_clouds(image):
    scl = image.select("SCL")
    clear_mask = scl.neq(CLOUD_SCL_CLASSES[0])
    for scl_class in CLOUD_SCL_CLASSES[1:]:
        clear_mask = clear_mask.And(scl.neq(scl_class))
    return image.updateMask(clear_mask)


def fetch_rgb():
    region = ee.Geometry.Rectangle(IMAGE_BOUNDS)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate("2024-01-01", "2025-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f"Sentinel-2 image count: {image_count}")
    if image_count == 0:
        raise RuntimeError("No Sentinel-2 images found for the 2024 area of interest.")

    native_projection = collection.first().select("B4").projection()
    composite = (
        collection.map(mask_clouds)
        .select(list(BANDS))
        .median()
        .reproject(native_projection)
    )
    sampled = (
        composite.select(list(BANDS))
        .reproject(native_projection)
        .sampleRectangle(region=region, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        band: np.asarray(values, dtype=float)
        for band, values in sampled["properties"].items()
    }
    shape = arrays["B4"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise RuntimeError("Sampled RGB bands do not align.")

    rgb = np.stack([arrays[band] for band in BANDS], axis=-1)
    return np.clip(rgb / 3000.0, 0, 1)


def main():
    ee.Initialize(project="ml-learning-env")
    rgb = fetch_rgb()
    west, south, east, north = IMAGE_BOUNDS

    fig, axis = plt.subplots(figsize=(12, 10))
    axis.imshow(rgb, extent=[west, east, south, north], interpolation="nearest")

    min_lon, min_lat, max_lon, max_lat = LEASE_BBOX["bounds"]
    lease_center = ((min_lon + max_lon) / 2, (min_lat + max_lat) / 2)
    illegal_lon, illegal_lat = ILLEGAL_SITE["center"]
    lease = ee.Geometry.Point(list(lease_center))
    illegal_site = ee.Geometry.Point(ILLEGAL_SITE["center"])
    distance_km = lease.distance(illegal_site, maxError=1).getInfo() / 1000

    axis.add_patch(
        Rectangle(
            (min_lon, min_lat),
            max_lon - min_lon,
            max_lat - min_lat,
            fill=False,
            edgecolor="yellow",
            linewidth=2,
            zorder=3,
        )
    )
    axis.annotate(
        "Licensed lease (Chhaparwah)",
        xy=lease_center,
        xytext=(8, -16),
        textcoords="offset points",
        color="yellow",
        fontsize=9,
        bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
        zorder=4,
    )

    axis.scatter(
        [illegal_lon],
        [illegal_lat],
        s=90,
        marker="o",
        facecolor="red",
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    axis.annotate(
        "Illegal mining cluster (Bhadawar)",
        xy=(illegal_lon, illegal_lat),
        xytext=(8, 8),
        textcoords="offset points",
        color="white",
        fontsize=9,
        bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
        zorder=4,
    )

    axis.plot(
        [lease_center[0], illegal_lon],
        [lease_center[1], illegal_lat],
        color="white",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
    )
    midpoint = (
        (lease_center[0] + illegal_lon) / 2,
        (lease_center[1] + illegal_lat) / 2,
    )
    axis.annotate(
        f"{distance_km:.2f} km",
        xy=midpoint,
        xytext=(6, 6),
        textcoords="offset points",
        color="white",
        fontsize=9,
        bbox={"facecolor": "black", "alpha": 0.7, "pad": 3},
        zorder=4,
    )

    axis.set_xlim(west, east)
    axis.set_ylim(south, north)
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title("Licensed lease and illegal mining cluster")
    axis.grid(color="white", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
