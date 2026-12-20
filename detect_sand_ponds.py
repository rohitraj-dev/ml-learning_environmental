from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage.measure import perimeter


SITES = [
    {"name": "son_obra", "aoi": [82.960, 24.440, 82.980, 24.460]},
    {"name": "yamuna_loni", "aoi": [77.224, 28.762, 77.244, 28.782]},
    {"name": "cauvery_mayanur", "aoi": [78.207917, 10.951250, 78.242139, 10.965972]},
]
BANDS = ("B2", "B3", "B4", "B8", "B11")
OUTPUT_DIR = Path(__file__).resolve().parent
MIN_POND_SIZE = 15
MAX_DIST_FROM_CHANNEL = 40


def fetch_site_arrays(site):
    aoi = ee.Geometry.Rectangle(site["aoi"])
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate("2023-01-01", "2024-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = collection.size().getInfo()
    print(f'{site["name"]} image count: {image_count}')
    if image_count == 0:
        raise RuntimeError(f'No Sentinel-2 images found for {site["name"]}.')

    native_projection = collection.first().select("B4").projection()
    composite = collection.select(list(BANDS)).median().reproject(native_projection)
    ndwi = composite.expression(
        "(GREEN - NIR) / (GREEN + NIR)",
        {"GREEN": composite.select("B3"), "NIR": composite.select("B8")},
    ).rename("NDWI")
    ndvi = composite.expression(
        "(NIR - RED) / (NIR + RED)",
        {"NIR": composite.select("B8"), "RED": composite.select("B4")},
    ).rename("NDVI")
    bsi = composite.expression(
        "((SWIR + RED) - (NIR + BLUE)) / "
        "((SWIR + RED) + (NIR + BLUE))",
        {
            "SWIR": composite.select("B11"),
            "RED": composite.select("B4"),
            "NIR": composite.select("B8"),
            "BLUE": composite.select("B2"),
        },
    ).rename("BSI")
    sampled = (
        composite.addBands([ndwi, ndvi, bsi])
        .select(["B4", "B3", "B2", "NDWI", "NDVI", "BSI"])
        .reproject(native_projection)
        .sampleRectangle(region=aoi, defaultValue=0, properties=[])
        .getInfo()
    )
    arrays = {
        band: np.asarray(values, dtype=float)
        for band, values in sampled["properties"].items()
    }
    shape = arrays["NDWI"].shape
    if any(array.shape != shape for array in arrays.values()):
        raise RuntimeError(f"Sampled bands and indices do not align for {site['name']}.")

    rgb = np.stack([arrays[band] for band in ("B4", "B3", "B2")], axis=-1)
    arrays["rgb"] = np.clip(rgb / 3000.0, 0, 1)
    return arrays


def detect_components(ndwi, ndvi, bsi):
    water_mask = ndwi > 0.0
    water_mask = ndimage.binary_closing(
        water_mask,
        structure=np.ones((5, 5)),
        iterations=2,
    )
    sand_mask = (ndvi < 0.25) & (bsi > 0.05)
    sand_zone = ndimage.binary_dilation(
        sand_mask,
        structure=np.ones((5, 5)),
        iterations=2,
    )
    labels, component_count = ndimage.label(water_mask)
    if component_count == 0:
        raise RuntimeError("No water components found.")

    component_sizes = np.bincount(labels.ravel())
    main_channel_label = int(np.argmax(component_sizes[1:]) + 1)
    main_channel_mask = labels == main_channel_label
    distance_to_channel = ndimage.distance_transform_edt(~main_channel_mask)
    secondary_labels = []
    mean_distances = {}
    for label in range(1, component_count + 1):
        area = component_sizes[label]
        if label == main_channel_label or area < MIN_POND_SIZE:
            continue
        pond_mask = labels == label
        sand_overlap = np.count_nonzero(pond_mask & sand_zone) / area
        if sand_overlap >= 0.3 and compute_circularity(pond_mask) >= 0.35:
            pond_coordinates = np.argwhere(pond_mask)
            mean_dist_from_channel = distance_to_channel[
                pond_coordinates[:, 0], pond_coordinates[:, 1]
            ].mean()
            if mean_dist_from_channel <= MAX_DIST_FROM_CHANNEL:
                secondary_labels.append(label)
                mean_distances[label] = mean_dist_from_channel
    return labels, main_channel_label, secondary_labels, component_sizes, mean_distances


def compute_circularity(pond_mask):
    area = np.count_nonzero(pond_mask)
    pond_perimeter = perimeter(pond_mask)
    return 4 * np.pi * area / pond_perimeter**2


def add_component_boundary(overlay, component_mask, color):
    boundary = component_mask & ~ndimage.binary_erosion(
        component_mask,
        structure=np.ones((3, 3), dtype=bool),
        border_value=0,
    )
    overlay[boundary] = (*color, 1.0)


def save_visualization(site_name, rgb, labels, main_channel_label, secondary_labels):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB thumbnail")

    axes[1].imshow(rgb)
    overlay = np.zeros((*labels.shape, 4), dtype=float)
    add_component_boundary(overlay, labels == main_channel_label, (0, 0, 1))
    for label in secondary_labels:
        add_component_boundary(overlay, labels == label, (1, 0, 0))
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("Main channel (blue) and secondary ponds (red)")

    for axis in axes:
        axis.axis("off")
    fig.suptitle(site_name)
    fig.tight_layout()
    output_path = OUTPUT_DIR / f"sandmining_ponds_{site_name}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path.name}")


def report_secondary_ponds(
    site_name, labels, secondary_labels, component_sizes, mean_distances
):
    print(f"{site_name} secondary ponds found: {len(secondary_labels)}")
    for pond_number, label in enumerate(secondary_labels, start=1):
        pond_mask = labels == label
        centroid = np.argwhere(pond_mask).mean(axis=0)
        print(
            f"  Pond {pond_number}: {component_sizes[label]} pixels, "
            f"circularity={compute_circularity(pond_mask):.3f}, "
            f"mean_dist_from_channel={mean_distances[label]:.1f}, "
            f"centroid (row, col)=({centroid[0]:.1f}, {centroid[1]:.1f})"
        )


def main():
    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        arrays = fetch_site_arrays(site)
        (
            labels,
            main_label,
            pond_labels,
            component_sizes,
            mean_distances,
        ) = detect_components(arrays["NDWI"], arrays["NDVI"], arrays["BSI"])
        report_secondary_ponds(
            site["name"],
            labels,
            pond_labels,
            component_sizes,
            mean_distances,
        )
        save_visualization(
            site["name"],
            arrays["rgb"],
            labels,
            main_label,
            pond_labels,
        )


if __name__ == "__main__":
    main()
