import matplotlib.pyplot as plt
import numpy as np

from generate_patches_sandmining import (
    OUTPUT_DIR,
    SITES,
    create_masks,
    fetch_site_arrays,
)


PADDING = 15
FIGURE_SIDE_INCHES = 18
DPI = 300


def save_sand_region_zoom(site_name, rgb, sand_mask):
    rows, cols = sand_mask.shape
    sand_pixels = np.argwhere(sand_mask)
    if sand_pixels.size == 0:
        raise RuntimeError(f"No sand-mask pixels found for {site_name}.")

    min_row, min_col = sand_pixels.min(axis=0)
    max_row, max_col = sand_pixels.max(axis=0)
    row_start = max(0, min_row - PADDING)
    row_end = min(rows, max_row + PADDING + 1)
    col_start = max(0, min_col - PADDING)
    col_end = min(cols, max_col + PADDING + 1)
    rgb_crop = rgb[row_start:row_end, col_start:col_end]

    crop_height, crop_width = rgb_crop.shape[:2]
    scale = FIGURE_SIDE_INCHES / max(crop_height, crop_width)
    fig, axis = plt.subplots(
        figsize=(crop_width * scale, crop_height * scale)
    )
    axis.imshow(rgb_crop, interpolation="nearest")
    axis.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    output_path = OUTPUT_DIR / f"zoom_sand_{site_name}.png"
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(
        f"Saved {output_path.name} "
        f"(crop {crop_height}x{crop_width}, {int(sand_mask.sum())} sand pixels)"
    )


def main():
    import ee

    ee.Initialize(project="ml-learning-env")
    for site in SITES:
        arrays = fetch_site_arrays(site)
        _, sand_mask = create_masks(arrays)
        save_sand_region_zoom(site["name"], arrays["rgb"], sand_mask)


if __name__ == "__main__":
    main()
