from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
BAND_COUNT = 4
SAMPLE_SIZE = 4_000
RANDOM_SEED = 42
PERCENTILES = (10, 33, 50, 66, 90)


def load_composite(year: int) -> np.ndarray:
    path = ROOT_DIR / f"hussain_sagar_{year}_oct_dec.npy"
    composite = np.load(path, allow_pickle=False)
    if composite.ndim != 3 or composite.shape[-1] != BAND_COUNT:
        raise ValueError(
            f"Expected {path} to contain an HxWx4 array in B4, B3, B2, B5 "
            f"order, got {composite.shape}"
        )
    return composite


def calculate_ndci(composite: np.ndarray) -> np.ndarray:
    red = composite[..., 0]
    red_edge = composite[..., 3]
    denominator = red_edge + red
    return np.divide(
        red_edge - red,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float32),
        where=denominator != 0,
    )


composite_2018 = load_composite(2018)
composite_2023 = load_composite(2023)
if composite_2018.shape != composite_2023.shape:
    raise ValueError(
        "Composite arrays must have matching shapes, got "
        f"{composite_2018.shape} and {composite_2023.shape}"
    )

ndci_diff = calculate_ndci(composite_2023) - calculate_ndci(composite_2018)
valid_values = ndci_diff[np.isfinite(ndci_diff)]
if valid_values.size < SAMPLE_SIZE:
    raise ValueError(
        f"Need {SAMPLE_SIZE} valid pixels to sample, found {valid_values.size}."
    )

rng = np.random.default_rng(RANDOM_SEED)
values = rng.choice(valid_values, size=SAMPLE_SIZE, replace=False)
percentiles = np.percentile(values, PERCENTILES)

print(f"Sampled pixels: {values.size}")
print(f"Mean: {values.mean():.4f}")
print(f"Standard deviation: {values.std():.4f}")
for percentile, value in zip(PERCENTILES, percentiles):
    print(f"{percentile}th percentile: {value:.4f}")

plt.hist(values, bins=50, color="forestgreen", edgecolor="white")
plt.axvline(0, color="black", linestyle="--", linewidth=1)
plt.title("Sampled NDCI Difference (2023 - 2018)")
plt.xlabel("NDCI difference")
plt.ylabel("Pixel count")
plt.tight_layout()
output_path = ROOT_DIR / "ndci_diff_histogram.png"
plt.savefig(output_path, dpi=150)
plt.close()
print(f"Saved histogram to: {output_path}")
