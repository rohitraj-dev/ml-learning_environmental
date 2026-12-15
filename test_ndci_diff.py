from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
BAND_COUNT = 4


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

ndci_2018 = calculate_ndci(composite_2018)
ndci_2023 = calculate_ndci(composite_2023)
ndci_diff = ndci_2023 - ndci_2018

print(f"NDCI diff mean: {np.nanmean(ndci_diff):.4f}")
print(f"NDCI diff minimum: {np.nanmin(ndci_diff):.4f}")
print(f"NDCI diff maximum: {np.nanmax(ndci_diff):.4f}")

diff_limit = float(np.nanmax(np.abs(ndci_diff)))
if diff_limit == 0:
    diff_limit = 1.0

figure, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
for axis, image, title in (
    (axes[0], ndci_2018, "2018 NDCI"),
    (axes[1], ndci_2023, "2023 NDCI"),
):
    plot = axis.imshow(image, cmap="RdYlGn", vmin=-1, vmax=1)
    axis.set_title(title)
    axis.axis("off")
    figure.colorbar(plot, ax=axis, label="NDCI", fraction=0.046, pad=0.04)

diff_plot = axes[2].imshow(
    ndci_diff,
    cmap="RdBu_r",
    vmin=-diff_limit,
    vmax=diff_limit,
)
axes[2].set_title("NDCI Difference (2023 - 2018)")
axes[2].axis("off")
figure.colorbar(
    diff_plot,
    ax=axes[2],
    label="NDCI difference",
    fraction=0.046,
    pad=0.04,
)

output_path = ROOT_DIR / "ndci_diff_2018_2023.png"
figure.savefig(output_path, dpi=150)
plt.close(figure)
print(f"Saved NDCI comparison map to: {output_path}")
