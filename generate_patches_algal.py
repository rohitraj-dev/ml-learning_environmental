import csv
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
PATCHES_DIR = ROOT_DIR / "patches32_algal"
PATCH_SIZE = 32
HALF_PATCH_SIZE = PATCH_SIZE // 2
EXPECTED_IMAGE_SHAPE = (449, 433, 4)
INPUT_BANDS = ("B4", "B3", "B2", "B5")
YEARS = (2018, 2023)
SAMPLE_CENTER_COUNT = 10_000
RANDOM_SEED = 42
DECLINE_THRESHOLD = -0.0036
BLOOM_THRESHOLD = 0.0465
CLASS_LABELS = ("decline", "stable", "bloom")


def load_composite(year: int) -> np.ndarray:
    path = ROOT_DIR / f"hussain_sagar_{year}_oct_dec.npy"
    composite = np.load(path, allow_pickle=False)
    if composite.shape != EXPECTED_IMAGE_SHAPE:
        raise ValueError(
            f"Expected {path} to have shape {EXPECTED_IMAGE_SHAPE} "
            f"in {', '.join(INPUT_BANDS)} order, got {composite.shape}"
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


composites = {year: load_composite(year) for year in YEARS}
if not all(np.issubdtype(image.dtype, np.number) for image in composites.values()):
    raise TypeError("Composite arrays must contain numeric values.")

ndci_diff = calculate_ndci(composites[2023]) - calculate_ndci(composites[2018])
height, width, _ = EXPECTED_IMAGE_SHAPE
valid_center_rows = height - PATCH_SIZE + 1
valid_center_columns = width - PATCH_SIZE + 1
valid_center_count = valid_center_rows * valid_center_columns

rng = np.random.default_rng(RANDOM_SEED)
sampled_center_count = min(SAMPLE_CENTER_COUNT, valid_center_count)
sampled_indices = rng.choice(
    valid_center_count,
    size=sampled_center_count,
    replace=False,
)

candidates = {label: [] for label in CLASS_LABELS}
for flat_index in sampled_indices:
    center_row = int(flat_index // valid_center_columns) + HALF_PATCH_SIZE
    center_column = int(flat_index % valid_center_columns) + HALF_PATCH_SIZE
    row_start = center_row - HALF_PATCH_SIZE
    column_start = center_column - HALF_PATCH_SIZE
    row_end = row_start + PATCH_SIZE
    column_end = column_start + PATCH_SIZE

    patch_2018 = composites[2018][row_start:row_end, column_start:column_end]
    patch_2023 = composites[2023][row_start:row_end, column_start:column_end]
    patch_ndci_diff = ndci_diff[row_start:row_end, column_start:column_end]
    if (
        patch_2018.shape != (PATCH_SIZE, PATCH_SIZE, len(INPUT_BANDS))
        or patch_2023.shape != (PATCH_SIZE, PATCH_SIZE, len(INPUT_BANDS))
        or not np.isfinite(patch_2018).all()
        or not np.isfinite(patch_2023).all()
        or not np.isfinite(patch_ndci_diff).all()
    ):
        continue

    mean_ndci_diff = float(patch_ndci_diff.mean())
    if mean_ndci_diff < DECLINE_THRESHOLD:
        label = "decline"
    elif mean_ndci_diff > BLOOM_THRESHOLD:
        label = "bloom"
    else:
        label = "stable"

    patch = np.concatenate((patch_2018, patch_2023), axis=-1).astype(
        np.float32,
        copy=False,
    )
    candidates[label].append(
        {
            "array": patch,
            "mean_ndci_diff": mean_ndci_diff,
        }
    )

print(f"Sampled patch centers: {sampled_center_count}")
print("Per-class candidate counts before balancing:")
for label in CLASS_LABELS:
    print(f"  {label}: {len(candidates[label])}")

if any(not candidates[label] for label in CLASS_LABELS):
    raise RuntimeError(
        "Cannot balance patches because at least one class has no valid candidates."
    )

balanced_count = min(len(candidates[label]) for label in CLASS_LABELS)
patches_by_class = {}
for label in CLASS_LABELS:
    selected_indices = rng.choice(
        len(candidates[label]),
        size=balanced_count,
        replace=False,
    )
    patches_by_class[label] = [
        candidates[label][int(index)] for index in selected_indices
    ]

PATCHES_DIR.mkdir(parents=True, exist_ok=True)
records = []
for label in CLASS_LABELS:
    for patch in patches_by_class[label]:
        filename = f"patch_{len(records) + 1:05d}.npy"
        np.save(PATCHES_DIR / filename, patch["array"], allow_pickle=False)
        records.append(
            {
                "filename": filename,
                "mean_ndci_diff": patch["mean_ndci_diff"],
                "label": label,
            }
        )

with (PATCHES_DIR / "labels.csv").open(
    "w",
    newline="",
    encoding="utf-8",
) as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "mean_ndci_diff", "label"],
    )
    writer.writeheader()
    writer.writerows(records)

print("Per-class counts after balancing:")
for label in CLASS_LABELS:
    print(f"  {label}: {len(patches_by_class[label])}")
print(f"Saved {len(records)} patches and labels to {PATCHES_DIR}")
