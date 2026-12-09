import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_water"
LABELS_PATH = DATA_DIR / "labels.csv"
OUTPUT_PATH = PROJECT_DIR / "water_class_samples.png"
LABELS = ("water", "non-water")
SAMPLES_PER_CLASS = 8


def normalize_patch_for_display(patch: np.ndarray) -> np.ndarray:
    lower, upper = np.percentile(patch, (2, 98))
    if lower == upper:
        return np.zeros_like(patch, dtype=np.float32)
    return np.clip((patch - lower) / (upper - lower), 0, 1)


def main() -> None:
    with LABELS_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = {"filename", "mean_ndwi", "label"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{LABELS_PATH} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        records_by_label = {label: [] for label in LABELS}
        for row in reader:
            if row["label"] not in records_by_label:
                raise ValueError(f"Unknown label in {LABELS_PATH}: {row['label']!r}")
            records_by_label[row["label"]].append(row)

    rng = random.Random(42)
    figure, axes = plt.subplots(2, SAMPLES_PER_CLASS, figsize=(16, 5))
    for row_index, label in enumerate(LABELS):
        records = records_by_label[label]
        if len(records) < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Expected at least {SAMPLES_PER_CLASS} {label!r} patches, "
                f"found {len(records)}"
            )

        for axis, row in zip(
            axes[row_index],
            rng.sample(records, SAMPLES_PER_CLASS),
        ):
            patch = np.load(DATA_DIR / row["filename"], allow_pickle=False)
            if patch.shape != (32, 32, 3):
                raise ValueError(
                    f"Expected a 32x32 RGB patch for {row['filename']}, "
                    f"got {patch.shape}"
                )
            axis.imshow(normalize_patch_for_display(patch))
            axis.set_title(
                f"{row['label']}, ndwi={float(row['mean_ndwi']):.2f}",
                fontsize=8,
            )
            axis.axis("off")

        axes[row_index, 0].set_ylabel(label, fontsize=12)

    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved water class samples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
