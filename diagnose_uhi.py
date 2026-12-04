import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


DATA_DIR = Path(__file__).resolve().parent / "patches32"
LABELS_PATH = DATA_DIR / "labels.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
LABEL_COLORS = {"hot": "red", "normal": "gray", "cool": "blue"}


def main() -> None:
    with LABELS_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = {"filename", "mean_lst", "label"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{LABELS_PATH} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"No patch labels found in {LABELS_PATH}")

    mean_lst_values = []
    brightness_values = []
    records_by_label = {label: [] for label in LABEL_COLORS}
    for row in rows:
        label = row["label"]
        if label not in LABEL_COLORS:
            raise ValueError(f"Unknown label in {LABELS_PATH}: {label!r}")

        with Image.open(DATA_DIR / row["filename"]) as image:
            rgb_image = image.convert("RGB")
            brightness = float(np.asarray(rgb_image, dtype=np.float32).mean())

        mean_lst = float(row["mean_lst"])
        mean_lst_values.append(mean_lst)
        brightness_values.append(brightness)
        records_by_label[label].append((row, mean_lst, brightness))

    correlation = float(np.corrcoef(mean_lst_values, brightness_values)[0, 1])
    print(f"Pearson correlation (mean_lst vs mean RGB brightness): {correlation:.4f}")

    plt.figure(figsize=(9, 6))
    for label, color in LABEL_COLORS.items():
        label_records = records_by_label[label]
        plt.scatter(
            [mean_lst for _, mean_lst, _ in label_records],
            [brightness for _, _, brightness in label_records],
            color=color,
            label=label,
            alpha=0.75,
        )

    plt.xlabel("Mean LST")
    plt.ylabel("Mean RGB brightness")
    plt.title(f"Patch Brightness vs Mean LST (Pearson r = {correlation:.3f})")
    plt.legend(title="Class")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "uhi_brightness_vs_lst.png")
    plt.close()

    rng = random.Random(42)
    samples_per_class = 5
    fig, axes = plt.subplots(3, samples_per_class, figsize=(15, 9))
    for row_index, label in enumerate(LABEL_COLORS):
        label_records = records_by_label[label]
        if len(label_records) < samples_per_class:
            raise ValueError(
                f"Expected at least {samples_per_class} {label!r} patches, "
                f"found {len(label_records)}"
            )
        for column_index, (row, _, _) in enumerate(
            rng.sample(label_records, samples_per_class)
        ):
            with Image.open(DATA_DIR / row["filename"]) as image:
                axes[row_index, column_index].imshow(image.convert("RGB"))
            axes[row_index, column_index].set_title(label)
            axes[row_index, column_index].axis("off")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "uhi_class_samples.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
