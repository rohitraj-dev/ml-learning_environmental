import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


class WildlifeDataset(Dataset):
    """Load RGB wildlife patches and integer labels from a split CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.csv_path.parent

        with self.csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required_columns = {"filename", "label"}
            missing_columns = required_columns - set(reader.fieldnames or ())
            if missing_columns:
                raise ValueError(
                    f"{self.csv_path} is missing required columns: "
                    f"{', '.join(sorted(missing_columns))}"
                )

            self.samples = []
            for row_number, row in enumerate(reader, start=2):
                image_path = Path(row["filename"])
                if image_path.is_absolute():
                    raise ValueError(
                        f"Filename must be relative on row {row_number} of "
                        f"{self.csv_path}: {row['filename']!r}"
                    )
                try:
                    label = int(row["label"])
                except ValueError as error:
                    raise ValueError(
                        f"Invalid label on row {row_number} of {self.csv_path}: "
                        f"{row['label']!r}"
                    ) from error
                self.samples.append((image_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        relative_path, label = self.samples[index]
        image_path = self.root_dir / relative_path
        patch = np.load(image_path, allow_pickle=False)
        if patch.shape != (32, 32, 3):
            raise ValueError(
                f"Expected a 32x32 RGB patch in {image_path}, got {patch.shape}"
            )
        if not np.issubdtype(patch.dtype, np.number) or not np.isfinite(patch).all():
            raise ValueError(f"Patch contains invalid pixel values: {image_path}")
        if np.any((patch < 0) | (patch > 255)):
            raise ValueError(f"Patch pixel values must be in [0, 255]: {image_path}")

        image = np.asarray(patch, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return image_tensor, label


def create_splits(data_dir: str | Path) -> None:
    data_dir = Path(data_dir)
    labels_path = data_dir / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        if not columns or "filename" not in columns or "label" not in columns:
            raise ValueError(
                f"{labels_path} must contain 'filename' and 'label' columns"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"No patch labels found in {labels_path}")

    labels = [row["label"] for row in rows]
    train_rows, remaining_rows = train_test_split(
        rows,
        test_size=0.30,
        random_state=42,
        stratify=labels,
    )
    val_rows, test_rows = train_test_split(
        remaining_rows,
        test_size=0.50,
        random_state=42,
        stratify=[row["label"] for row in remaining_rows],
    )

    for filename, split_rows in (
        ("train.csv", train_rows),
        ("val.csv", val_rows),
        ("test.csv", test_rows),
    ):
        with (data_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(split_rows)

        counts = Counter(row["label"] for row in split_rows)
        distribution = ", ".join(
            f"{label}={counts[label]}" for label in sorted(set(labels))
        )
        print(f"{filename[:-4]}: {len(split_rows)} samples ({distribution})")


if __name__ == "__main__":
    wildlife_dir = Path(__file__).resolve().parent / "patches32_wildlife"
    create_splits(wildlife_dir)
