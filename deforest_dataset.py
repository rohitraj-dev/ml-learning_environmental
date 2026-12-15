import csv
import json
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


LABEL_MAP = {"loss": 0, "stable": 1, "gain": 2}
CSV_COLUMNS = ["filename", "label"]
PATCH_SHAPE_HWC = (32, 32, 6)
CHANNEL_COUNT = 6


def create_splits(data_dir: str | Path) -> None:
    data_dir = Path(data_dir)
    labels_path = data_dir / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing_columns = set(CSV_COLUMNS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{labels_path} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        rows = [
            {column: row[column] for column in CSV_COLUMNS}
            for row in reader
        ]

    if not rows:
        raise ValueError(f"No patch labels found in {labels_path}")

    unknown_labels = {row["label"] for row in rows} - LABEL_MAP.keys()
    if unknown_labels:
        raise ValueError(f"Unknown labels in {labels_path}: {sorted(unknown_labels)}")

    train_rows, remaining_rows = train_test_split(
        rows,
        test_size=0.30,
        random_state=42,
        stratify=[row["label"] for row in rows],
    )
    validation_rows, test_rows = train_test_split(
        remaining_rows,
        test_size=0.50,
        random_state=42,
        stratify=[row["label"] for row in remaining_rows],
    )

    for filename, split_rows in (
        ("train.csv", train_rows),
        ("validation.csv", validation_rows),
        ("test.csv", test_rows),
    ):
        with (data_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(split_rows)

    with (data_dir / "label_map.json").open("w", encoding="utf-8") as file:
        json.dump(LABEL_MAP, file, indent=2)
        file.write("\n")


class DeforestDatasetV2(Dataset):
    """Load six-channel deforestation patches and class labels from a split CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path | None = None,
        transform: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.csv_path.parent
        self.transform = transform

        label_map_path = self.csv_path.parent / "label_map.json"
        with label_map_path.open(encoding="utf-8") as file:
            self.class_to_label: dict[str, int] = json.load(file)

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
                class_name = row["label"]
                if class_name not in self.class_to_label:
                    raise ValueError(
                        f"Unknown class {class_name!r} on row {row_number} of "
                        f"{self.csv_path}"
                    )

                image_path = Path(row["filename"])
                if image_path.is_absolute():
                    raise ValueError(
                        f"Filename must be relative on row {row_number} of "
                        f"{self.csv_path}: {row['filename']!r}"
                    )
                self.samples.append((image_path, self.class_to_label[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        relative_path, label = self.samples[index]
        image_path = self.root_dir / relative_path
        patch = np.load(image_path, allow_pickle=False)
        if patch.shape != PATCH_SHAPE_HWC:
            raise ValueError(
                f"Expected a 32x32x6 patch in {image_path}, got {patch.shape}"
            )
        if not np.isfinite(patch).all():
            raise ValueError(f"Patch contains non-finite values: {image_path}")

        image = torch.from_numpy(np.array(patch, dtype=np.float32, copy=True))
        image = image.permute(2, 0, 1)
        if self.transform is not None:
            image = self.transform(image)
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(np.array(image, copy=True))
            if image.ndim == 3 and image.shape[-1] == CHANNEL_COUNT:
                image = image.permute(2, 0, 1)
            image = image.to(dtype=torch.float32)
        return image, label


if __name__ == "__main__":
    patches_dir = Path(__file__).resolve().parent / "patches32_deforest"
    create_splits(patches_dir)

    for filename in ("train.csv", "validation.csv", "test.csv"):
        split_path = patches_dir / filename
        with split_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        counts = Counter(row["label"] for row in rows)
        class_counts = ", ".join(
            f"{class_name}={counts.get(class_name, 0)}" for class_name in LABEL_MAP
        )
        print(f"{split_path.stem}: {len(rows)} samples ({class_counts})")

    train_dataset = DeforestDatasetV2(
        patches_dir / "train.csv",
        root_dir=patches_dir,
    )
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    images, labels = next(iter(train_loader))
    print(f"Train dataset length: {len(train_dataset)}")
    print(f"Smoke test batch shape: {tuple(images.shape)}")
