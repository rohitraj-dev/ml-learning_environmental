import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class EuroSATDataset(Dataset):
    """Load EuroSAT RGB images and labels from a split CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir)
        self.transform = transform

        label_map_path = self.csv_path.parent / "label_map.json"
        if not label_map_path.is_file():
            label_map_path = self.root_dir / "label_map.json"
        if not label_map_path.is_file():
            raise FileNotFoundError(
                f"Could not find label_map.json beside {self.csv_path} or in "
                f"{self.root_dir}"
            )

        with label_map_path.open(encoding="utf-8") as file:
            label_map: dict[str, Any] = json.load(file)
        self.class_to_label = self._normalize_label_map(label_map, label_map_path)

        with self.csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required_columns = {"Filename", "Label", "ClassName"}
            missing_columns = required_columns - set(reader.fieldnames or ())
            if missing_columns:
                raise ValueError(
                    f"{self.csv_path} is missing required columns: "
                    f"{', '.join(sorted(missing_columns))}"
                )
            self.samples = []
            for row_number, row in enumerate(reader, start=2):
                class_name = row["ClassName"]
                try:
                    label = int(row["Label"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid label on row {row_number} of {self.csv_path}: "
                        f"{row['Label']!r}"
                    ) from error

                expected_label = self.class_to_label.get(class_name)
                if expected_label is None:
                    raise ValueError(
                        f"Class {class_name!r} on row {row_number} of "
                        f"{self.csv_path} is missing from {label_map_path}"
                    )
                if label != expected_label:
                    raise ValueError(
                        f"Label mismatch on row {row_number} of {self.csv_path}: "
                        f"{class_name!r} maps to {expected_label}, not {label}"
                    )

                image_path = Path(row["Filename"])
                if image_path.is_absolute():
                    raise ValueError(
                        f"Filename must be relative on row {row_number} of "
                        f"{self.csv_path}: {row['Filename']!r}"
                    )
                self.samples.append((image_path, label))

    @staticmethod
    def _normalize_label_map(
        label_map: dict[str, Any], label_map_path: Path
    ) -> dict[str, int]:
        """Accept class-to-index or index-to-class JSON mappings."""
        if not isinstance(label_map, dict):
            raise ValueError(f"{label_map_path} must contain a JSON object")

        class_to_label: dict[str, int] = {}
        labels: set[int] = set()
        for key, value in label_map.items():
            if isinstance(value, int) and not isinstance(value, bool):
                class_name, label = key, value
            elif isinstance(key, str) and key.isdigit() and isinstance(value, str):
                class_name, label = value, int(key)
            else:
                raise ValueError(
                    f"Invalid entry in {label_map_path}: {key!r}: {value!r}"
                )
            if class_name in class_to_label:
                raise ValueError(
                    f"Duplicate class {class_name!r} in {label_map_path}"
                )
            if label in labels:
                raise ValueError(f"Duplicate label {label} in {label_map_path}")
            class_to_label[class_name] = label
            labels.add(label)
        return class_to_label

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        relative_path, label = self.samples[index]
        image_path = self.root_dir / relative_path
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            if not isinstance(image, torch.Tensor):
                image = torch.from_numpy(np.array(image, copy=True))
                if image.ndim == 3:
                    image = image.permute(2, 0, 1)
                image = image.to(dtype=torch.float32).div_(255)
        return image, label
