import csv
from collections import Counter
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "patches32_coastal"
CLASS_NAMES = ("eroding", "accreting", "stable")
SPLITS = {
    "train": ("train.csv",),
    "val": ("val.csv", "validation.csv"),
    "test": ("test.csv",),
}


def main() -> None:
    for split_name, filenames in SPLITS.items():
        csv_path = next(
            (
                DATA_DIR / filename
                for filename in filenames
                if (DATA_DIR / filename).is_file()
            ),
            None,
        )
        if csv_path is None:
            expected_files = ", ".join(filenames)
            raise FileNotFoundError(
                f"No {split_name} split found in {DATA_DIR}; expected {expected_files}"
            )

        with csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if "label" not in (reader.fieldnames or ()):
                raise ValueError(f"{csv_path} is missing the required 'label' column")
            counts = Counter(row["label"] for row in reader)

        unknown_labels = set(counts) - set(CLASS_NAMES)
        if unknown_labels:
            raise ValueError(f"Unknown labels in {csv_path}: {sorted(unknown_labels)}")

        class_counts = ", ".join(
            f"{class_name}={counts.get(class_name, 0)}" for class_name in CLASS_NAMES
        )
        print(f"{split_name}: {class_counts}")


if __name__ == "__main__":
    main()
