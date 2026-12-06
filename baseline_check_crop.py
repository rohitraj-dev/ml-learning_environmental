import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold


DATA_DIR = Path(__file__).resolve().parent / "patches32_crop"
LABELS_PATH = DATA_DIR / "labels.csv"
LABEL_MAP_PATH = DATA_DIR / "label_map.json"


def main() -> None:
    with LABEL_MAP_PATH.open(encoding="utf-8") as file:
        class_to_label: dict[str, int] = json.load(file)

    with LABELS_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = {"filename", "label"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{LABELS_PATH} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"No patch labels found in {LABELS_PATH}")

    features = []
    labels = []
    for row in rows:
        label = row["label"]
        if label not in class_to_label:
            raise ValueError(f"Unknown label in {LABELS_PATH}: {label!r}")

        with Image.open(DATA_DIR / row["filename"]) as image:
            rgb_image = image.convert("RGB")
            features.append(np.asarray(rgb_image, dtype=np.float32).mean(axis=(0, 1)))
        labels.append(class_to_label[label])

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []
    dummy_accuracies = []

    for train_indices, test_indices in cross_validator.split(x, y):
        model = LogisticRegression(max_iter=1000)
        model.fit(x[train_indices], y[train_indices])
        predictions = model.predict(x[test_indices])
        fold_accuracies.append(accuracy_score(y[test_indices], predictions))

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(x[train_indices], y[train_indices])
        dummy_predictions = dummy.predict(x[test_indices])
        dummy_accuracies.append(accuracy_score(y[test_indices], dummy_predictions))

    print(
        "Mean 5-fold cross-validation accuracy: "
        f"{np.mean(fold_accuracies):.4f} +/- {np.std(fold_accuracies):.4f}"
    )
    print(
        "Dummy most-frequent-class 5-fold accuracy: "
        f"{np.mean(dummy_accuracies):.4f} +/- {np.std(dummy_accuracies):.4f}"
    )


if __name__ == "__main__":
    main()
