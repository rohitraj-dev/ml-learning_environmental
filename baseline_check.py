import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold


DATA_DIR = Path(__file__).resolve().parent / "patches32"
LABELS_PATH = DATA_DIR / "labels.csv"
CLASS_NAMES = ("hot", "normal", "cool")


def main() -> None:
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
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown label in {LABELS_PATH}: {label!r}")

        with Image.open(DATA_DIR / row["filename"]) as image:
            rgb_image = image.convert("RGB")
            features.append(np.asarray(rgb_image, dtype=np.float32).mean(axis=(0, 1)))
        labels.append(label)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []
    first_fold_confusion = None

    for fold_number, (train_indices, test_indices) in enumerate(
        cross_validator.split(x, y), start=1
    ):
        model = LogisticRegression(max_iter=1000)
        model.fit(x[train_indices], y[train_indices])
        predictions = model.predict(x[test_indices])
        fold_accuracies.append(accuracy_score(y[test_indices], predictions))

        if fold_number == 1:
            first_fold_confusion = confusion_matrix(
                y[test_indices],
                predictions,
                labels=CLASS_NAMES,
            )

    print(f"Mean 5-fold cross-validation accuracy: {np.mean(fold_accuracies):.4f}")
    print(f"Confusion matrix for fold 1 (labels: {', '.join(CLASS_NAMES)}):")
    print(first_fold_confusion)


if __name__ == "__main__":
    main()
