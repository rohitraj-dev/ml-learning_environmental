import csv
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)


DATA_DIR = Path(__file__).resolve().parent / "patches32_algal"
LABELS_CSV_PATH = DATA_DIR / "labels.csv"
LABEL_MAP = {"decline": 0, "stable": 1, "bloom": 2}
PATCH_SHAPE_HWC = (32, 32, 8)
RGB_CHANNELS_2023 = slice(4, 7)


def main() -> None:
    with LABELS_CSV_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = {"filename", "label"}
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{LABELS_CSV_PATH} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"No patch labels found in {LABELS_CSV_PATH}")

    features = []
    labels = []
    for row_number, row in enumerate(rows, start=2):
        class_name = row["label"]
        if class_name not in LABEL_MAP:
            raise ValueError(
                f"Unknown class {class_name!r} on row {row_number} of "
                f"{LABELS_CSV_PATH}"
            )

        image_path = Path(row["filename"])
        if image_path.is_absolute():
            raise ValueError(
                f"Filename must be relative on row {row_number} of "
                f"{LABELS_CSV_PATH}: {row['filename']!r}"
            )

        patch_path = DATA_DIR / image_path
        patch = np.load(patch_path, allow_pickle=False)
        if patch.shape != PATCH_SHAPE_HWC:
            raise ValueError(
                f"Expected a 32x32x8 patch in {patch_path}, got {patch.shape}"
            )
        if not np.isfinite(patch).all():
            raise ValueError(f"Patch contains non-finite values: {patch_path}")

        features.append(patch[:, :, RGB_CHANNELS_2023].mean(axis=(0, 1)))
        labels.append(LABEL_MAP[class_name])

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = LogisticRegression(max_iter=1000)
    fold_accuracies = cross_val_score(
        model,
        x,
        y,
        cv=cross_validator,
        scoring="accuracy",
    )
    dummy_accuracies = cross_val_score(
        DummyClassifier(strategy="most_frequent"),
        x,
        y,
        cv=cross_validator,
        scoring="accuracy",
    )
    cross_validation_predictions = cross_val_predict(
        model,
        x,
        y,
        cv=cross_validator,
    )

    class_labels = sorted(LABEL_MAP.values())
    class_names = [
        class_name
        for class_name, _ in sorted(LABEL_MAP.items(), key=lambda item: item[1])
    ]
    print(
        "Mean 5-fold cross-validation accuracy using 2023 RGB mean features: "
        f"{np.mean(fold_accuracies):.4f} +/- {np.std(fold_accuracies):.4f}"
    )
    print(
        "Dummy most-frequent-class 5-fold accuracy: "
        f"{np.mean(dummy_accuracies):.4f} +/- {np.std(dummy_accuracies):.4f}"
    )
    print(
        "Confusion matrix for 5-fold CV predictions "
        f"(labels: {', '.join(class_names)}):"
    )
    print(
        confusion_matrix(
            y,
            cross_validation_predictions,
            labels=class_labels,
        )
    )


if __name__ == "__main__":
    main()
