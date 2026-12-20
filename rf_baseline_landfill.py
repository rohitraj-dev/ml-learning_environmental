import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


DATA_DIR = Path(__file__).resolve().parent / "patches32_landfill"
MODEL_PATH = Path(__file__).resolve().parent / "rf_landfill.joblib"
BAND_NAMES = ("B4", "B3", "B2", "NDVI", "BSI", "B11")
STAT_NAMES = ("mean", "std", "min", "max")
CLASS_NAMES = ("non-landfill", "landfill")


def read_labels():
    labels = {}
    with (DATA_DIR / "labels.csv").open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not {"filename", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError("labels.csv must contain filename and label columns.")
        for row in reader:
            filename = row["filename"]
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected label {label} for {filename}.")
            if filename in labels:
                raise ValueError(f"Duplicate filename in labels.csv: {filename}")
            labels[filename] = label
    return labels


def load_split(split_name, labels, expected_channels=None):
    features = []
    split_labels = []
    seen_filenames = set()
    with (DATA_DIR / f"{split_name}.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        if not {"filename", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{split_name}.csv must contain filename and label columns."
            )
        for row in reader:
            filename = row["filename"]
            if filename in seen_filenames:
                raise ValueError(f"Duplicate filename in {split_name}.csv: {filename}")
            seen_filenames.add(filename)
            if filename not in labels:
                raise ValueError(
                    f"{filename} from {split_name}.csv is missing from labels.csv."
                )

            label = int(row["label"])
            if label != labels[filename]:
                raise ValueError(
                    f"Label mismatch for {filename}: {split_name}.csv has "
                    f"{label}, labels.csv has {labels[filename]}."
                )

            patch_path = DATA_DIR / filename
            if patch_path.name != filename or patch_path.suffix != ".npy":
                raise ValueError(f"Invalid patch filename: {filename}")
            patch = np.load(patch_path, allow_pickle=False)
            if patch.ndim != 3 or patch.shape[:2] != (32, 32):
                raise ValueError(
                    f"Expected a (32, 32, C) patch in {patch_path}, got {patch.shape}."
                )
            channels = patch.shape[2]
            if channels <= 3:
                raise ValueError(
                    f"Expected multi-band patches, but {patch_path} has "
                    f"{channels} channels. Regenerate patches with all bands."
                )
            if expected_channels is not None and channels != expected_channels:
                raise ValueError(
                    f"Inconsistent channel count in {patch_path}: expected "
                    f"{expected_channels}, got {channels}."
                )
            if not np.isfinite(patch).all():
                raise ValueError(f"Patch contains non-finite values: {patch_path}")

            band_stats = np.column_stack(
                (
                    patch.mean(axis=(0, 1)),
                    patch.std(axis=(0, 1)),
                    patch.min(axis=(0, 1)),
                    patch.max(axis=(0, 1)),
                )
            )
            features.append(band_stats.ravel())
            split_labels.append(label)

    if not features:
        raise ValueError(f"No patches found in {split_name}.csv.")
    return (
        np.stack(features),
        np.asarray(split_labels),
        features[0].size // len(STAT_NAMES),
    )


def feature_names(channel_count):
    bands = [
        BAND_NAMES[index] if index < len(BAND_NAMES) else f"band_{index + 1}"
        for index in range(channel_count)
    ]
    return [f"{band}_{stat}" for band in bands for stat in STAT_NAMES]


def evaluate(model, split_name, features, labels):
    predictions = model.predict(features)
    print(f"\n{split_name} metrics")
    print(f"Accuracy: {accuracy_score(labels, predictions):.4f}")
    print(f"Macro-F1: {f1_score(labels, predictions, average='macro'):.4f}")
    print("Confusion matrix (rows=true, columns=predicted; labels=[0, 1]):")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))
    print("Classification report:")
    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )


def main():
    labels = read_labels()
    train_features, train_labels, channel_count = load_split("train", labels)
    val_features, val_labels, _ = load_split("val", labels, channel_count)
    test_features, test_labels, _ = load_split("test", labels, channel_count)

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(train_features, train_labels)

    evaluate(model, "Validation", val_features, val_labels)
    evaluate(model, "Test", test_features, test_labels)

    names = feature_names(channel_count)
    top_indices = np.argsort(model.feature_importances_)[::-1][:10]
    print("\nTop 10 feature importances:")
    for index in top_indices:
        print(f"{names[index]}: {model.feature_importances_[index]:.6f}")

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
