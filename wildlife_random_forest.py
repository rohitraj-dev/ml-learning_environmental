from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from wildlife_dataset import WildlifeDataset


def load_features_and_labels(dataset: WildlifeDataset) -> tuple[np.ndarray, np.ndarray]:
    samples = [(image.numpy().reshape(-1), label) for image, label in dataset]
    if not samples:
        raise ValueError(f"Dataset is empty: {dataset.csv_path}")

    features, labels = zip(*samples)
    return np.stack(features), np.asarray(labels, dtype=np.int64)


def main() -> None:
    patches_dir = Path(__file__).resolve().parent / "patches32_wildlife"
    train_dataset = WildlifeDataset(patches_dir / "train.csv")
    test_dataset = WildlifeDataset(patches_dir / "test.csv")

    train_features, train_labels = load_features_and_labels(train_dataset)
    test_features, test_labels = load_features_and_labels(test_dataset)

    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )
    classifier.fit(train_features, train_labels)
    predictions = classifier.predict(test_features)

    print(f"Accuracy: {accuracy_score(test_labels, predictions):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(test_labels, predictions))
    print("Classification report:")
    print(classification_report(test_labels, predictions, zero_division=0))


if __name__ == "__main__":
    main()
