from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from coastal_dataset import CoastalDataset


DATA_DIR = Path(__file__).resolve().parent / "patches32_coastal"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"


def main() -> None:
    dataset = CoastalDataset(TRAIN_CSV_PATH, root_dir=DATA_DIR)
    if not dataset:
        raise ValueError(f"No training samples found in {TRAIN_CSV_PATH}")

    features = []
    labels = []
    for index in range(len(dataset)):
        patch, label = dataset[index]
        features.append(patch.numpy().reshape(-1))
        labels.append(label)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []
    dummy_accuracies = []
    cross_validation_predictions = np.empty_like(y)

    for train_indices, test_indices in cross_validator.split(x, y):
        model = LogisticRegression(max_iter=1000)
        model.fit(x[train_indices], y[train_indices])
        predictions = model.predict(x[test_indices])
        fold_accuracies.append(accuracy_score(y[test_indices], predictions))
        cross_validation_predictions[test_indices] = predictions

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(x[train_indices], y[train_indices])
        dummy_predictions = dummy.predict(x[test_indices])
        dummy_accuracies.append(accuracy_score(y[test_indices], dummy_predictions))

    class_labels = sorted(dataset.class_to_label.values())
    class_names = [
        class_name
        for class_name, _ in sorted(
            dataset.class_to_label.items(),
            key=lambda item: item[1],
        )
    ]
    print(
        "Mean 5-fold cross-validation accuracy on training split: "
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
