import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from glof_dataset import GlofDataset


DATA_DIR = Path(__file__).resolve().parent / "patches32_glof"
LABEL_MAP_PATH = DATA_DIR / "label_map.json"


def dataset_to_arrays(dataset: GlofDataset) -> tuple[np.ndarray, np.ndarray]:
    samples = [dataset[index] for index in range(len(dataset))]
    images, labels = zip(*samples)
    features = torch.stack(images).numpy().reshape(len(images), -1)
    return features, np.asarray(labels)


def main() -> None:
    with LABEL_MAP_PATH.open(encoding="utf-8") as file:
        label_map: dict[str, int] = json.load(file)

    train_dataset = GlofDataset(DATA_DIR / "train.csv", root_dir=DATA_DIR)
    test_dataset = GlofDataset(DATA_DIR / "test.csv", root_dir=DATA_DIR)
    if train_dataset.class_to_label != label_map or test_dataset.class_to_label != label_map:
        raise ValueError(f"Dataset label map does not match {LABEL_MAP_PATH}")

    train_features, train_labels = dataset_to_arrays(train_dataset)
    test_features, test_labels = dataset_to_arrays(test_dataset)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    print(f"Test accuracy: {accuracy_score(test_labels, predictions):.4f}")


if __name__ == "__main__":
    main()
