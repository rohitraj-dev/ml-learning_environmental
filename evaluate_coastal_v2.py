import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from coastal_cnn_v2 import CoastalCNNv2
from coastal_dataset_v2 import CoastalDatasetV2


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_coastal_v2"
CHECKPOINT_PATH = PROJECT_DIR / "best_coastal_model_v2.pth"
CONFUSION_MATRIX_PATH = PROJECT_DIR / "coastal_confusion_matrix_v2.png"
BATCH_SIZE = 32


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    test_dataset = CoastalDatasetV2(
        DATA_DIR / "test.csv",
        root_dir=DATA_DIR,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    with (DATA_DIR / "label_map.json").open(encoding="utf-8") as file:
        class_to_label: dict[str, int] = json.load(file)
    class_names = [
        class_name
        for class_name, _ in sorted(class_to_label.items(), key=lambda item: item[1])
    ]
    labels = [class_to_label[class_name] for class_name in class_names]

    device = get_device()
    model = CoastalCNNv2().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            true_labels.extend(batch_labels.tolist())

    print(f"Test accuracy: {accuracy_score(true_labels, predictions):.4f}")
    print(
        classification_report(
            true_labels,
            predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(true_labels, predictions, labels=labels)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Coastal Test Set Confusion Matrix (v2)",
    )
    threshold = matrix.max() / 2
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row_index, column_index] > threshold
                    else "black"
                ),
            )
    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH)
    plt.close(figure)
    print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
