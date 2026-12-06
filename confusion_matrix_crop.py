import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from crop_cnn import CropCNN
from crop_dataset import CropDataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_crop"
CHECKPOINT_PATH = PROJECT_DIR / "best_crop_model.pth"
CONFUSION_MATRIX_PATH = PROJECT_DIR / "crop_confusion_matrix.png"
BATCH_SIZE = 32


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    with (DATA_DIR / "label_map.json").open(encoding="utf-8") as file:
        class_to_label: dict[str, int] = json.load(file)
    class_names_by_label = {
        label: class_name for class_name, label in class_to_label.items()
    }
    labels = sorted(class_names_by_label)
    class_names = [class_names_by_label[label] for label in labels]

    test_dataset = CropDataset(DATA_DIR / "test.csv", root_dir=DATA_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = get_device()
    model = CropCNN().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            true_labels.extend(batch_labels.tolist())

    matrix = confusion_matrix(true_labels, predictions, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Crop Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()
    print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
