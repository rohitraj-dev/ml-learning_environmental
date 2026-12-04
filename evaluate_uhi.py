import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from resnet_transfer import get_resnet_transfer_model, get_resnet_transforms
from uhi_dataset import UHIDataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32"
NUM_CLASSES = 3
CHECKPOINT_PATH = PROJECT_DIR / "best_uhi_finetuned.pth"
CONFUSION_MATRIX_PATH = PROJECT_DIR / "uhi_confusion_matrix.png"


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

    test_dataset = UHIDataset(
        DATA_DIR / "test.csv",
        root_dir=DATA_DIR,
        transform=get_resnet_transforms(),
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    device = get_device()
    model = get_resnet_transfer_model(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            outputs = model(images.to(device))
            batch_predictions = outputs.argmax(dim=1).cpu()
            true_labels.extend(batch_labels.tolist())
            predictions.extend(batch_predictions.tolist())

    correct_by_class = [0] * NUM_CLASSES
    total_by_class = [0] * NUM_CLASSES
    for true_label, prediction in zip(true_labels, predictions):
        total_by_class[true_label] += 1
        if prediction == true_label:
            correct_by_class[true_label] += 1

    correct = sum(correct_by_class)
    print(f"Test accuracy: {correct / len(true_labels):.4f}")
    print("Per-class accuracy:")
    for label in labels:
        class_name = class_names_by_label[label]
        class_total = total_by_class[label]
        if class_total:
            accuracy = correct_by_class[label] / class_total
            print(
                f"{class_name}: {accuracy:.4f} "
                f"({correct_by_class[label]}/{class_total})"
            )
        else:
            print(f"{class_name}: N/A (0 samples)")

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
    plt.title("UHI Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()


if __name__ == "__main__":
    main()
