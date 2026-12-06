from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader

from crop_cnn import CropCNN
from crop_dataset import CropDataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_crop"
CHECKPOINT_PATH = PROJECT_DIR / "best_crop_model.pth"
BATCH_SIZE = 32


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    test_dataset = CropDataset(DATA_DIR / "test.csv", root_dir=DATA_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = get_device()
    model = CropCNN().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            true_labels.extend(labels.tolist())

    class_names_by_label = {
        label: class_name
        for class_name, label in test_dataset.class_to_label.items()
    }
    labels = sorted(class_names_by_label)
    target_names = [class_names_by_label[label] for label in labels]

    print(f"Test accuracy: {accuracy_score(true_labels, predictions):.4f}")
    print(
        classification_report(
            true_labels,
            predictions,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
