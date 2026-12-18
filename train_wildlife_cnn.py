from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader

from wildlife_cnn import WildlifeCNN
from wildlife_dataset import WildlifeDataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_wildlife"
CHECKPOINT_PATH = PROJECT_DIR / "wildlife_cnn_best.pt"
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 30
CLASS_LABELS = [0, 1]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_metrics(
    model: WildlifeCNN,
    data_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            true_labels.extend(labels.tolist())

    if not true_labels:
        raise ValueError("Cannot evaluate an empty dataset")
    return (
        accuracy_score(true_labels, predictions),
        f1_score(true_labels, predictions, average="macro"),
    )


def main() -> None:
    train_dataset = WildlifeDataset(DATA_DIR / "train.csv", root_dir=DATA_DIR)
    val_dataset = WildlifeDataset(DATA_DIR / "val.csv", root_dir=DATA_DIR)
    test_dataset = WildlifeDataset(DATA_DIR / "test.csv", root_dir=DATA_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    train_labels = [label for _, label in train_dataset.samples]
    class_counts = torch.bincount(
        torch.tensor(train_labels, dtype=torch.long),
        minlength=len(CLASS_LABELS),
    )
    if len(train_labels) == 0 or class_counts.numel() != len(CLASS_LABELS):
        raise ValueError("Training data must contain samples from classes 0 and 1")
    if torch.any(class_counts == 0) or any(
        label not in CLASS_LABELS for label in train_labels
    ):
        raise ValueError("Training data must contain samples from classes 0 and 1")
    class_weights = len(train_labels) / (
        len(CLASS_LABELS) * class_counts.to(dtype=torch.float32)
    )
    print(f"Class weights for CrossEntropyLoss: {class_weights}")

    device = get_device()
    model = WildlifeCNN().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_macro_f1 = -1.0

    print(f"Training on {device}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Cannot train on an empty dataset")

        train_loss = total_loss / total_samples
        val_accuracy, val_macro_f1 = get_metrics(model, val_loader, device)
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss: {train_loss:.4f} | "
            f"val accuracy: {val_accuracy:.4f} | "
            f"val macro-F1: {val_macro_f1:.4f}"
        )

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    test_labels = []
    test_predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            test_predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            test_labels.extend(labels.tolist())

    if not test_labels:
        raise ValueError("Cannot evaluate an empty test dataset")

    print(f"Test accuracy: {accuracy_score(test_labels, test_predictions):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(test_labels, test_predictions, labels=CLASS_LABELS))
    print("Classification report:")
    print(
        classification_report(
            test_labels,
            test_predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
