import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from deforest_cnn import DeforestCNN
from deforest_dataset import DeforestDatasetV2


DATA_DIR = Path(__file__).resolve().parent / "patches32_deforest"
HISTORY_PATH = Path(__file__).resolve().parent / "deforest_training_history.json"
MODEL_PATH = Path(__file__).resolve().parent / "deforest_cnn_best.pt"
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 80
EARLY_STOPPING_PATIENCE = 15


def run_epoch(
    model: DeforestCNN,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    labels_all = []
    predictions_all = []

    with torch.set_grad_enabled(is_training):
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size
            if not is_training:
                labels_all.extend(labels.cpu().tolist())
                predictions_all.extend(outputs.argmax(dim=1).cpu().tolist())

    if total_samples == 0:
        raise ValueError("Cannot run an epoch with an empty dataset")

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        labels_all,
        predictions_all,
    )


def main() -> None:
    train_dataset = DeforestDatasetV2(DATA_DIR / "train.csv", root_dir=DATA_DIR)
    validation_dataset = DeforestDatasetV2(
        DATA_DIR / "validation.csv",
        root_dir=DATA_DIR,
    )
    test_dataset = DeforestDatasetV2(DATA_DIR / "test.csv", root_dir=DATA_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeforestCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_validation_macro_f1 = -1.0
    epochs_without_improvement = 0
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    print(f"Training on {device}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc, val_labels, val_predictions = run_epoch(
            model, validation_loader, criterion, device
        )
        val_macro_f1 = f1_score(val_labels, val_predictions, average="macro")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        HISTORY_PATH.write_text(json.dumps(history, indent=2) + "\n")

        if val_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = val_macro_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss: {train_loss:.4f}, accuracy: {train_acc:.4f} | "
            f"val loss: {val_loss:.4f}, accuracy: {val_acc:.4f}, "
            f"macro-F1: {val_macro_f1:.4f}"
        )
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    test_labels = []
    test_predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            test_labels.extend(labels.tolist())
            test_predictions.extend(outputs.argmax(dim=1).cpu().tolist())

    if not test_labels:
        raise ValueError("Cannot evaluate an empty test dataset")

    class_labels = sorted(test_dataset.class_to_label.values())
    class_names = [
        class_name
        for class_name, _ in sorted(
            test_dataset.class_to_label.items(),
            key=lambda item: item[1],
        )
    ]
    test_accuracy = accuracy_score(test_labels, test_predictions)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Confusion matrix (labels: {', '.join(class_names)}):")
    print(
        confusion_matrix(
            test_labels,
            test_predictions,
            labels=class_labels,
        )
    )


if __name__ == "__main__":
    main()
