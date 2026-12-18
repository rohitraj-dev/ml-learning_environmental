import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from coastal_cnn_v2 import CoastalCNNv2
from coastal_dataset_v2 import CoastalDatasetV2


DATA_DIR = Path(__file__).resolve().parent / "patches32_coastal_v2"
HISTORY_PATH = Path(__file__).resolve().parent / "coastal_training_history_v2.json"
MODEL_PATH = Path(__file__).resolve().parent / "best_coastal_model_v2.pth"
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5


def run_epoch(
    model: CoastalCNNv2,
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
    train_dataset = CoastalDatasetV2(DATA_DIR / "train.csv", root_dir=DATA_DIR)
    validation_dataset = CoastalDatasetV2(
        DATA_DIR / "validation.csv",
        root_dir=DATA_DIR,
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CoastalCNNv2().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_validation_macro_f1 = -1.0
    epochs_without_improvement = 0
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }

    print(f"Training on {device}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        validation_loss, validation_accuracy, val_labels, val_predictions = run_epoch(
            model, validation_loader, criterion, device
        )
        validation_macro_f1 = f1_score(
            val_labels, val_predictions, average="macro"
        )

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        HISTORY_PATH.write_text(json.dumps(history, indent=2) + "\n")

        if validation_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = validation_macro_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss: {train_loss:.4f}, accuracy: {train_accuracy:.4f} | "
            f"val loss: {validation_loss:.4f}, accuracy: {validation_accuracy:.4f}, "
            f"macro-F1: {validation_macro_f1:.4f}"
        )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Validation macro-F1 did not improve for "
                f"{EARLY_STOPPING_PATIENCE} epochs; stopping early."
            )
            break

    print(f"Best model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
