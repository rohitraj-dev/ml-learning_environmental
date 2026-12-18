from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from resnet_transfer import get_resnet_transfer_model, get_resnet_transforms
from uhi_dataset import UHIDataset


DATA_DIR = Path(__file__).resolve().parent / "patches32"
NUM_CLASSES = 3
EPOCHS = 15
CHECKPOINT_PATH = Path(__file__).resolve().parent / "best_uhi_model.pth"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    train_dataset = UHIDataset(
        DATA_DIR / "train.csv",
        root_dir=DATA_DIR,
        transform=get_resnet_transforms(),
    )
    val_dataset = UHIDataset(
        DATA_DIR / "validation.csv",
        root_dir=DATA_DIR,
        transform=get_resnet_transforms(),
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    for split_name, dataset in (
        ("Train", train_dataset),
        ("Validation", val_dataset),
    ):
        label_counts = Counter(label for _, label in dataset.samples)
        distribution = {
            class_name: label_counts[label]
            for class_name, label in dataset.class_to_label.items()
        }
        print(f"{split_name} label distribution: {distribution}")

    sample_images, sample_labels = next(iter(train_loader))
    print(
        "Train batch tensor statistics - "
        f"min: {sample_images.min().item():.4f}, "
        f"max: {sample_images.max().item():.4f}, "
        f"mean: {sample_images.mean().item():.4f}"
    )
    print(f"Train batch labels: {sample_labels}")

    device = get_device()
    model = get_resnet_transfer_model(num_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.fc.parameters(), lr=1e-3)

    best_val_macro_f1 = -1.0
    for epoch in range(EPOCHS):
        model.eval()
        model.fc.train()
        total_loss = 0.0
        sample_count = 0
        train_correct = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            sample_count += batch_size
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()

        train_loss = total_loss / sample_count
        train_accuracy = train_correct / sample_count

        model.eval()
        correct = 0
        val_sample_count = 0
        val_labels = []
        val_predictions = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                predictions = model(images).argmax(dim=1)
                correct += (predictions == labels).sum().item()
                val_sample_count += labels.size(0)
                val_labels.extend(labels.cpu().tolist())
                val_predictions.extend(predictions.cpu().tolist())

        val_accuracy = correct / val_sample_count
        val_macro_f1 = f1_score(val_labels, val_predictions, average="macro")
        print(
            f"Epoch {epoch + 1}/{EPOCHS} - "
            f"Train loss: {train_loss:.4f} - "
            f"Train accuracy: {train_accuracy:.4f} - "
            f"Val accuracy: {val_accuracy:.4f} - "
            f"Val macro-F1: {val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
