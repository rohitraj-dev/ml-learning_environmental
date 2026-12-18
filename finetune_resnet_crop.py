from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from crop_dataset import CropDataset
from resnet_transfer_crop import get_model


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "patches32_crop"
CHECKPOINT_PATH = PROJECT_DIR / "best_resnet_crop_model.pth"
FINETUNED_MODEL_PATH = PROJECT_DIR / "best_resnet_crop_finetuned.pth"
BATCH_SIZE = 32
LEARNING_RATE = 1e-5
EPOCHS = 15


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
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
    image_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    train_dataset = CropDataset(
        DATA_DIR / "train.csv",
        root_dir=DATA_DIR,
        transform=image_transform,
    )
    validation_dataset = CropDataset(
        DATA_DIR / "validation.csv",
        root_dir=DATA_DIR,
        transform=image_transform,
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    device = get_device()
    model = get_model().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    for parameter in model.parameters():
        parameter.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_validation_macro_f1 = -1.0

    print(f"Fine-tuning on {device}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )
        validation_loss, validation_accuracy, val_labels, val_predictions = run_epoch(
            model,
            validation_loader,
            criterion,
            device,
        )
        validation_macro_f1 = f1_score(
            val_labels, val_predictions, average="macro"
        )

        if validation_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = validation_macro_f1
            torch.save(model.state_dict(), FINETUNED_MODEL_PATH)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss: {train_loss:.4f}, accuracy: {train_accuracy:.4f} | "
            f"val loss: {validation_loss:.4f}, accuracy: {validation_accuracy:.4f}, "
            f"macro-F1: {validation_macro_f1:.4f}"
        )

    print(f"Best model saved to {FINETUNED_MODEL_PATH}")


if __name__ == "__main__":
    main()
