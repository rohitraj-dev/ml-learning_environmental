import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


DATA_DIR = Path(__file__).resolve().parent / "patches32_landfill"
STATS_PATH = Path(__file__).resolve().parent / "norm_stats_landfill.json"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "cnn_landfill_best.pt"
BAND_NAMES = ("B4", "B3", "B2", "NDVI", "BSI", "B11")
CLASS_NAMES = ("non-landfill", "landfill")
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-3


def read_labels():
    labels = {}
    with (DATA_DIR / "labels.csv").open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not {"filename", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError("labels.csv must contain filename and label columns.")
        for row in reader:
            filename = row["filename"]
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected label {label} for {filename}.")
            if filename in labels:
                raise ValueError(f"Duplicate filename in labels.csv: {filename}")
            labels[filename] = label
    return labels


def load_split(split_name, labels):
    patches = []
    split_labels = []
    filenames = []
    seen_filenames = set()
    with (DATA_DIR / f"{split_name}.csv").open(
        newline="", encoding="utf-8"
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        if not {"filename", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{split_name}.csv must contain filename and label columns."
            )
        for row in reader:
            filename = row["filename"]
            if filename in seen_filenames:
                raise ValueError(f"Duplicate filename in {split_name}.csv: {filename}")
            seen_filenames.add(filename)
            if filename not in labels:
                raise ValueError(
                    f"{filename} from {split_name}.csv is missing from labels.csv."
                )

            label = int(row["label"])
            if label != labels[filename]:
                raise ValueError(
                    f"Label mismatch for {filename}: {split_name}.csv has "
                    f"{label}, labels.csv has {labels[filename]}."
                )

            patch_path = DATA_DIR / filename
            if patch_path.name != filename or patch_path.suffix != ".npy":
                raise ValueError(f"Invalid patch filename: {filename}")
            patch = np.load(patch_path, allow_pickle=False)
            if patch.shape != (32, 32, len(BAND_NAMES)):
                raise ValueError(
                    f"Expected a (32, 32, 6) patch in {patch_path}, "
                    f"got {patch.shape}."
                )
            patch = np.asarray(patch, dtype=np.float32)
            if not np.isfinite(patch).all():
                raise ValueError(f"Patch contains non-finite values: {patch_path}")

            patches.append(patch)
            split_labels.append(label)
            filenames.append(filename)

    if not patches:
        raise ValueError(f"No patches found in {split_name}.csv.")
    return (
        np.stack(patches),
        np.asarray(split_labels, dtype=np.int64),
        filenames,
    )


class PatchDataset(Dataset):
    def __init__(self, patches, labels, mean, std, augment=False):
        self.patches = patches
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32).view(-1, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        patch = torch.from_numpy(
            self.patches[index].transpose(2, 0, 1).copy()
        )
        if self.augment:
            if torch.rand(()) < 0.5:
                patch = torch.flip(patch, dims=(2,))
            if torch.rand(()) < 0.5:
                patch = torch.flip(patch, dims=(1,))
            patch = torch.rot90(patch, k=int(torch.randint(0, 4, ())), dims=(1, 2))
        return (patch - self.mean) / self.std, self.labels[index]


class LandfillCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, inputs):
        features = self.features(inputs)
        return self.classifier(features.flatten(start_dim=1))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy())

    average_loss = total_loss / len(loader.dataset)
    return average_loss, np.asarray(all_labels), np.asarray(all_predictions)


def main():
    labels_by_filename = read_labels()
    train_patches, train_labels, train_filenames = load_split(
        "train", labels_by_filename
    )
    val_patches, val_labels, val_filenames = load_split("val", labels_by_filename)
    test_patches, test_labels, test_filenames = load_split(
        "test", labels_by_filename
    )

    split_filenames = set(train_filenames)
    for split_name, filenames in (
        ("val", val_filenames),
        ("test", test_filenames),
    ):
        overlap = split_filenames.intersection(filenames)
        if overlap:
            raise ValueError(
                f"Patch filenames overlap with an earlier split in {split_name}: "
                f"{sorted(overlap)}"
            )
        split_filenames.update(filenames)

    train_channels_first = train_patches.transpose(0, 3, 1, 2)
    channel_mean = train_channels_first.mean(axis=(0, 2, 3))
    channel_std = train_channels_first.std(axis=(0, 2, 3))
    normalization_std = np.where(channel_std > 0, channel_std, 1.0)
    with STATS_PATH.open("w", encoding="utf-8") as json_file:
        json.dump(
            {
                "bands": list(BAND_NAMES),
                "mean": channel_mean.tolist(),
                "std": channel_std.tolist(),
                "normalization_std": normalization_std.tolist(),
            },
            json_file,
            indent=2,
        )
        json_file.write("\n")

    train_dataset = PatchDataset(
        train_patches, train_labels, channel_mean, normalization_std, augment=True
    )
    val_dataset = PatchDataset(val_patches, val_labels, channel_mean, normalization_std)
    test_dataset = PatchDataset(
        test_patches, test_labels, channel_mean, normalization_std
    )
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    class_counts = np.bincount(train_labels, minlength=2)
    if np.any(class_counts == 0):
        raise ValueError(
            f"Training data must contain both classes; counts are {class_counts}."
        )
    class_weights = len(train_labels) / (2.0 * class_counts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LandfillCNN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_macro_f1 = -1.0
    epochs_without_improvement = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_targets, val_predictions = run_epoch(
            model, val_loader, criterion, device
        )
        val_macro_f1 = f1_score(
            val_targets, val_predictions, labels=[0, 1], average="macro", zero_division=0
        )
        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_macroF1={val_macro_f1:.4f}"
        )
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 10:
                print("Early stopping: val_macroF1 did not improve for 10 epochs.")
                break

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    _, test_targets, test_predictions = run_epoch(
        model, test_loader, criterion, device
    )
    print("\nTest metrics")
    print(f"Accuracy: {accuracy_score(test_targets, test_predictions):.4f}")
    print(
        f"Macro-F1: "
        f"{f1_score(test_targets, test_predictions, labels=[0, 1], average='macro', zero_division=0):.4f}"
    )
    print("Confusion matrix (rows=true, columns=predicted; labels=[0, 1]):")
    print(confusion_matrix(test_targets, test_predictions, labels=[0, 1]))
    print("Classification report:")
    print(
        classification_report(
            test_targets,
            test_predictions,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
