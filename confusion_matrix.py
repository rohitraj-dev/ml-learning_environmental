import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from eurosat_dataset import EuroSATDataset
from resnet_transfer import get_resnet_transfer_model, get_resnet_transforms


ROOT_DIR = (
    "/Users/rohitraj/.cache/kagglehub/datasets/apollo2506/"
    "eurosat-dataset/versions/6/EuroSAT"
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    test_ds = EuroSATDataset(
        f"{ROOT_DIR}/test.csv", ROOT_DIR, get_resnet_transforms()
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    class_names_by_label = {
        label: class_name for class_name, label in test_ds.class_to_label.items()
    }
    labels = sorted(class_names_by_label)
    class_names = [class_names_by_label[label] for label in labels]

    device = get_device()
    model = get_resnet_transfer_model().to(device)
    model.load_state_dict(
        torch.load("best_resnet_finetuned.pth", map_location=device)
    )
    model.eval()

    true_labels = []
    predictions = []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            outputs = model(images.to(device))
            batch_predictions = outputs.argmax(dim=1).cpu()
            true_labels.extend(batch_labels.tolist())
            predictions.extend(batch_predictions.tolist())

    matrix = confusion_matrix(true_labels, predictions, labels=labels)
    plt.figure(figsize=(12, 10))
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
    plt.title("ResNet Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")


if __name__ == "__main__":
    main()
