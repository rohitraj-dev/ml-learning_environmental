import torch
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
    class_names = {
        label: class_name for class_name, label in test_ds.class_to_label.items()
    }

    device = get_device()
    model = get_resnet_transfer_model().to(device)
    model.load_state_dict(
        torch.load("best_resnet_finetuned.pth", map_location=device)
    )
    model.eval()

    correct_by_class = [0] * len(class_names)
    total_by_class = [0] * len(class_names)
    correct = 0
    sample_count = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            predictions = model(images).argmax(dim=1).cpu()

            correct += (predictions == labels).sum().item()
            sample_count += labels.size(0)
            for label, prediction in zip(labels.tolist(), predictions.tolist()):
                total_by_class[label] += 1
                if prediction == label:
                    correct_by_class[label] += 1

    print(f"Test accuracy: {correct / sample_count:.4f}")
    print("Per-class accuracy:")
    for label, class_name in sorted(class_names.items()):
        class_total = total_by_class[label]
        if class_total:
            accuracy = correct_by_class[label] / class_total
            print(
                f"{class_name}: {accuracy:.4f} "
                f"({correct_by_class[label]}/{class_total})"
            )
        else:
            print(f"{class_name}: N/A (0 samples)")


if __name__ == "__main__":
    main()
