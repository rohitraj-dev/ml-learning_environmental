import random

import matplotlib.pyplot as plt
import torch

from eurosat_dataset import EuroSATDataset
from resnet_transfer import get_resnet_transfer_model, get_resnet_transforms


ROOT_DIR = (
    "/Users/rohitraj/.cache/kagglehub/datasets/apollo2506/"
    "eurosat-dataset/versions/6/EuroSAT"
)
SAMPLE_COUNT = 12
NORMALIZE_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3)
NORMALIZE_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3)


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
    if len(test_ds) < SAMPLE_COUNT:
        raise ValueError(
            f"Need at least {SAMPLE_COUNT} test images, found {len(test_ds)}"
        )

    class_names = {
        label: class_name for class_name, label in test_ds.class_to_label.items()
    }
    selected_indices = random.sample(range(len(test_ds)), SAMPLE_COUNT)
    samples = [test_ds[index] for index in selected_indices]
    images = torch.stack([image for image, _ in samples])
    true_labels = [label for _, label in samples]

    device = get_device()
    model = get_resnet_transfer_model().to(device)
    model.load_state_dict(
        torch.load("best_resnet_finetuned.pth", map_location=device)
    )
    model.eval()
    with torch.no_grad():
        predictions = model(images.to(device)).argmax(dim=1).cpu().tolist()

    figure, axes = plt.subplots(3, 4, figsize=(16, 12))
    for axis, image, true_label, prediction in zip(
        axes.flat, images, true_labels, predictions
    ):
        display_image = image.permute(1, 2, 0) * NORMALIZE_STD + NORMALIZE_MEAN
        axis.imshow(display_image.clamp(0, 1).numpy())
        axis.set_title(
            f"True: {class_names[true_label]} / "
            f"Pred: {class_names[prediction]}",
            color="green" if true_label == prediction else "red",
        )
        axis.axis("off")

    figure.tight_layout()
    figure.savefig("sample_predictions.png")
    plt.close(figure)


if __name__ == "__main__":
    main()
