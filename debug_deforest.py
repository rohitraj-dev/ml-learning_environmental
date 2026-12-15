from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deforest_cnn import DeforestCNN
from deforest_dataset import DeforestDatasetV2


DATA_DIR = Path(__file__).resolve().parent / "patches32_deforest"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
MODEL_PATH = Path(__file__).resolve().parent / "deforest_cnn_best.pt"
BATCH_SIZE = 16


def main() -> None:
    train_dataset = DeforestDatasetV2(TRAIN_CSV_PATH, root_dir=DATA_DIR)
    label_counts = Counter(label for _, label in train_dataset.samples)
    print("Train label distribution:")
    for class_name, label_index in sorted(
        train_dataset.class_to_label.items(),
        key=lambda item: item[1],
    ):
        print(f"  {class_name}: {label_counts.get(label_index, 0)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    inputs, _ = next(iter(train_loader))
    print(
        "Input tensor statistics: "
        f"min={inputs.min().item():.6f}, "
        f"max={inputs.max().item():.6f}, "
        f"mean={inputs.mean().item():.6f}, "
        f"std={inputs.std().item():.6f}"
    )
    print(f"Input tensor dtype: {inputs.dtype}")
    print(f"Input tensor NaN count: {torch.isnan(inputs).sum().item()}")
    print(f"Input tensor Inf count: {torch.isinf(inputs).sum().item()}")

    untrained_model = DeforestCNN()
    untrained_model.eval()
    with torch.inference_mode():
        untrained_logits = untrained_model(inputs)
    print("Untrained model raw output logits:")
    print(untrained_logits.tolist())

    trained_model = DeforestCNN()
    trained_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    trained_model.eval()
    with torch.inference_mode():
        trained_logits = trained_model(inputs)
    print("Trained model raw output logits:")
    print(trained_logits.tolist())


if __name__ == "__main__":
    main()
