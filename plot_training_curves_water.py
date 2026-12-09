import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
HISTORY_PATH = PROJECT_DIR / "water_training_history.json"
PLOT_PATH = PROJECT_DIR / "water_training_curves.png"
METRIC_NAMES = ("train_accuracy", "validation_accuracy")


def main() -> None:
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found at {HISTORY_PATH}; run train_water.py first."
        )

    history = json.loads(HISTORY_PATH.read_text())
    metrics = {name: history[name] for name in METRIC_NAMES}
    epoch_count = len(metrics["train_accuracy"])
    if epoch_count == 0 or any(len(values) != epoch_count for values in metrics.values()):
        raise ValueError("Training accuracy history must be non-empty and equally sized.")

    epochs = range(1, epoch_count + 1)
    figure, accuracy_axis = plt.subplots(figsize=(8, 5))

    accuracy_axis.plot(epochs, metrics["train_accuracy"], marker="o", label="Train")
    accuracy_axis.plot(
        epochs,
        metrics["validation_accuracy"],
        marker="o",
        label="Validation",
    )
    accuracy_axis.set_title("Accuracy")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy")
    accuracy_axis.legend()
    accuracy_axis.grid(True, alpha=0.3)

    figure.suptitle("Water Model Training Curves")
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.close(figure)
    print(f"Training curves saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
