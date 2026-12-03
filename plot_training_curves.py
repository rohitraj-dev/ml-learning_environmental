import matplotlib.pyplot as plt


def main() -> None:
    epochs = [1, 2, 3, 4, 5]
    scratch_cnn_val_acc = [0.6776, 0.7635, 0.7844, 0.7546, 0.8224]
    frozen_resnet18_val_acc = [0.9057, 0.9161, 0.9248, 0.9265, 0.9207]
    finetuned_resnet18_val_acc = [0.9633, 0.9557, 0.9657, 0.9620, 0.9630]

    plt.figure(figsize=(9, 6))
    plt.plot(epochs, scratch_cnn_val_acc, marker="o", label="Scratch CNN")
    plt.plot(
        epochs,
        frozen_resnet18_val_acc,
        marker="o",
        label="Frozen ResNet18",
    )
    plt.plot(
        epochs,
        finetuned_resnet18_val_acc,
        marker="o",
        label="Fine-tuned ResNet18",
    )
    plt.xticks(epochs)
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("Validation Accuracy by Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_curves.png")


if __name__ == "__main__":
    main()
