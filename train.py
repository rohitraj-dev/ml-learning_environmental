import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms

from eurosat_dataset import EuroSATDataset
from simple_cnn import SimpleCNN


ROOT_DIR = (
    "/Users/rohitraj/.cache/kagglehub/datasets/apollo2506/"
    "eurosat-dataset/versions/6/EuroSAT"
)


def main() -> None:
    transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    train_ds = EuroSATDataset(f"{ROOT_DIR}/train.csv", ROOT_DIR, transform)
    val_ds = EuroSATDataset(f"{ROOT_DIR}/validation.csv", ROOT_DIR, transform)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)

    best_val_macro_f1 = -1.0
    for epoch in range(5):
        model.train()
        total_loss = 0.0
        sample_count = 0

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

        train_loss = total_loss / sample_count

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
            f"Epoch {epoch + 1}/5 - "
            f"Train loss: {train_loss:.4f} - "
            f"Val accuracy: {val_accuracy:.4f} - "
            f"Val macro-F1: {val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), "best_model.pth")


if __name__ == "__main__":
    main()
