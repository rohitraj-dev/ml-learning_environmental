from torchvision import transforms
from eurosat_dataset import EuroSATDataset

ROOT = "/Users/rohitraj/.cache/kagglehub/datasets/apollo2506/eurosat-dataset/versions/6/EuroSAT"

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

train_ds = EuroSATDataset(f"{ROOT}/train.csv", ROOT, transform=transform)
print("Dataset size:", len(train_ds))

img, label = train_ds[0]
print("Image shape:", img.shape)
print("Label:", label)