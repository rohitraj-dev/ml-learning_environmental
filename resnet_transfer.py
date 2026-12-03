from torch import nn
from torchvision import models, transforms

from eurosat_dataset import EuroSATDataset


def get_resnet_transfer_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    for parameter in model.parameters():
        parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 10)
    return model


def get_resnet_transforms() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
