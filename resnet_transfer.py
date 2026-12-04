from torch import nn
from torchvision import models, transforms

from eurosat_dataset import EuroSATDataset


def get_resnet_transfer_model(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    for parameter in model.parameters():
        parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_resnet_transforms(augment: bool = False) -> transforms.Compose:
    image_transforms = [transforms.Resize((224, 224))]
    if augment:
        image_transforms.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.05,
                ),
            ]
        )
    image_transforms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return transforms.Compose(image_transforms)
