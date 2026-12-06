from torch import nn
from torchvision import models


def get_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.fc = nn.Linear(512, 3)
    return model
