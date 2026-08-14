import torch.nn as nn
from torchvision import models


class PMPredictor(nn.Module):

    def __init__(self):

        super().__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Freeze the pretrained layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Fine-tune the final ResNet block
        for param in self.model.layer4.parameters():
            param.requires_grad = True

        # Replace the original classification layer
        self.model.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):

        return self.model(x)