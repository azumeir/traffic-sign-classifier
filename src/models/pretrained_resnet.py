# Pretrained ResNet18 model for traffic sign classification (transfer learning)

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class PretrainedResNet(nn.Module):
    # ResNet18 with frozen feature extractor + custom classification head

    def __init__(self, num_classes=43, lr=0.00005, freeze_features=True):
        super().__init__()
        self.lr = lr
        self.criterion = nn.CrossEntropyLoss()

        # Load pretrained ResNet18
        self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        # Freeze feature extraction layers
        if freeze_features:
            for param in self.model.parameters():
                param.requires_grad = False

        # Replace classifier head
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.model(x)

    def loss(self, y_hat, y):
        return self.criterion(y_hat, y)

    def configure_optimizers(self):
        trainable = filter(lambda p: p.requires_grad, self.parameters())
        return torch.optim.Adam(trainable, self.lr)
