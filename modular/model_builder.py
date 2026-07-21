import torch
import torch.nn as nn

class SatelliteCNN(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.25):
        super(SatelliteCNN, self).__init__()

        # Blok 1: 3 -> 64
        self.conv1 = nn.Conv2d(3,   64,  kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(64)

        # Blok 2: 64-> 128
        self.conv2 = nn.Conv2d(64,  128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)

        # Blok 3: 128-> 256
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(256)

        # Blok 4: 256 -> 256
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm2d(256)

        self.pool    = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu    = nn.LeakyReLU(negative_slope=0.01)
        self.dropout = nn.Dropout(p=dropout_rate)

        # Warstwy FC
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.relu(self.bn4(self.conv4(x)))

        x = nn.AdaptiveAvgPool2d(1)(x)
        x = torch.flatten(x, 1)

        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x