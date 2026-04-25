import torch
import torch.nn as nn

class SatelliteCNN(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.25):
        super(SatelliteCNN, self).__init__()

        #Filtry konwolucyjne
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)

        # Zmniejszanie obrazu (Pooling)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Regularyzacja Dropout
        self.dropout_conv = nn.Dropout2d(p=dropout_rate)        # po warstwach konwolucyjnych
        self.dropout_fc = nn.Dropout(p=dropout_rate * 2)        # przed warstwą wyjściową (0.5)

        # Warstwy decyzyjne
        # Po 3 operacjach pooling na obrazie 64x64, jego rozmiar spada do 8x8.
        self.fc1 = nn.Linear(64 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.dropout_conv(self.pool(self.relu(self.conv1(x))))
        x = self.dropout_conv(self.pool(self.relu(self.conv2(x))))
        x = self.dropout_conv(self.pool(self.relu(self.conv3(x))))

        x = torch.flatten(x, 1)

        x = self.dropout_fc(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x