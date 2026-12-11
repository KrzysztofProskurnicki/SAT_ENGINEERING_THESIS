import os
import csv

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class SatelliteDataSet(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.filepaths = []
        self.labels = []

        with open(csv_file, mode="r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.filepaths.append(os.path.join(img_dir, row["Filename"]))
                self.labels.append(int(row["Label"]))

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        img = Image.open(filepath)

        if self.transform:
            img = self.transform(img)

        return img, label


def random_rotate_90(image):
    turns = torch.randint(0, 4, (1,)).item()
    return torch.rot90(image, k=turns, dims=(-2, -1))


def create_dataloaders(train_csv, test_csv, validation_csv, img_dir, batch_size):
    normalize = transforms.Normalize(
        mean=[0.3444, 0.3803, 0.4078],
        std=[0.203, 0.137, 0.116],
    )

    train_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
            random_rotate_90,
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            normalize,
        ]
    )

    eval_transforms = transforms.Compose([transforms.ToTensor(), normalize])

    train_dataset = SatelliteDataSet(
        csv_file=train_csv,
        img_dir=img_dir,
        transform=train_transforms,
    )
    test_dataset = SatelliteDataSet(
        csv_file=test_csv,
        img_dir=img_dir,
        transform=eval_transforms,
    )
    validation_dataset = SatelliteDataSet(
        csv_file=validation_csv,
        img_dir=img_dir,
        transform=eval_transforms,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader, validation_loader
