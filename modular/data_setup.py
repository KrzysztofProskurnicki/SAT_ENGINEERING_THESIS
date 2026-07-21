import os
import csv
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class SatelliteDataSet(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.filepaths = []
        self.labels = []

        with open(csv_file, mode = 'r', encoding = 'utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.filepaths.append(os.path.join(img_dir, row['Filename']))
                self.labels.append(int(row['Label']))

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        label = self.labels[idx]
        img = Image.open(filepath)

        if self.transform:
            img = self.transform(img)
        return img, label

def create_dataloaders(train_csv, test_csv, validation_csv, img_dir, batch_size):
    transformations = transforms.Compose([ transforms.ToTensor(), transforms.Normalize(mean=[0.3444, 0.3803, 0.4078], std=[0.091, 0.065, 0.055])])


    train_dataset = SatelliteDataSet(csv_file = train_csv, img_dir = img_dir, transform = transformations)
    test_dataset = SatelliteDataSet(csv_file = test_csv, img_dir = img_dir, transform = transformations)
    validation_dataset = SatelliteDataSet(csv_file = validation_csv, img_dir = img_dir, transform = transformations)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, validation_loader