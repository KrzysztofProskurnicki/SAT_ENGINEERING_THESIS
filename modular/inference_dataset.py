from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image


class InferenceDataset(Dataset):
    def __init__(self, directory_path, transform=None):
        self.transform = transform
        self.filepaths = sorted(Path(directory_path).glob("*.jpg"))

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        filepath = self.filepaths[idx]
        img = Image.open(filepath).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, filepath.name