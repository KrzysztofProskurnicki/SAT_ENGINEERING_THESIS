import json
import os
import sys

import torch
from torchvision import transforms
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import model_builder
from inference_dataset import InferenceDataset


def predict_patches(
    patches_dir: str, model_path: str, label_map_path: str
) -> list[dict]:
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    idx_to_class = {v: k for k, v in label_map.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")

    num_classes = len(idx_to_class)
    model = model_builder.SatelliteCNN(num_classes=num_classes)

    if not os.path.exists(model_path):
        print(f"BŁĄD: Nie znaleziono modelu w ścieżce {model_path}.")
        return []

    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    transformations = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.3444, 0.3803, 0.4078],
                std=[0.203, 0.137, 0.116],
            ),
        ]
    )
    dataset = InferenceDataset(patches_dir, transform=transformations)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    results = []

    with torch.inference_mode():
        for images, filenames in loader:
            images = images.to(device)
            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted_indices = torch.max(probabilities, dim=1)

            for i in range(len(filenames)):
                results.append(
                    {
                        "filename": filenames[i],
                        "predicted_class": idx_to_class[predicted_indices[i].item()],
                        "confidence": confidences[i].item(),
                    }
                )

    return results
