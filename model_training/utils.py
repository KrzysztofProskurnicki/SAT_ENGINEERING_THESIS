import json

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

patience = 12


def save_history(history, file_name="historia_treningu.json"):
    with open(file_name, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)
    print(f"[OK] Historia treningu zostala pomyslnie zapisana w pliku: {file_name}")


def load_history(file_name="historia_treningu.json"):
    with open(file_name, "r", encoding="utf-8") as file:
        history = json.load(file)
    return history


def draw_chart_from_file(
    file_name="historia_treningu.json",
    chart_name="wykres_uczenia.png",
):
    history = load_history(file_name)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_acc"], label="Training", marker="o")
    plt.plot(history["val_acc"], label="Validation", marker="o")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history["train_loss"], label="Training", marker="o")
    plt.plot(history["val_loss"], label="Validation", marker="o")
    plt.title("Model Error")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(chart_name)
    plt.close()
    print(f"[OK] Wykres zostal wygenerowany i zapisany jako: {chart_name}")


def draw_confusion_matrix(
    model,
    dataloader,
    class_names,
    device,
    save_path="confusion_matrix.png",
):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predictions = torch.max(outputs, 1)
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_percent = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    plt.figure(figsize=(10, 8))
    plt.imshow(cm_percent, cmap="Blues")
    plt.colorbar(label="%")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(
                j,
                i,
                f"{cm_percent[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (%)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[OK] Macierz pomyłek zapisana jako: {save_path}")


def draw_sample_predictions(
    model,
    dataloader,
    class_names,
    device,
    save_path="sample_predictions.png",
    num_samples=8,
):
    model.eval()
    dataset = dataloader.dataset
    indices = np.random.choice(
        len(dataset), size=min(num_samples, len(dataset)), replace=False
    )

    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
    axes = axes.flatten()

    with torch.inference_mode():
        for i, idx in enumerate(indices):
            image, label = dataset[idx]
            output = model(image.unsqueeze(0).to(device))
            pred_class = output.argmax(dim=1).item()

            img_np = np.clip(image.permute(1, 2, 0).numpy(), 0, 1)
            color = "green" if label == pred_class else "red"

            axes[i].imshow(img_np)
            axes[i].set_title(
                f"True: {class_names[label]}\nPred: {class_names[pred_class]}",
                fontsize=8,
                color=color,
            )
            axes[i].axis("off")

    for i in range(num_samples, len(axes)):
        axes[i].axis("off")

    fig.suptitle("Sample Predictions")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[OK] Siatka predykcji zapisana jako: {save_path}")


class EarlyStopping:
    def __init__(self, patience, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(
                f"[EarlyStopping] Brak poprawy od {self.counter}/{self.patience} epok."
            )
            if self.counter >= self.patience:
                self.early_stop = True
                print(
                    "[EarlyStopping] Trening zatrzymany - "
                    "walidacja przestala sie poprawiac."
                )
