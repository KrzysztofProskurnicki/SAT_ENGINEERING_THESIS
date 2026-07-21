import os
import torch
import torch.nn as nn
import torch.optim as optim

import data_setup
import model_builder
import engine
from utils import (
    save_history, draw_chart_from_file, EarlyStopping,
    draw_confusion_matrix, draw_sample_predictions
)

# ==========================================
# 1. USTAWIENIA I URZĄDZENIE
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Używane urządzenie do treningu: {device}")

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

base_image_dir = os.path.join(base_dir, "data")
batch_size = 32
class_number = 10
epochs = 100
patience = 12

class_names = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
]

# ==========================================
# 2. PRZYGOTOWANIE DANYCH
# ==========================================
print("\nŁadowanie danych...")
train_loader, test_loader, validation_loader = data_setup.create_dataloaders(
    train_csv=os.path.join(base_dir, "train.csv"),
    test_csv=os.path.join(base_dir, "test.csv"),
    validation_csv=os.path.join(base_dir, "validation.csv"),
    img_dir=base_image_dir,
    batch_size=batch_size
)

# ==========================================
# 3. BUDOWA MODELU
# ==========================================
print("\nBudowanie modelu...")
model = model_builder.SatelliteCNN(num_classes=class_number).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# ==========================================
# 4. TRENING I EWALUACJA
# ==========================================
early_stopping = EarlyStopping(patience, min_delta=0.001)
model_save_path = os.path.join(base_dir, "results", "model_satelite.pth")

learning_history = engine.train(
    model=model,
    train_loader=train_loader,
    val_loader=validation_loader,
    loss_fn=criterion,
    optimizer=optimizer,
    epochs = epochs,
    device=device,
    early_stopping=early_stopping,
    scheduler=scheduler,
    save_path=model_save_path
)

# ==========================================
# 5. OSTATECZNY TEST
# ==========================================
print("\nŁadowanie najlepszego modelu do testów...")
model.load_state_dict(torch.load(model_save_path, weights_only=True))

print("\n--- TESTOWANIE MODELU NA ZBIORZE TESTOWYM ---")
test_loss, test_acc = engine.test_step(model, test_loader, criterion, device)
print(f"Ostateczny wynik modelu: Strata: {test_loss:.4f} | Dokładność: {test_acc:.2f}%")

print("\nZapisywanie historii do pliku...")
save_history(learning_history, os.path.join(base_dir, "results", "wyniki_mojego_modelu.json"))
draw_chart_from_file(os.path.join(base_dir, "results", "wyniki_mojego_modelu.json"), os.path.join(base_dir, "results", "wykres_finalny.png"))

results_dir = os.path.join(base_dir, "results")

print("\nGenerowanie macierzy pomyłek...")
draw_confusion_matrix(model, test_loader, class_names, device, save_path=os.path.join(results_dir, "confusion_matrix.png"))
print("\nGenerowanie siatki przykładowych predykcji...")
draw_sample_predictions(model, test_loader, class_names, device, save_path=os.path.join(results_dir, "sample_predictions.png"))