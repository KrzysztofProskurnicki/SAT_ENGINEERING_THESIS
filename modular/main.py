import os
import torch
import torch.nn as nn
import torch.optim as optim

import data_setup
import model_builder
import engine
from utils import zapisz_historie, narysuj_wykresy_z_pliku, EarlyStopping

# ==========================================
# 1. USTAWIENIA I URZĄDZENIE
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Używane urządzenie do treningu: {device}")

# Ścieżka bazowa projektu (folder SAT/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

base_image_dir = os.path.join(BASE_DIR, "data")
batch_size = 32
class_number = 10
epochs = 100

# ==========================================
# 2. PRZYGOTOWANIE DANYCH
# ==========================================
print("\nŁadowanie danych...")
train_loader, test_loader, validation_loader = data_setup.create_dataloaders(
    train_csv=os.path.join(BASE_DIR, "train_medium.csv"),
    test_csv=os.path.join(BASE_DIR, "test_medium.csv"),
    validation_csv=os.path.join(BASE_DIR, "validation_medium.csv"),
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
early_stopping = EarlyStopping(patience=8, min_delta=0.001)
model_save_path = os.path.join(BASE_DIR, "results", "model_satelite.pth")

historia_nauki = engine.train(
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
zapisz_historie(historia_nauki, os.path.join(BASE_DIR, "results", "wyniki_mojego_modelu.json"))
narysuj_wykresy_z_pliku(os.path.join(BASE_DIR, "results", "wyniki_mojego_modelu.json"), os.path.join(BASE_DIR, "results", "wykres_finalny.png"))