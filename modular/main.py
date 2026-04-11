import torch
import torch.nn as nn
import torch.optim as optim

import data_setup
import model_builder


# ==========================================
# 1. USTAWIENIA I URZĄDZENIE
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Używane urządzenie do treningu: {device}")

base_image_dir = "../data"
batch_size = 32
liczba_klas = 10
epoki = 10

# ==========================================
# 2. PRZYGOTOWANIE DANYCH
# ==========================================
print("\nŁadowanie danych...")
train_loader, test_loader, validation_loader = data_setup.create_dataloaders(
    train_csv="../train.csv",
    test_csv="../test.csv",
    validation_csv="../validation.csv",
    img_dir=base_image_dir,
    batch_size=batch_size
)

# ==========================================
# 2.5 WIZUALNA WERYFIKACJA DANYCH
# ==========================================
print("\n--- GENEROWANIE PODGLĄDU ZDJĘĆ ---")


# ==========================================
# 3. BUDOWA MODELU
# ==========================================
print("Budowanie modelu...")
# Zamiast definiować klasę tutaj, używamy tej z pliku model_builder.py
model = model_builder.SatelliteCNN(num_classes=liczba_klas).to(device)

# Funkcja straty i optymalizator pozostają bez zmian
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


