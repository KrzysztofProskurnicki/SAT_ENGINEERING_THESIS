import json
import matplotlib.pyplot as plt


def zapisz_historie(historia, nazwa_pliku="historia_treningu.json"):
    """
    Zapisuje słownik z historią uczenia do pliku JSON.
    """
    with open(nazwa_pliku, 'w', encoding='utf-8') as plik:
        json.dump(historia, plik, indent=4)
    print(f"[OK] Historia treningu zostala pomyslnie zapisana w pliku: {nazwa_pliku}")


def wczytaj_historie(nazwa_pliku="historia_treningu.json"):
    """
    Wczytuje historię uczenia z pliku JSON.
    """
    with open(nazwa_pliku, 'r', encoding='utf-8') as plik:
        historia = json.load(plik)
    return historia


def narysuj_wykresy_z_pliku(nazwa_pliku="historia_treningu.json", nazwa_wykresu="wykres_uczenia.png"):
    """
    Wczytuje historię z pliku JSON i generuje z niej wykresy,
    zapisując je jako obrazek.
    """
    historia = wczytaj_historie(nazwa_pliku)

    plt.figure(figsize=(12, 5))

    # Wykres Dokładności
    plt.subplot(1, 2, 1)
    plt.plot(historia['train_acc'], label='Trening', marker='o')
    plt.plot(historia['val_acc'], label='Walidacja', marker='o')
    plt.title('Dokładność Modelu (Accuracy)')
    plt.xlabel('Epoka')
    plt.ylabel('Dokładność (%)')
    plt.legend()
    plt.grid(True)

    # Wykres Błędu (Loss)
    plt.subplot(1, 2, 2)
    plt.plot(historia['train_loss'], label='Trening', marker='o')
    plt.plot(historia['val_loss'], label='Walidacja', marker='o')
    plt.title('Błąd Modelu (Loss)')
    plt.xlabel('Epoka')
    plt.ylabel('Strata')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(nazwa_wykresu)
    print(f"[OK] Wykres zostal wygenerowany i zapisany jako: {nazwa_wykresu}")
    # Opcjonalnie: plt.show() # Odkomentuj, jeśli chcesz też wyświetlać wykres na ekranie


class EarlyStopping:
    """
    Zatrzymuje trening, gdy strata walidacyjna przestaje się poprawiać.
    """
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience      # ile epok bez poprawy tolerujemy
        self.min_delta = min_delta    # minimalna zmiana uznawana za poprawę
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
            print(f"[EarlyStopping] Brak poprawy od {self.counter}/{self.patience} epok.")
            if self.counter >= self.patience:
                self.early_stop = True
                print("[EarlyStopping] Trening zatrzymany - walidacja przestala sie poprawiac.")