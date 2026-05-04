import torch
from datetime import datetime

def train_step(model, dataloader, loss_fn, optimizer, device):
    model.train()

    loss_sum = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        _, predictions = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    mean_value = loss_sum / len(dataloader)
    accuracy = 100 * correct / total
    return mean_value, accuracy

def validation_step(model, dataloader, loss_fn, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss_sum += loss.item()
            _, predictions = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    mean_value = loss_sum / len(dataloader)
    accuracy = 100 * correct / total
    return mean_value, accuracy

def test_step(model, dataloader, loss_fn, device):
    return validation_step(model, dataloader, loss_fn, device)

def train(model, train_loader, val_loader, loss_fn, optimizer, epochs, device, early_stopping=None, scheduler=None, save_path=None):
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'lr': [],
        'time_start': None, 'time_end': None
    }
    
    best_val_loss = float('inf')

    time_start = datetime.now()
    history['time_start'] = time_start.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[INFO] Trening rozpoczęty: {history['time_start']}")

    for epoch in range(epochs):
        train_loss, train_accuracy = train_step(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_accuracy = validation_step(model, val_loader, loss_fn, device)

        # Pobierz aktualny learning rate
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoka [{epoch + 1}/{epochs}] | "
              f"Training - Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}% | "
              f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}% | "
              f"LR: {current_lr:.6f}")
              
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                torch.save(model.state_dict(), save_path)
                print(f"[OK] Zapisano nowy najlepszy model (Loss: {best_val_loss:.4f})")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_accuracy)
        history['lr'].append(current_lr)

        # Aktualizuj Learning Rate
        if scheduler is not None:
            scheduler.step(val_loss)

        # Sprawdź Early Stopping
        if early_stopping is not None:
            early_stopping(val_loss)
            if early_stopping.early_stop:
                break

    time_end = datetime.now()
    history['time_end'] = time_end.strftime("%Y-%m-%d %H:%M:%S")
    duration = time_end - time_start
    print(f"\n[INFO] Trening zakończony: {history['time_end']}")
    print(f"[INFO] Całkowity czas treningu: {duration}")
    print("Trening zakończony pomyślnie!")
    return history