import torch
from datetime import datetime
from sklearn.metrics import precision_recall_fscore_support


def train_step(model, dataloader, loss_fn, optimizer, device):
    model.train()

    loss_sum = 0.0
    correct = 0
    total = 0
    all_labels, all_predictions = [], []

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
        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    mean_value = loss_sum / len(dataloader)
    accuracy = 100 * correct / total

    # Średnie macro dla wszystkich klas, liczone łącznie dla całej epoki.
    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=range(outputs.shape[1]),
        average="macro",
        zero_division=0,
    )
    return mean_value, accuracy, precision, recall, f1_macro


def validation_step(model, dataloader, loss_fn, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0
    all_labels, all_predictions = [], []

    with torch.inference_mode():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss_sum += loss.item()
            _, predictions = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    mean_value = loss_sum / len(dataloader)
    accuracy = 100 * correct / total

    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=range(outputs.shape[1]),
        average="macro",
        zero_division=0,
    )
    return mean_value, accuracy, precision, recall, f1_macro


def test_step(model, dataloader, loss_fn, device):
    return validation_step(model, dataloader, loss_fn, device)


def train(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    epochs,
    device,
    early_stopping=None,
    scheduler=None,
    save_path=None,
):
    history = {
        "train_loss": [],
        "train_acc": [],
        "train_precision": [],
        "train_recall": [],
        "train_f1_macro": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1_macro": [],
        "lr": [],
        "time_start": None,
        "time_end": None,
    }

    best_val_loss = float("inf")

    time_start = datetime.now()
    history["time_start"] = time_start.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[INFO] Trening rozpoczęty: {history['time_start']}")

    for epoch in range(epochs):
        (
            train_loss,
            train_accuracy,
            train_precision,
            train_recall,
            train_f1_macro,
        ) = train_step(model, train_loader, loss_fn, optimizer, device)
        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_f1_macro,
        ) = validation_step(model, val_loader, loss_fn, device)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoka [{epoch + 1}/{epochs}] | "
            f"Training - Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}% | "
            f"Precision (macro): {train_precision:.4f}, "
            f"Recall (macro): {train_recall:.4f}, "
            f"Macro F1: {train_f1_macro:.4f} | "
            f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}% | "
            f"Precision (macro): {val_precision:.4f}, "
            f"Recall (macro): {val_recall:.4f}, "
            f"Macro F1: {val_f1_macro:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                torch.save(model.state_dict(), save_path)
                print(f"[OK] Zapisano nowy najlepszy model (Loss: {best_val_loss:.4f})")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_accuracy)
        history["train_precision"].append(train_precision)
        history["train_recall"].append(train_recall)
        history["train_f1_macro"].append(train_f1_macro)

        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_accuracy)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)
        history["val_f1_macro"].append(val_f1_macro)
        history["lr"].append(current_lr)

        if scheduler is not None:
            scheduler.step(val_loss)

        if early_stopping is not None:
            early_stopping(val_loss)
            if early_stopping.early_stop:
                break

    time_end = datetime.now()
    history["time_end"] = time_end.strftime("%Y-%m-%d %H:%M:%S")
    duration = time_end - time_start
    print(f"\n[INFO] Trening zakończony: {history['time_end']}")
    print(f"[INFO] Całkowity czas treningu: {duration}")
    print("Trening zakończony pomyślnie!")
    return history
