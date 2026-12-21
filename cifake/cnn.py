"""Two-block CIFAKE CNN and its validation-driven training loop."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .analysis import classification_metrics, plot_confusion, plot_curves
from .data import ManifestImageDataset, SEED, read_manifest, select_rows
from .metadata import run_metadata, write_json


class CifakeCNN(nn.Module):
    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 2),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def _epoch(model, loader, criterion, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss = correct = count = 0
    predictions, targets = [], []
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        if optimizer is not None:
            optimizer.zero_grad()
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        predicted = logits.argmax(dim=1)
        batch_count = len(labels)
        total_loss += float(loss.item()) * batch_count
        correct += int((predicted == labels).sum().item())
        count += batch_count
        predictions.extend(predicted.cpu().tolist())
        targets.extend(labels.cpu().tolist())
    return total_loss / count, correct / count, targets, predictions


def train_cnn(data_root: Path, manifest: Path, output_dir: Path,
              smoke: bool = False, smoke_per_class: int = 8,
              epochs: int = 15, batch_size: int = 128, learning_rate: float = 0.001,
              patience: int = 3, dropout: float = 0.5, device_name: str = "auto",
              progress: bool = False, num_workers: int = 0) -> dict:
    metadata = run_metadata(manifest, smoke, include_torch=True)
    rows = read_manifest(manifest, {"train", "validation"})
    train_rows = select_rows(rows, "train", smoke, smoke_per_class)
    validation_rows = select_rows(rows, "validation", smoke, smoke_per_class)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = choose_device(device_name)
    model = CifakeCNN(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(ManifestImageDataset(train_rows, data_root),
                              batch_size=batch_size, shuffle=True, generator=generator,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(ManifestImageDataset(validation_rows, data_root),
                                   batch_size=batch_size, shuffle=False,
                                   num_workers=num_workers, pin_memory=device.type == "cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(p.numel() for p in model.parameters())
    write_json(output_dir / "configuration.json", {
        **metadata, "model": "two-block CNN", "parameter_count": parameter_count,
        "device": str(device), "optimizer": "Adam", "learning_rate": learning_rate,
        "batch_size": batch_size, "dropout": dropout, "patience": patience,
        "num_workers": num_workers,
        "epoch_budget": epochs, "training_samples": len(train_rows),
        "validation_samples": len(validation_rows),
    })
    history = []
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, train_accuracy, _, _ = _epoch(model, train_loader, criterion, device, optimizer)
        validation_loss, validation_accuracy, _, _ = _epoch(
            model, validation_loader, criterion, device)
        elapsed = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_accuracy": train_accuracy,
                        "validation_loss": validation_loss,
                        "validation_accuracy": validation_accuracy,
                        "epoch_seconds": time.perf_counter() - epoch_started,
                        "elapsed_seconds": elapsed})
        if validation_loss < best_loss:
            best_loss, best_epoch, stale_epochs = validation_loss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "dropout": dropout,
                        "manifest_sha256": metadata["manifest_sha256"],
                        "smoke": smoke, "fixture": metadata["fixture"]},
                       output_dir / "best_cnn.pt")
        else:
            stale_epochs += 1
        with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if progress:
            remaining = elapsed * (epochs - epoch) / epoch
            print(f"Epoch {epoch}/{epochs}: train loss {train_loss:.4f}, validation loss "
                  f"{validation_loss:.4f}, train accuracy {train_accuracy:.4f}, "
                  f"validation accuracy {validation_accuracy:.4f}; "
                  f"{history[-1]['epoch_seconds']:.0f}s epoch, ~{remaining:.0f}s to epoch budget "
                  f"(early stopping may finish sooner)", flush=True)
        if stale_epochs >= patience:
            if progress:
                print(f"Early stopping after epoch {epoch}; best epoch {best_epoch}.", flush=True)
            break
    training_seconds = time.perf_counter() - started
    plot_curves(history, output_dir / "training_curves.png")

    checkpoint = torch.load(output_dir / "best_cnn.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    validation_loss, _, y_true, y_pred = _epoch(model, validation_loader, criterion, device)
    metrics = classification_metrics(y_true, y_pred)
    plot_confusion(metrics["confusion_matrix"], "CNN: validation",
                   output_dir / "validation_confusion.png")
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    result = {
        **metadata, "model": "two-block CNN", "parameter_count": parameter_count,
        "device": str(device), "hardware": hardware, "optimizer": "Adam",
        "learning_rate": learning_rate, "batch_size": batch_size,
        "dropout": dropout, "patience": patience, "num_workers": num_workers,
        "epoch_budget": epochs,
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_validation_loss": validation_loss,
        "training_seconds": training_seconds,
        "training_samples": len(train_rows), "validation_samples": len(validation_rows),
        "validation_metrics": metrics,
    }
    write_json(output_dir / "run.json", result)
    return result
