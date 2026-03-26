"""
Training script for GestureNet on the LeapGestRecog dataset.

Usage:
    python train.py
    python train.py --data_root path/to/leapGestRecog/leapgestrecog/leapGestRecog

Outputs saved to results/:
    best_model.pth      — best model weights (by val accuracy)
    classes.json        — ordered list of class names
    training_curve.png  — loss and accuracy plots
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.loader import get_data_loaders
from model.cnn import GestureNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NUM_EPOCHS = 20
LEARNING_RATE = 0.001


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch.

    Returns:
        (average_loss, accuracy) for the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate the model on a DataLoader.

    Returns:
        (average_loss, accuracy).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def save_training_curve(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    save_path: Path,
) -> None:
    """Generate and save loss/accuracy training curves."""
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, train_losses, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, val_losses, label="Val Loss", marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_accs], label="Train Acc", marker="o", markersize=3)
    ax2.plot(epochs, [a * 100 for a in val_accs], label="Val Acc", marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Training curve saved to '%s'", save_path)


def train(data_root: str = None) -> None:
    """Full training loop with validation, model saving, and curve plotting.

    Args:
        data_root: Optional path to the dataset root directory.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # --- Data ---
    logger.info("Loading dataset...")
    train_loader, val_loader, class_names = get_data_loaders(root_dir=data_root)
    logger.info("Classes: %s", class_names)

    # --- Model ---
    model = GestureNet(num_classes=len(class_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("GestureNet: %d trainable parameters", total_params)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training loop ---
    best_val_acc = 0.0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        logger.info(
            "Epoch %2d/%d | train_loss=%.4f train_acc=%.2f%% | val_loss=%.4f val_acc=%.2f%%",
            epoch, NUM_EPOCHS,
            train_loss, train_acc * 100,
            val_loss, val_acc * 100,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), RESULTS_DIR / "best_model.pth")
            logger.info("  -> New best val accuracy: %.2f%% — model saved", best_val_acc * 100)

    # --- Save class names ---
    classes_path = RESULTS_DIR / "classes.json"
    with open(classes_path, "w") as f:
        json.dump(class_names, f, indent=2)
    logger.info("Class names saved to '%s'", classes_path)

    # --- Save training curve ---
    save_training_curve(
        train_losses, val_losses, train_accs, val_accs,
        RESULTS_DIR / "training_curve.png",
    )

    logger.info("Training complete. Best val accuracy: %.2f%%", best_val_acc * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GestureNet on LeapGestRecog dataset")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help=(
            "Path to dataset root containing subject folders (00-09). "
            "Defaults to leapGestRecog/leapgestrecog/leapGestRecog relative to project root."
        ),
    )
    args = parser.parse_args()
    train(data_root=args.data_root)
