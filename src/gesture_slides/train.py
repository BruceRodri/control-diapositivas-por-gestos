from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader

from .config import load_config, project_path
from .data import (
    GestureDataset, capture_group, discover_samples, limit_user_session_samples, session_splits,
)
from .model import GestureCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_total = 0.0
    labels_all, predictions_all = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_total += criterion(logits, labels).item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            labels_all.extend(labels.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())
    accuracy = float(np.mean(np.asarray(labels_all) == np.asarray(predictions_all)))
    return loss_total / len(loader.dataset), accuracy, labels_all, predictions_all


def evaluate_slide_commands(samples, pose_predictions, command_classes):
    """Evaluate the gesture labels that directly trigger slide commands."""
    y_true = [sample.label for sample in samples]
    y_pred = list(pose_predictions)
    report = classification_report(
        y_true, y_pred, labels=command_classes, target_names=command_classes,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=command_classes)
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "classes": command_classes,
        "unknown_predictions": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena la CNN de gestos de diapositivas")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg, train_cfg = config["data"], config["training"]
    seed = int(train_cfg.get("seed", 42))
    seed_everything(seed)
    source = project_path(config, data_cfg["train_dir"])
    samples = discover_samples(
        source, data_cfg.get("class_labels", {}), data_cfg.get("exclude_user_capture_sessions", {}),
    )
    classes = sorted({sample.label for sample in samples})
    counts = Counter(sample.label for sample in samples)
    minimum_per_class = int(train_cfg.get("minimum_samples_per_class", 10))
    small = {label: n for label, n in counts.items() if n < minimum_per_class}
    if small:
        raise ValueError(f"Muy pocas imágenes por clase (mínimo {minimum_per_class}): {small}")
    # Limit repeated user-camera frames before splitting so each capture session
    # contributes evenly to train/validation/test instead of one long burst dominating.
    max_user_burst = int(train_cfg.get("max_user_images_per_session_class", 16))
    samples = limit_user_session_samples(samples, max_user_burst, seed)
    train_samples, val_samples, test_samples = session_splits(
        samples, seed=seed,
        test_fraction=float(train_cfg.get("test_fraction", 0.15)),
        validation_fraction=float(train_cfg.get("validation_fraction", 0.15)),
    )
    class_to_index = {name: index for index, name in enumerate(classes)}
    image_size = tuple(map(int, data_cfg.get("image_size", [100, 100])))
    batch_size = int(train_cfg.get("batch_size", 32))
    train_ds = GestureDataset(train_samples, class_to_index, image_size, training=True)
    val_ds = GestureDataset(val_samples, class_to_index, image_size)
    test_ds = GestureDataset(test_samples, class_to_index, image_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Equipo de entrenamiento: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    model = GestureCNN(len(classes), pretrained=True).to(device)
    train_class_counts = Counter(sample.label for sample in train_samples)
    class_weights = torch.tensor(
        [len(train_samples) / (len(classes) * train_class_counts[label]) for label in classes],
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print("Pesos balanceados por clase:", {
        label: round(float(weight), 3) for label, weight in zip(classes, class_weights.cpu())
    })
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg.get("learning_rate", 0.001)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0005)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3,
    )
    epochs = int(train_cfg.get("epochs", 30))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    history = []
    best_val_loss = float("inf")
    stale_epochs = 0
    model_path = project_path(config, train_cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
        train_loss, train_accuracy = total_loss / seen, correct / seen
        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        row = {
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "validation_loss": val_loss, "validation_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Época {epoch:02d}/{epochs} | pérdida train {train_loss:.4f} | "
            f"acc train {train_accuracy:.3f} | pérdida val {val_loss:.4f} | acc val {val_accuracy:.3f}"
        )
        if val_loss < best_val_loss:
            best_val_loss, stale_epochs = val_loss, 0
            torch.save({
                "state_dict": model.state_dict(), "classes": classes,
                "image_size": image_size, "epoch": epoch,
                "validation_loss": val_loss, "architecture": "MobileNetV3-Small-ImageNet",
            }, model_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Parada temprana: {patience} épocas sin mejorar validación.")
                break

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_accuracy, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(report["macro avg"]["f1-score"])
    pose_predictions = [classes[index] for index in y_pred]
    command_metrics = evaluate_slide_commands(test_samples, pose_predictions, classes)
    output_dir = model_path.parent
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump({"test_loss": test_loss, "test_accuracy": test_accuracy,
                   "balanced_accuracy": balanced_accuracy, "macro_f1": macro_f1,
                   "classification_report": report, "confusion_matrix": cm.tolist(),
                   "task_level_evaluation": command_metrics,
                   "classes": classes, "split_counts": {
                       "train": len(train_ds), "validation": len(val_ds), "test": len(test_ds),
                   }, "device": str(device),
                   "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
                  stream, indent=2)
    split_manifest = {}
    for split_name, split_samples in (("train", train_samples), ("validation", val_samples), ("test", test_samples)):
        split_manifest[split_name] = {
            "image_count": len(split_samples),
            "class_counts": dict(Counter(sample.label for sample in split_samples)),
            "session_count": len({capture_group(sample) for sample in split_samples}),
        }
    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(split_manifest, stream, indent=2)
    metadata_path = project_path(config, train_cfg.get("metadata_path", "models/metadata.json"))
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump({"classes": classes, "image_size": image_size,
                   "architecture": "MobileNetV3-Small-ImageNet", "best_epoch": checkpoint["epoch"],
                   "test_accuracy": test_accuracy,
                   "device": str(device)}, stream, indent=2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Train")
    axes[0].plot([r["epoch"] for r in history], [r["validation_loss"] for r in history], label="Validación")
    axes[0].set(title="Pérdida por época", xlabel="Época", ylabel="Pérdida")
    axes[0].legend()
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=axes[1], colorbar=False, values_format="d")
    axes[1].set_title(f"CNN pose: {test_accuracy:.1%}")
    command_cm = np.asarray(command_metrics["confusion_matrix"])
    ConfusionMatrixDisplay(
        command_cm, display_labels=command_metrics["classes"],
    ).plot(ax=axes[2], colorbar=False, values_format="d")
    axes[2].set_title(f"Comandos: {command_metrics['accuracy']:.1%}")
    fig.tight_layout()
    fig.savefig(output_dir / "training_results.png", dpi=160)
    plt.close(fig)
    print(f"Mejor modelo: {model_path} (época {checkpoint['epoch']})")
    print(f"Test accuracy: {test_accuracy:.3%}; balanced accuracy: {balanced_accuracy:.3%}; "
          f"macro F1: {macro_f1:.3f}; métricas en {output_dir / 'test_metrics.json'}")
    print(f"Comandos de diapositivas (CNN): {command_metrics['accuracy']:.3%}; "
          f"macro F1: {command_metrics['macro_f1']:.3f}; desconocidas: "
          f"{command_metrics['unknown_predictions']}")


if __name__ == "__main__":
    main()
