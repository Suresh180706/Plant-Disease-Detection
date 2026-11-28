import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentations import build_eval_transform, build_train_transforms
from dataset_utils import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_SPLIT_FILE,
    PlantDataset,
    load_split_data,
)
from model import build_model, get_arch_defaults


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Plant Disease Detection CNN with background-invariant augmentation"
    )
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet34", "mobilenet_v3_large", "custom_cnn"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--results-dir", type=Path, default=Path("results_improved"))
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels, num_classes):
    counts = Counter(labels)
    raw_weights = np.array(
        [1.0 / np.sqrt(max(counts[i], 1)) for i in range(num_classes)],
        dtype=np.float32,
    )
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    healthy_label_set,
    optimizer=None,
    scaler=None,
    training=False,
):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    healthy_correct = 0
    healthy_total = 0

    use_amp = device.type == "cuda"

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            predictions = outputs.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += batch_size

            # Track accuracy specifically on healthy leaf classes.
            for pred, target in zip(predictions.tolist(), labels.tolist()):
                if target in healthy_label_set:
                    healthy_total += 1
                    if pred == target:
                        healthy_correct += 1

    if total_predictions == 0:
        raise RuntimeError("The data loader returned no images.")

    avg_loss = total_loss / total_predictions
    accuracy = (correct_predictions / total_predictions) * 100.0
    healthy_accuracy = (
        (healthy_correct / healthy_total) * 100.0 if healthy_total > 0 else accuracy
    )
    return avg_loss, accuracy, healthy_accuracy


def main():
    args = parse_args()
    set_seed(args.seed)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size, norm_mean, norm_std = get_arch_defaults(args.arch)

    print("=" * 65)
    print("PLANT DISEASE DETECTION - IMPROVED CNN TRAINING")
    print("=" * 65)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Architecture:", args.arch)
    print("Pretrained:", not args.no_pretrained)
    print("Image size:", image_size)
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Learning rate:", args.lr)
    print("Split file:", args.split_file)
    print("Dataset root:", args.dataset_root)
    print("Results directory:", args.results_dir)

    split_data = load_split_data(args.split_file, args.dataset_root)
    class_names = split_data["class_names"]
    num_classes = len(class_names)

    expected_labels = set(range(num_classes))
    for split_name in ("train", "val", "test"):
        observed = set(split_data[f"{split_name}_labels"])
        missing = expected_labels - observed
        if missing:
            missing_names = [class_names[i] for i in sorted(missing)]
            raise ValueError(f"Classes missing from {split_name}: {missing_names}")
        print(f"{split_name.capitalize()} images: {len(split_data[f'{split_name}_paths']):,}")

    print("Number of classes:", num_classes)

    healthy_label_set = {
        idx for idx, name in enumerate(class_names) if "healthy" in name.lower()
    }
    background_label_idx = next(
        (idx for idx, name in enumerate(class_names) if name == "Background_without_leaves"),
        None,
    )
    print("Healthy classes tracked:", len(healthy_label_set))

    train_leaf_tf, train_bg_tf = build_train_transforms(image_size, norm_mean, norm_std)
    val_tf = build_eval_transform(image_size, norm_mean, norm_std)

    train_dataset = PlantDataset(
        split_data["train_paths"],
        split_data["train_labels"],
        transform=train_leaf_tf,
        background_transform=train_bg_tf,
        background_label_idx=background_label_idx,
    )
    val_dataset = PlantDataset(
        split_data["val_paths"],
        split_data["val_labels"],
        transform=val_tf,
    )

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_model(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
    ).to(device)

    class_weights = compute_class_weights(split_data["train_labels"], num_classes).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", f"{trainable_params:,}")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_healthy_accuracy": [],
        "val_healthy_accuracy": [],
    }

    best_score = -1.0
    best_val_accuracy = -1.0
    best_healthy_val_accuracy = -1.0
    best_epoch = 0
    best_model_path = args.results_dir / "best_improved_cnn.pth"

    print("\nStarting training...\n")
    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss, train_acc, train_healthy_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            healthy_label_set,
            optimizer=optimizer,
            scaler=scaler,
            training=True,
        )
        val_loss, val_acc, val_healthy_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            healthy_label_set,
            training=False,
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["train_healthy_accuracy"].append(train_healthy_acc)
        history["val_healthy_accuracy"].append(val_healthy_acc)

        elapsed = time.time() - start_time
        combined_score = 0.5 * val_acc + 0.5 * val_healthy_acc

        print(f"Epoch [{epoch + 1}/{args.epochs}] ({elapsed:.1f}s)")
        print(
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
            f"| Train Healthy Acc: {train_healthy_acc:.2f}%"
        )
        print(
            f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}% "
            f"| Val Healthy Acc:   {val_healthy_acc:.2f}%"
        )

        if combined_score > best_score:
            best_score = combined_score
            best_val_accuracy = val_acc
            best_healthy_val_accuracy = val_healthy_acc
            best_epoch = epoch + 1

            torch.save(
                {
                    "arch": args.arch,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": image_size,
                    "norm_mean": norm_mean,
                    "norm_std": norm_std,
                    "num_classes": num_classes,
                    "epoch": best_epoch,
                    "val_accuracy": best_val_accuracy,
                    "healthy_val_accuracy": best_healthy_val_accuracy,
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                    "split_file": str(args.split_file),
                },
                best_model_path,
            )
            print("-> Saved new best checkpoint:", best_model_path)
        print("-" * 65)

    history_path = args.results_dir / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "train_accuracy",
            "val_accuracy",
            "train_healthy_accuracy",
            "val_healthy_accuracy",
        ])
        for idx in range(args.epochs):
            writer.writerow([
                idx + 1,
                history["train_loss"][idx],
                history["val_loss"][idx],
                history["train_accuracy"][idx],
                history["val_accuracy"][idx],
                history["train_healthy_accuracy"][idx],
                history["val_healthy_accuracy"][idx],
            ])

    config_path = args.results_dir / "training_config.json"
    config = {
        "arch": args.arch,
        "pretrained": not args.no_pretrained,
        "seed": args.seed,
        "image_size": image_size,
        "norm_mean": list(norm_mean),
        "norm_std": list(norm_std),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "num_classes": num_classes,
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "split_file": str(args.split_file),
        "dataset_root": str(args.dataset_root),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "best_healthy_validation_accuracy": best_healthy_val_accuracy,
    }
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    epochs_range = range(1, args.epochs + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs_range, history["train_accuracy"], marker="o", label="Train Accuracy")
    plt.plot(epochs_range, history["val_accuracy"], marker="o", label="Val Accuracy")
    plt.plot(epochs_range, history["val_healthy_accuracy"], marker="s", linestyle="--", label="Val Healthy Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"Improved CNN ({args.arch}) - Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.results_dir / "accuracy_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(epochs_range, history["train_loss"], marker="o", label="Training Loss")
    plt.plot(epochs_range, history["val_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Improved CNN ({args.arch}) - Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.results_dir / "loss_curve.png", dpi=300)
    plt.close()

    print("=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
    print(f"Best healthy validation accuracy: {best_healthy_val_accuracy:.2f}%")
    print("Best model:", best_model_path)


if __name__ == "__main__":
    main()
