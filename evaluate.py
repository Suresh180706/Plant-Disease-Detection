import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from augmentations import build_eval_transform
from dataset_utils import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_SPLIT_FILE,
    PlantDataset,
    load_split_data,
)
from model import load_model_from_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Plant Disease CNN on test set")
    parser.add_argument("--model", type=Path, default=Path("results_improved/best_improved_cnn.pth"))
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--results-dir", type=Path, default=Path("results_improved"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.model.is_file():
        raise FileNotFoundError(f"Trained model not found: {args.model}")

    print("=" * 65)
    print("PLANT DISEASE DETECTION - TEST SET EVALUATION")
    print("=" * 65)
    print("Device:", device)
    print("Model:", args.model)

    model, class_names, metadata = load_model_from_checkpoint(args.model, device)
    split_data = load_split_data(args.split_file, args.dataset_root)

    if split_data["class_names"] != class_names:
        raise ValueError("Checkpoint class names do not match dataset split class names.")

    test_paths = split_data["test_paths"]
    test_labels = split_data["test_labels"]
    num_classes = len(class_names)

    print("Architecture:", metadata["arch"])
    print("Image size:", metadata["image_size"])
    print("Number of classes:", num_classes)
    print("Test images:", len(test_paths))

    test_transform = build_eval_transform(
        metadata["image_size"],
        metadata["norm_mean"],
        metadata["norm_std"],
    )
    test_dataset = PlantDataset(test_paths, test_labels, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_true_labels = []
    all_predicted_labels = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            all_true_labels.extend(labels.numpy().tolist())
            all_predicted_labels.extend(predictions.cpu().numpy().tolist())

    y_true = np.asarray(all_true_labels)
    y_pred = np.asarray(all_predicted_labels)

    test_accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Healthy-specific accuracy across all 12 healthy classes
    healthy_indices = {i for i, name in enumerate(class_names) if "healthy" in name.lower()}
    healthy_mask = np.isin(y_true, list(healthy_indices))
    healthy_accuracy = float((y_true[healthy_mask] == y_pred[healthy_mask]).mean()) if healthy_mask.any() else 0.0

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\n" + "=" * 65)
    print("OVERALL TEST METRICS")
    print("=" * 65)
    print(f"Test accuracy:         {test_accuracy * 100:.2f}%")
    print(f"Healthy classes acc:   {healthy_accuracy * 100:.2f}%")
    print(f"Macro precision:       {macro_precision * 100:.2f}%")
    print(f"Macro recall:          {macro_recall * 100:.2f}%")
    print(f"Macro F1-score:        {macro_f1 * 100:.2f}%")
    print(f"Weighted precision:    {weighted_precision * 100:.2f}%")
    print(f"Weighted recall:       {weighted_recall * 100:.2f}%")
    print(f"Weighted F1-score:     {weighted_f1 * 100:.2f}%")
    print("\n" + "=" * 65)
    print("CLASSIFICATION REPORT")
    print("=" * 65)
    print(report)

    metrics_path = args.results_dir / "test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Test Accuracy (%)", test_accuracy * 100])
        writer.writerow(["Healthy Classes Accuracy (%)", healthy_accuracy * 100])
        writer.writerow(["Macro Precision (%)", macro_precision * 100])
        writer.writerow(["Macro Recall (%)", macro_recall * 100])
        writer.writerow(["Macro F1-score (%)", macro_f1 * 100])
        writer.writerow(["Weighted Precision (%)", weighted_precision * 100])
        writer.writerow(["Weighted Recall (%)", weighted_recall * 100])
        writer.writerow(["Weighted F1-score (%)", weighted_f1 * 100])

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_path = args.results_dir / "classification_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Class", "Precision", "Recall", "F1-score", "Support"])
        for class_name in class_names:
            vals = report_dict[class_name]
            writer.writerow([
                class_name,
                vals["precision"],
                vals["recall"],
                vals["f1-score"],
                int(vals["support"]),
            ])

    predictions_path = args.results_dir / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_label", "predicted_label", "correct"])
        for path, t_idx, p_idx in zip(test_paths, y_true.tolist(), y_pred.tolist()):
            writer.writerow([path, class_names[t_idx], class_names[p_idx], t_idx == p_idx])

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_path = args.results_dir / "confusion_matrix.csv"
    with cm_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + class_names)
        for index, row in enumerate(cm):
            writer.writerow([class_names[index]] + row.tolist())

    fig, ax = plt.subplots(figsize=(22, 20))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, include_values=False, xticks_rotation="vertical", colorbar=True)
    plt.title(f"CNN ({metadata['arch']}) - Test Confusion Matrix")
    plt.tight_layout()
    confusion_plot_path = args.results_dir / "confusion_matrix.png"
    plt.savefig(confusion_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved evaluation files to:", args.results_dir)


if __name__ == "__main__":
    main()
