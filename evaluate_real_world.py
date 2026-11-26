import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from augmentations import build_eval_transform
from dataset_utils import IMAGE_EXTENSIONS
from model import load_model_from_checkpoint


PLANT_CLASS_MAP = {
    "Apple": "Apple___healthy",
    "Pepper": "Pepper,_bell___healthy",
    "Tomato": "Tomato___healthy",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on real-world healthy leaf images")
    parser.add_argument("--model", type=Path, default=Path("results_improved/best_improved_cnn.pth"))
    parser.add_argument("--dataset", type=Path, default=Path("real_world_dataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_improved"))
    parser.add_argument("--tta", action="store_true", help="Average predictions across flip + center crop views")
    return parser.parse_args()


def predict_with_optional_tta(model, image, image_size, mean, std, device, use_tta=False):
    eval_tf = build_eval_transform(image_size, mean, std)
    views = [eval_tf(image)]

    if use_tta:
        flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        views.append(eval_tf(flipped))
        w, h = image.size
        crop_side = int(min(w, h) * 0.85)
        if crop_side > 16:
            crop_tf = transforms.CenterCrop(crop_side)
            views.append(eval_tf(crop_tf(image)))
            views.append(eval_tf(crop_tf(flipped)))

    batch = torch.stack(views, dim=0).to(device)
    with torch.inference_mode():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).mean(dim=0)
    return probs


def main():
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.dataset.is_dir():
        raise FileNotFoundError(f"Real-world dataset folder not found: {args.dataset}")

    model, class_names, metadata = load_model_from_checkpoint(args.model, device)

    print("=" * 65)
    print("REAL-WORLD HEALTHY LEAF IMAGE EVALUATION")
    print("=" * 65)
    print("Device:", device)
    print("Model:", args.model)
    print("Architecture:", metadata["arch"])
    print("TTA enabled:", args.tta)
    print("Number of classes:", len(class_names))

    results = []

    for plant_folder in sorted(args.dataset.iterdir()):
        if not plant_folder.is_dir():
            continue

        actual_plant = plant_folder.name
        if actual_plant not in PLANT_CLASS_MAP:
            print("\nSkipping unknown folder:", actual_plant)
            continue

        actual_class = PLANT_CLASS_MAP[actual_plant]
        if actual_class not in class_names:
            raise ValueError(f"Class not found in model: {actual_class}")

        image_paths = sorted(
            path
            for path in plant_folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in image_paths:
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
            except (OSError, UnidentifiedImageError) as error:
                print("Could not read:", image_path, error)
                continue

            probs = predict_with_optional_tta(
                model,
                image,
                metadata["image_size"],
                metadata["norm_mean"],
                metadata["norm_std"],
                device,
                use_tta=args.tta,
            )
            top_probs, top_indices = torch.topk(probs, k=min(3, len(class_names)))
            predicted_class = class_names[top_indices[0].item()]
            confidence_value = top_probs[0].item() * 100.0
            is_exact_correct = predicted_class == actual_class
            is_healthy_pred = "healthy" in predicted_class.lower()

            results.append({
                "Image": image_path.name,
                "Actual Class": actual_class,
                "Predicted Class": predicted_class,
                "Confidence (%)": round(confidence_value, 2),
                "Healthy Predicted": is_healthy_pred,
                "Correct": is_exact_correct,
            })

            status = "CORRECT" if is_exact_correct else "INCORRECT"
            top3_str = ", ".join(
                f"{class_names[idx.item()]} ({p.item() * 100:.1f}%)"
                for p, idx in zip(top_probs, top_indices)
            )
            print(f"\nImage: {image_path.name}")
            print(f"Actual: {actual_class}")
            print(f"Top-3:  {top3_str}")
            print(f"Result: {status} | Healthy status predicted: {is_healthy_pred}")

    csv_path = args.results_dir / "real_world_results.csv"
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "Image",
                    "Actual Class",
                    "Predicted Class",
                    "Confidence (%)",
                    "Healthy Predicted",
                    "Correct",
                ],
            )
            writer.writeheader()
            writer.writerows(results)

        exact_correct = sum(row["Correct"] for row in results)
        healthy_correct = sum(row["Healthy Predicted"] for row in results)
        total_count = len(results)

        print("\n" + "=" * 65)
        print("REAL-WORLD EVALUATION SUMMARY")
        print("=" * 65)
        print("Total images:", total_count)
        print(f"Exact species+healthy correct: {exact_correct}/{total_count} ({exact_correct / total_count * 100:.2f}%)")
        print(f"Predicted any healthy class:   {healthy_correct}/{total_count} ({healthy_correct / total_count * 100:.2f}%)")
        print("Results saved to:", csv_path)
    else:
        print("\nNo valid images found. Check your folder structure.")


if __name__ == "__main__":
    main()
