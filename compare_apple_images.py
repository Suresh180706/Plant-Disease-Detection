import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from augmentations import build_eval_transform
from model import load_model_from_checkpoint


IMAGE_FOLDER = Path("comparison_images")
IMAGE_FILES = {
    "Original PlantVillage": "apple_original.JPG",
    "Downloaded Apple": "apple_downloaded.jpg",
    "Cropped Apple": "apple_cropped.jpg",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare predictions across PlantVillage vs real-world apple leaves")
    parser.add_argument("--model", type=Path, default=Path("results_improved/best_improved_cnn.pth"))
    parser.add_argument("--output", type=Path, default=Path("results_improved/apple_comparison.csv"))
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading trained model:", args.model)
    model, class_names, metadata = load_model_from_checkpoint(args.model, device)
    print("Model loaded successfully. Architecture:", metadata["arch"])
    print("Device:", device)

    image_size = metadata["image_size"]
    transform = build_eval_transform(image_size, metadata["norm_mean"], metadata["norm_std"])

    results = []
    print("\n" + "=" * 70)
    print("APPLE IMAGE COMPARISON")
    print("=" * 70)

    with torch.inference_mode():
        for image_label, filename in IMAGE_FILES.items():
            image_path = IMAGE_FOLDER / filename
            if not image_path.is_file():
                print("\nMissing image:", image_path)
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                original_width, original_height = image.size
                resized_image = image.resize((image_size, image_size))
                average_rgb = np.asarray(resized_image, dtype=np.float32).mean(axis=(0, 1))
                image_tensor = transform(image).unsqueeze(0).to(device)

            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            top_probabilities, top_indices = torch.topk(probabilities, 3, dim=1)

            predicted_class = class_names[top_indices[0][0].item()]
            confidence = top_probabilities[0][0].item() * 100

            print("\nImage:", image_label)
            print("Filename:", filename)
            print("Original dimensions:", original_width, "x", original_height)
            print("Average RGB:", tuple(round(float(v), 2) for v in average_rgb))
            print("Top prediction:", predicted_class)
            print(f"Confidence: {confidence:.2f}%")
            print("Top 3 predictions:")
            for rank in range(3):
                class_index = top_indices[0][rank].item()
                probability = top_probabilities[0][rank].item() * 100
                print(f"{rank + 1}. {class_names[class_index]}: {probability:.2f}%")

            results.append({
                "Image": image_label,
                "Filename": filename,
                "Width": original_width,
                "Height": original_height,
                "Average R": round(float(average_rgb[0]), 2),
                "Average G": round(float(average_rgb[1]), 2),
                "Average B": round(float(average_rgb[2]), 2),
                "Prediction": predicted_class,
                "Confidence (%)": round(confidence, 2),
            })

    if results:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print("\nResults saved to:", args.output)


if __name__ == "__main__":
    main()
