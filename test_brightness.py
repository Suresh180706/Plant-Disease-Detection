import argparse
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

from augmentations import build_eval_transform
from model import load_model_from_checkpoint


IMAGE_PATH = Path("comparison_images/apple_downloaded.jpg")


def parse_args():
    parser = argparse.ArgumentParser(description="Test model robustness across brightness and contrast shifts")
    parser.add_argument("--model", type=Path, default=Path("results_improved/best_improved_cnn.pth"))
    parser.add_argument("--image", type=Path, default=IMAGE_PATH)
    return parser.parse_args()


def predict_image(model, transform, class_names, device, image, label):
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, 3, dim=1)

    print("\n" + "-" * 60)
    print(label)
    for i in range(3):
        index = top_indices[0][i].item()
        confidence = top_probs[0][i].item() * 100
        print(f"{i + 1}. {class_names[index]}: {confidence:.2f}%")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading trained model:", args.model)
    model, class_names, metadata = load_model_from_checkpoint(args.model, device)
    transform = build_eval_transform(
        metadata["image_size"],
        metadata["norm_mean"],
        metadata["norm_std"],
    )

    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    with Image.open(args.image) as image:
        original = image.convert("RGB")

    print("\n" + "=" * 60)
    print("BRIGHTNESS EXPERIMENT")
    print("=" * 60)
    predict_image(model, transform, class_names, device, original, "Original Image")
    for level in [0.6, 0.8, 1.2, 1.4]:
        adjusted = ImageEnhance.Brightness(original).enhance(level)
        predict_image(model, transform, class_names, device, adjusted, f"Brightness Adjustment: {level}x")

    print("\n" + "=" * 60)
    print("CONTRAST EXPERIMENT")
    print("=" * 60)
    for level in [0.8, 1.2, 1.4]:
        adjusted = ImageEnhance.Contrast(original).enhance(level)
        predict_image(model, transform, class_names, device, adjusted, f"Contrast Adjustment: {level}x")


if __name__ == "__main__":
    main()
