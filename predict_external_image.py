import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image, UnidentifiedImageError

from evaluate_real_world import predict_with_optional_tta
from model import load_model_from_checkpoint


DEFAULT_MODEL_PATH = Path("results_improved/best_improved_cnn.pth")


def resolve_default_model():
    return DEFAULT_MODEL_PATH


def predict_image(image_path, model, class_names, metadata, device, use_tta=True):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    except (OSError, UnidentifiedImageError) as error:
        raise RuntimeError(f"Could not open image: {image_path}") from error

    probabilities = predict_with_optional_tta(
        model,
        image,
        metadata["image_size"],
        metadata["norm_mean"],
        metadata["norm_std"],
        device,
        use_tta=use_tta,
    )

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=min(3, len(class_names)),
    )

    results = [
        (class_names[index.item()], probability.item() * 100)
        for probability, index in zip(top_probabilities, top_indices)
    ]
    return image, results


def main():
    parser = argparse.ArgumentParser(description="External plant disease image prediction")
    parser.add_argument("image_path", help='Image path, e.g. "test_images/apple_healthy.JPG"')
    parser.add_argument("--model", type=Path, default=resolve_default_model())
    parser.add_argument("--no-tta", action="store_true", help="Disable multi-view test-time augmentation")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window")
    parser.add_argument("--save-plot", type=Path, default=None, help="Optional path to save annotated prediction image")
    args = parser.parse_args()

    print("=" * 60)
    print("PLANT DISEASE - EXTERNAL IMAGE TESTING")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Loading model:", args.model)

    model, class_names, metadata = load_model_from_checkpoint(args.model, device)
    print("Model loaded successfully. Architecture:", metadata["arch"])
    print("Number of classes:", len(class_names))

    image, results = predict_image(
        args.image_path,
        model,
        class_names,
        metadata,
        device,
        use_tta=not args.no_tta,
    )

    top_class, top_conf = results[0]
    health_status = "Healthy" if "healthy" in top_class.lower() else (
        "No Leaf Detected" if top_class == "Background_without_leaves" else "Diseased"
    )

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print("Top prediction:", top_class)
    print("Health status: ", health_status)
    print(f"Confidence:    {top_conf:.2f}%")
    print("\nTop 3 predictions:")
    for rank, (name, confidence) in enumerate(results, start=1):
        print(f"{rank}. {name}: {confidence:.2f}%")

    if not args.no_show or args.save_plot is not None:
        plt.figure(figsize=(9, 6))
        plt.imshow(image)
        plt.axis("off")
        plt.title(f"Prediction: {top_class} ({health_status})\nConfidence: {top_conf:.2f}%")
        plt.tight_layout()
        if args.save_plot is not None:
            args.save_plot.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(args.save_plot, dpi=200, bbox_inches="tight")
            print("Saved plot to:", args.save_plot)
        if not args.no_show:
            plt.show()
        plt.close()


if __name__ == "__main__":
    main()
