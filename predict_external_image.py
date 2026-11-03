
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import PlantDiseaseCNN

# Configuration
IMAGE_SIZE = 128
MODEL_PATH = Path("results_verified/best_custom_cnn.pth")


def load_model(device):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device
        )

    class_names = checkpoint["class_names"]

    if checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError("Image size does not match checkpoint.")

    model = PlantDiseaseCNN(
        num_classes=len(class_names)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names


def predict_image(image_path, model, class_names, device):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    except (OSError, UnidentifiedImageError) as error:
        raise RuntimeError(
            f"Could not open image: {image_path}"
        ) from error

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(3, len(class_names))
        )

    results = []

    for probability, index in zip(top_probabilities, top_indices):
        results.append((
            class_names[index.item()],
            probability.item() * 100
        ))

    return image, results


def main():
    parser = argparse.ArgumentParser(
        description="External plant disease image prediction"
    )

    parser.add_argument(
        "image_path",
        help='Image path, e.g. "test_images/tomato_leaf.jpg"'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PLANT DISEASE - EXTERNAL IMAGE TESTING")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Loading trained model...")

    model, class_names = load_model(device)

    print("Model loaded successfully.")
    print("Number of classes:", len(class_names))

    image, results = predict_image(
        args.image_path,
        model,
        class_names,
        device
    )

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print("Top prediction:", results[0][0])
    print(f"Confidence: {results[0][1]:.2f}%")

    print("\nTop 3 predictions:")

    for rank, (name, confidence) in enumerate(results, start=1):
        print(f"{rank}. {name}: {confidence:.2f}%")

    print("\nNote: Confidence is not a guarantee of correctness.")

    plt.figure(figsize=(9, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.title(
        f"Prediction: {results[0][0]}\n"
        f"Confidence: {results[0][1]:.2f}%"
    )
    plt.tight_layout()
    plt.show()


# IMPORTANT: This executes the program.
if __name__ == "__main__":
    main()
