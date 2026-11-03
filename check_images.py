from pathlib import Path
from collections import Counter
from PIL import Image
import random

DATASET_PATH = Path(
    r"E:\Plant Disease detection\Plant_leave_diseases_dataset_with_augmentation"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)

image_paths = [
    path
    for path in DATASET_PATH.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
]

print("=" * 60)
print("IMAGE INSPECTION")
print("=" * 60)

print("Total image files found:", len(image_paths))

# Inspect a sample rather than opening all images
sample_size = min(100, len(image_paths))
sample_paths = random.sample(image_paths, sample_size)

dimension_counts = Counter()
format_counts = Counter()
invalid_images = []

for image_path in sample_paths:
    try:
        with Image.open(image_path) as image:
            dimension_counts[image.size] += 1
            format_counts[image.format] += 1
            image.verify()
    except Exception as error:
        invalid_images.append((str(image_path), str(error)))

print("\nSample size:", sample_size)

print("\nMost common image dimensions in sample:")

for dimensions, count in dimension_counts.most_common(10):
    print(f"{dimensions}: {count} images")

print("\nImage formats in sample:")

for image_format, count in format_counts.items():
    print(f"{image_format}: {count}")

print("\nInvalid images in sample:", len(invalid_images))

for path, error in invalid_images[:5]:
    print(path, "->", error)

print("\nInspection completed.")