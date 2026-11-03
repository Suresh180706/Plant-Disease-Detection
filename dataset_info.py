from pathlib import Path

DATASET_PATH = Path(
    r"E:\Plant Disease detection\Plant_leave_diseases_dataset_with_augmentation"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
class_counts = {}

for folder in sorted(DATASET_PATH.iterdir()):
    if folder.is_dir():
        count = sum(
            1 for file in folder.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        class_counts[folder.name] = count
        total_images += count

print("=" * 60)
print("PLANT DISEASE DATASET SUMMARY")
print("=" * 60)
print("Number of classes:", len(class_counts))
print("Total images:", total_images)

print("\nImages per class:")

for name, count in class_counts.items():
    print(f"{name}: {count}")

print("\nClasses with no images:")

empty_classes = [name for name, count in class_counts.items() if count == 0]
print(empty_classes if empty_classes else "None")

print("\nDataset inspection completed.")