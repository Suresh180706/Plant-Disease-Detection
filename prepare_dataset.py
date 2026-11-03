from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import random

# Dataset location
DATASET_PATH = Path(
    r"E:\Plant Disease detection\Plant_leave_diseases_dataset_with_augmentation"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

random.seed(SEED)

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

# Discover class folders
class_names = sorted(
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(class_names)
}

# Collect image paths and labels
image_paths = []
labels = []

for class_name in class_names:
    class_folder = DATASET_PATH / class_name

    for image_path in class_folder.rglob("*"):
        if (
            image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            image_paths.append(str(image_path))
            labels.append(class_to_idx[class_name])

print("Total images:", len(image_paths))
print("Total classes:", len(class_names))

# Split 70% training, 30% temporary
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

# Split temporary set equally into validation and testing
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

print("\nDataset split:")
print(f"Training:   {len(train_paths)} images")
print(f"Validation: {len(val_paths)} images")
print(f"Testing:    {len(test_paths)} images")

print("\nClass mapping:")
for class_name, index in class_to_idx.items():
    print(f"{index}: {class_name}")

# Save split metadata, not the images themselves
import json

output_path = Path("dataset_splits.json")

split_data = {
    "seed": SEED,
    "class_names": class_names,
    "train_paths": train_paths,
    "train_labels": train_labels,
    "val_paths": val_paths,
    "val_labels": val_labels,
    "test_paths": test_paths,
    "test_labels": test_labels,
}

with output_path.open("w", encoding="utf-8") as file:
    json.dump(split_data, file, indent=2)

print(f"\nSplit information saved to: {output_path.resolve()}")