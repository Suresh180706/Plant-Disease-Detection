
import json
import csv
import random
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import PlantDiseaseCNN


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

SEED = 42
IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

SPLIT_FILE = Path("dataset_splits_verified.json")
RESULTS_DIR = Path("results_verified")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("PLANT DISEASE DETECTION - CUSTOM CNN TRAINING")
print("=" * 65)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Random seed:", SEED)
print("Split file:", SPLIT_FILE)
print("Results directory:", RESULTS_DIR)


# ==========================================================
# 2. LOAD AND VALIDATE DATASET SPLIT
# ==========================================================

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"{SPLIT_FILE} not found. "
        "Run prepare_verified_dataset.py first."
    )

with SPLIT_FILE.open("r", encoding="utf-8") as file:
    split_data = json.load(file)

required_keys = [
    "class_names",
    "train_paths",
    "train_labels",
    "val_paths",
    "val_labels",
    "test_paths",
    "test_labels"
]

for key in required_keys:
    if key not in split_data:
        raise KeyError(
            f"Required key '{key}' is missing from {SPLIT_FILE}."
        )

class_names = split_data["class_names"]
num_classes = len(class_names)

if num_classes == 0:
    raise ValueError("No classes were found in the dataset split.")

# Check that paths and labels have matching lengths.
for split_name in ["train", "val", "test"]:

    paths = split_data[f"{split_name}_paths"]
    labels = split_data[f"{split_name}_labels"]

    if len(paths) != len(labels):
        raise ValueError(
            f"{split_name}: number of paths and labels do not match."
        )

    if len(paths) == 0:
        raise ValueError(
            f"The {split_name} split contains no images."
        )

    if any(
        not isinstance(label, int) or
        label < 0 or label >= num_classes
        for label in labels
    ):
        raise ValueError(
            f"Invalid class label found in {split_name} split."
        )

    missing_paths = [
        path for path in paths
        if not Path(path).is_file()
    ]

    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} image files are missing from "
            f"the {split_name} split. Example: {missing_paths[0]}"
        )

    print(
        f"{split_name.capitalize()} images: {len(paths):,}"
    )

print("Number of classes:", num_classes)

# Verify that every split contains every class.
expected_labels = set(range(num_classes))

for split_name in ["train", "val", "test"]:

    observed_labels = set(
        split_data[f"{split_name}_labels"]
    )

    missing_labels = expected_labels - observed_labels

    if missing_labels:
        missing_names = [
            class_names[index]
            for index in sorted(missing_labels)
        ]

        raise ValueError(
            f"Classes missing from {split_name} split: "
            f"{missing_names}"
        )

print("All classes are represented in every split.")
print("Dataset split validation passed.")


# ==========================================================
# 3. IMAGE TRANSFORMATIONS
# ==========================================================

# Training augmentation is applied only to training images.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

# Validation images are not randomly augmented.
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# ==========================================================
# 4. CUSTOM DATASET
# ==========================================================

class PlantDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")

                if self.transform:
                    image = self.transform(image)

        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            ) from error

        return image, label


train_dataset = PlantDataset(
    split_data["train_paths"],
    split_data["train_labels"],
    train_transform
)

val_dataset = PlantDataset(
    split_data["val_paths"],
    split_data["val_labels"],
    val_transform
)


# ==========================================================
# 5. DATA LOADERS
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("\nData loaders created successfully.")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ==========================================================
# 6. CREATE CNN MODEL
# ==========================================================

model = PlantDiseaseCNN(
    num_classes=num_classes
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nCustom CNN model created.")
print("Trainable parameters:", f"{trainable_parameters:,}")


# ==========================================================
# 7. TRAINING AND VALIDATION FUNCTION
# ==========================================================

def run_epoch(loader, training):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=(device.type == "cuda")
            )

            labels = labels.to(
                device,
                non_blocking=(device.type == "cuda")
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            current_batch_size = labels.size(0)

            total_loss += (
                loss.item() * current_batch_size
            )

            predictions = outputs.argmax(dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_predictions += current_batch_size

    if total_predictions == 0:
        raise RuntimeError("The data loader returned no images.")

    average_loss = total_loss / total_predictions

    accuracy = (
        correct_predictions / total_predictions
    ) * 100.0

    return average_loss, accuracy


# ==========================================================
# 8. TRAINING LOOP
# ==========================================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_val_accuracy = -1.0
best_epoch = 0

best_model_path = RESULTS_DIR / "best_custom_cnn.pth"

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    start_time = time.time()

    train_loss, train_accuracy = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_accuracy = run_epoch(
        val_loader,
        training=False
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    elapsed = time.time() - start_time

    print(f"Epoch [{epoch + 1}/{EPOCHS}]")
    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}%"
    )
    print(
        f"Val Loss:   {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )
    print(f"Time: {elapsed / 60:.2f} minutes")
    print("-" * 55)

    # Keep the checkpoint with the highest validation accuracy.
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
                "num_classes": num_classes,
                "epoch": best_epoch,
                "val_accuracy": best_val_accuracy,
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "split_file": str(SPLIT_FILE)
            },
            best_model_path
        )

        print("Best validation checkpoint saved.")

    print(f"Epoch duration: {elapsed / 60:.2f} minutes\n")


# ==========================================================
# 9. SAVE TRAINING HISTORY
# ==========================================================

history_path = RESULTS_DIR / "training_history.csv"

with history_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ])

    for index in range(EPOCHS):

        writer.writerow([
            index + 1,
            history["train_loss"][index],
            history["val_loss"][index],
            history["train_accuracy"][index],
            history["val_accuracy"][index]
        ])


# ==========================================================
# 10. SAVE EXPERIMENT CONFIGURATION
# ==========================================================

config_path = RESULTS_DIR / "training_config.json"

config = {
    "seed": SEED,
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "num_classes": num_classes,
    "train_images": len(train_dataset),
    "validation_images": len(val_dataset),
    "split_file": str(SPLIT_FILE),
    "device": str(device),
    "best_epoch": best_epoch,
    "best_validation_accuracy": best_val_accuracy
}

with config_path.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(config, file, indent=4)


# ==========================================================
# 11. PLOT ACCURACY
# ==========================================================

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Custom CNN - Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

accuracy_plot_path = RESULTS_DIR / "accuracy_curve.png"

plt.savefig(
    accuracy_plot_path,
    dpi=300
)

plt.close()


# ==========================================================
# 12. PLOT LOSS
# ==========================================================

plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    history["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Custom CNN - Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

loss_plot_path = RESULTS_DIR / "loss_curve.png"

plt.savefig(
    loss_plot_path,
    dpi=300
)

plt.close()


# ==========================================================
# 13. FINAL SUMMARY
# ==========================================================

print("=" * 65)
print("TRAINING COMPLETED")
print("=" * 65)

print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print(f"Best epoch: {best_epoch}")
print("Best model:", best_model_path)
print("Training history:", history_path)
print("Configuration:", config_path)
print("Accuracy graph:", accuracy_plot_path)
print("Loss graph:", loss_plot_path)

if device.type == "cuda":

    print(
        "Peak GPU memory allocated:",
        round(
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            2
        ),
        "MB"
    )