import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

# Project paths
RESULTS_DIR = Path("results")
PREDICTIONS_FILE = RESULTS_DIR / "test_predictions.csv"
SPLITS_FILE = Path("dataset_splits.json")

# Load predictions and class names
df = pd.read_csv(PREDICTIONS_FILE)

with SPLITS_FILE.open("r", encoding="utf-8") as file:
    split_data = json.load(file)

class_names = split_data["class_names"]

# Keep incorrect predictions
errors = df[df["true_label"] != df["predicted_label"]].copy()

# Select the most common confusion pair
actual_label = 8
predicted_label = 10

selected = errors[
    (errors["true_label"] == actual_label)
    & (errors["predicted_label"] == predicted_label)
]

print("Actual class:", class_names[actual_label])
print("Predicted class:", class_names[predicted_label])
print("Number of errors:", len(selected))

if selected.empty:
    print("No matching errors found.")
    raise SystemExit

# Display up to 12 misclassified images
selected = selected.head(12)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for ax, (_, row) in zip(axes, selected.iterrows()):
    image_path = Path(row["image_path"])

    try:
        with Image.open(image_path) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(
            f"Actual: {row['true_class']}\n"
            f"Predicted: {row['predicted_class']}",
            fontsize=8
        )

    except Exception as exc:
        ax.text(
            0.5, 0.5,
            f"Could not load image:\n{exc}",
            ha="center",
            va="center"
        )

    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

plt.tight_layout()

output_path = RESULTS_DIR / "corn_misclassified_images.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()

print("\nImage report saved to:", output_path.resolve())