
import csv
from pathlib import Path

import numpy as np


# ==========================================================
# CONFIGURATION
# ==========================================================

RESULTS_DIR = Path("results_grouped")
MATRIX_FILE = RESULTS_DIR / "confusion_matrix.csv"

if not MATRIX_FILE.exists():
    raise FileNotFoundError(
        f"Confusion matrix not found: {MATRIX_FILE}"
    )


# ==========================================================
# LOAD CONFUSION MATRIX
# ==========================================================

with MATRIX_FILE.open(
    "r",
    newline="",
    encoding="utf-8"
) as file:

    rows = list(csv.reader(file))

class_names = rows[0][1:]

matrix = np.array(
    [
        [int(value) for value in row[1:]]
        for row in rows[1:]
    ],
    dtype=int
)

if matrix.shape != (len(class_names), len(class_names)):
    raise ValueError(
        "Confusion matrix dimensions do not match class names."
    )


# ==========================================================
# FIND MOST FREQUENT MISCLASSIFICATIONS
# ==========================================================

errors = []

for actual_index in range(len(class_names)):

    for predicted_index in range(len(class_names)):

        if actual_index == predicted_index:
            continue

        count = int(matrix[actual_index, predicted_index])

        if count > 0:
            errors.append(
                (
                    count,
                    class_names[actual_index],
                    class_names[predicted_index]
                )
            )

errors.sort(reverse=True)

print("=" * 90)
print("TOP 20 CNN MISCLASSIFICATIONS")
print("=" * 90)

print(
    f"{'Count':>7} | "
    f"{'ACTUAL CLASS':<43} | "
    f"PREDICTED CLASS"
)

print("-" * 90)

for count, actual, predicted in errors[:20]:

    print(
        f"{count:7d} | "
        f"{actual[:43]:<43} | "
        f"{predicted}"
    )

print("\nTotal incorrect predictions:", int(matrix.sum() - np.trace(matrix)))
print("Total test images:", int(matrix.sum()))
print("Correct predictions:", int(np.trace(matrix)))
