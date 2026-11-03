import json
import hashlib
import random
from pathlib import Path
from collections import defaultdict

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATASET_PATH = Path(
    r"E:\Plant Disease detection\Plant_leave_diseases_dataset_with_augmentation"
)

OUTPUT_FILE = Path("dataset_splits_grouped.json")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

rng = random.Random(SEED)

# =====================================================
# 2. FIND CLASSES
# =====================================================

class_names = sorted(
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

if len(class_names) != 39:
    print(f"WARNING: Expected 39 classes, found {len(class_names)}")

class_to_idx = {
    name: index
    for index, name in enumerate(class_names)
}

print("Number of classes:", len(class_names))

# =====================================================
# 3. GROUP BYTE-IDENTICAL IMAGES
# =====================================================

# Organize image groups by class.
# Each group contains paths with identical file contents.

class_groups = defaultdict(lambda: defaultdict(list))
hash_to_class = {}

total_images = 0

for class_name in class_names:
    class_folder = DATASET_PATH / class_name

    for path in sorted(class_folder.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        # Detect identical content assigned to different classes.
        if digest in hash_to_class:
            previous_class = hash_to_class[digest]

            if previous_class != class_name:
                raise ValueError(
                    "Identical image contents found in different classes:\n"
                    f"Class 1: {previous_class}\n"
                    f"Class 2: {class_name}\n"
                    f"File: {path}\n"
                    "Investigate these files before splitting."
                )
        else:
            hash_to_class[digest] = class_name

        class_groups[class_name][digest].append(str(path))
        total_images += 1

print("Total images:", total_images)

# =====================================================
# 4. SPLIT GROUPS WITHIN EACH CLASS
# =====================================================

train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

train_hashes = set()
val_hashes = set()
test_hashes = set()

for class_name in class_names:

    # Every item is a group of byte-identical files.
    groups = list(class_groups[class_name].items())

    rng.shuffle(groups)

    if len(groups) < 3:
        raise ValueError(
            f"Class '{class_name}' has fewer than 3 unique groups. "
            "Cannot guarantee representation in all three splits."
        )

    class_total = sum(len(paths) for _, paths in groups)

    targets = {
        "train": class_total * TRAIN_RATIO,
        "val": class_total * VAL_RATIO,
        "test": class_total * TEST_RATIO,
    }

    split_paths = {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }

    split_labels = {
        "train": train_labels,
        "val": val_labels,
        "test": test_labels,
    }

    split_hashes = {
        "train": train_hashes,
        "val": val_hashes,
        "test": test_hashes,
    }

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    # Place larger groups first to reduce allocation imbalance.
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    for position, (digest, paths) in enumerate(groups):

        remaining_groups = len(groups) - position

        empty_splits = [
            name for name in ("train", "val", "test")
            if counts[name] == 0
        ]

        if remaining_groups == len(empty_splits):
            # Reserve one group for every still-empty split.
            chosen_split = empty_splits[0]
        else:
            # Select the split furthest below its target proportion.
            chosen_split = max(
                ("train", "val", "test"),
                key=lambda name: targets[name] - counts[name]
            )

            # If empty splits still need representation, reserve enough
            # remaining groups for them.
            if empty_splits and remaining_groups <= len(empty_splits):
                chosen_split = empty_splits[0]

        split_paths[chosen_split].extend(paths)
        split_labels[chosen_split].extend(
            [class_to_idx[class_name]] * len(paths)
        )

        split_hashes[chosen_split].add(digest)
        counts[chosen_split] += len(paths)

# =====================================================
# 5. VERIFY THE SPLITS
# =====================================================

assert train_hashes.isdisjoint(val_hashes)
assert train_hashes.isdisjoint(test_hashes)
assert val_hashes.isdisjoint(test_hashes)

expected_classes = set(range(len(class_names)))

for split_name, labels in [
    ("train", train_labels),
    ("val", val_labels),
    ("test", test_labels),
]:
    found_classes = set(labels)
    missing = expected_classes - found_classes

    if missing:
        missing_names = [class_names[i] for i in sorted(missing)]
        raise ValueError(
            f"{split_name} is missing classes: {missing_names}"
        )

# =====================================================
# 6. SAVE A NEW SPLIT FILE
# =====================================================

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

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(split_data, file, indent=2)

# =====================================================
# 7. PRINT SUMMARY
# =====================================================

print("\n" + "=" * 55)
print("GROUPED DATASET SPLIT SUMMARY")
print("=" * 55)

for name, paths in [
    ("Training", train_paths),
    ("Validation", val_paths),
    ("Testing", test_paths),
]:
    print(f"{name:12}: {len(paths):6} images ({len(paths) / total_images * 100:.2f}%)")

print("\nClasses in each split:", len(class_names))
print("Exact duplicate groups crossing splits: 0")
print("Saved to:", OUTPUT_FILE.resolve())
print("\nOriginal dataset_splits.json was not modified.")
print("Original model and results were not modified.")