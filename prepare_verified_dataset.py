import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path(
    r"E:\Plant Disease detection\Plant_leave_diseases_dataset_with_augmentation"
)
SIMILARITY_CSV = Path("similarity_check/similar_image_matches.csv")

OUTPUT_FILE = Path("dataset_splits_verified.json")
AUDIT_FILE = Path("dataset_grouping_audit.json")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

if not SIMILARITY_CSV.exists():
    raise FileNotFoundError(
        f"Similarity CSV not found: {SIMILARITY_CSV.resolve()}"
    )

rng = random.Random(SEED)


# ============================================================
# UNION-FIND: KEEP RELATED FILES IN ONE GROUP
# ============================================================

class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):
        self.add(item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def normalized_path(value):
    # The project is being run on Windows.
    return str(Path(value).resolve()).casefold()


# ============================================================
# 1. FIND ALL CLASSES AND IMAGES
# ============================================================

class_names = sorted(
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

if len(class_names) != 39:
    print(f"WARNING: Expected 39 classes, found {len(class_names)}")

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(class_names)
}

image_paths_by_key = {}
path_to_class = {}

for class_name in class_names:
    class_folder = DATASET_PATH / class_name

    for path in sorted(class_folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = normalized_path(path)
            image_paths_by_key[key] = str(path.resolve())
            path_to_class[key] = class_name

all_keys = sorted(image_paths_by_key)
print("Number of classes:", len(class_names))
print("Total images:", len(all_keys))


# ============================================================
# 2. GROUP BYTE-IDENTICAL IMAGES USING SHA-256
# ============================================================

uf = UnionFind()
for key in all_keys:
    uf.add(key)

hash_to_first_path = {}
hash_to_class = {}

for index, key in enumerate(all_keys, start=1):
    path = Path(image_paths_by_key[key])

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    class_name = path_to_class[key]

    if digest in hash_to_class and hash_to_class[digest] != class_name:
        raise ValueError(
            "Byte-identical images found under different class labels:\n"
            f"Class 1: {hash_to_class[digest]}\n"
            f"Class 2: {class_name}\n"
            f"File: {path}"
        )

    if digest in hash_to_first_path:
        uf.union(key, hash_to_first_path[digest])
    else:
        hash_to_first_path[digest] = key
        hash_to_class[digest] = class_name

    if index % 5000 == 0:
        print(f"Hashed {index}/{len(all_keys)} images")


# ============================================================
# 3. ADD MANUALLY REVIEWED pHash DISTANCE-0 APPLE PAIRS
#
# The user visually reviewed the distance-0 contact sheet and
# approved the Apple pairs for grouping.
# The Potato___healthy pair is intentionally excluded because
# its pixel-difference check was inconsistent with a duplicate.
# ============================================================

approved_pair_count = 0
skipped_non_apple = 0
missing_csv_paths = []

with SIMILARITY_CSV.open(
    "r", newline="", encoding="utf-8-sig"
) as file:
    reader = csv.DictReader(file)

    required_columns = {
        "image_1", "image_2", "class_1", "class_2", "hamming_distance"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError(
            "CSV does not contain the expected columns: "
            + ", ".join(sorted(required_columns))
        )

    for row in reader:
        if int(row["hamming_distance"]) != 0:
            continue

        class_1 = row["class_1"]
        class_2 = row["class_2"]

        # Include only the visually reviewed Apple pairs.
        # This includes the exact duplicate pair too.
        if not (
            class_1.startswith("Apple___")
            and class_2.startswith("Apple___")
            and class_1 == class_2
        ):
            skipped_non_apple += 1
            continue

        key_1 = normalized_path(row["image_1"])
        key_2 = normalized_path(row["image_2"])

        if key_1 not in image_paths_by_key:
            missing_csv_paths.append(row["image_1"])
            continue

        if key_2 not in image_paths_by_key:
            missing_csv_paths.append(row["image_2"])
            continue

        uf.union(key_1, key_2)
        approved_pair_count += 1

if missing_csv_paths:
    raise FileNotFoundError(
        "Some paths from the similarity CSV were not found in the dataset. "
        "First missing path: " + missing_csv_paths[0]
    )

print("Reviewed Apple pHash distance-0 pairs grouped:", approved_pair_count)
print("Non-Apple distance-0 pairs excluded:", skipped_non_apple)


# ============================================================
# 4. BUILD GROUPS WITHIN EACH CLASS
# ============================================================

components = defaultdict(list)

for key in all_keys:
    components[uf.find(key)].append(key)

class_groups = defaultdict(list)

for members in components.values():
    member_classes = {path_to_class[key] for key in members}

    if len(member_classes) != 1:
        raise ValueError(
            "A duplicate group contains multiple class labels: "
            + str(sorted(member_classes))
        )

    class_name = next(iter(member_classes))
    paths = [image_paths_by_key[key] for key in members]
    class_groups[class_name].append(paths)

# Count groups containing more than one file.
multi_image_groups = sum(
    1
    for groups in class_groups.values()
    for group in groups
    if len(group) > 1
)

print("Total connected image groups:", sum(
    len(groups) for groups in class_groups.values()
))
print("Groups containing multiple images:", multi_image_groups)


# ============================================================
# 5. SPLIT GROUPS WITHIN EACH CLASS
# ============================================================

train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

path_to_split = {}
group_audit = []

for class_name in class_names:
    groups = list(class_groups[class_name])
    rng.shuffle(groups)

    if len(groups) < 3:
        raise ValueError(
            f"Class '{class_name}' has fewer than 3 independent groups. "
            "Cannot represent it in all three splits."
        )

    class_total = sum(len(group) for group in groups)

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

    counts = {"train": 0, "val": 0, "test": 0}
    split_group_counts = {"train": 0, "val": 0, "test": 0}

    # Largest groups first to reduce allocation imbalance.
    groups.sort(key=len, reverse=True)

    for position, group in enumerate(groups):
        remaining_groups = len(groups) - position

        empty_splits = [
            name for name in ("train", "val", "test")
            if split_group_counts[name] == 0
        ]

        if remaining_groups == len(empty_splits):
            chosen_split = empty_splits[0]
        else:
            chosen_split = max(
                ("train", "val", "test"),
                key=lambda name: targets[name] - counts[name]
            )

            if empty_splits and remaining_groups <= len(empty_splits):
                chosen_split = empty_splits[0]

        label = class_to_idx[class_name]

        split_paths[chosen_split].extend(group)
        split_labels[chosen_split].extend([label] * len(group))

        counts[chosen_split] += len(group)
        split_group_counts[chosen_split] += 1

        for path in group:
            path_to_split[normalized_path(path)] = chosen_split

        if len(group) > 1:
            group_audit.append({
                "class": class_name,
                "split": chosen_split,
                "image_count": len(group),
                "paths": group,
            })


# ============================================================
# 6. VERIFY NO GROUP CROSSES SPLITS
# ============================================================

for members in components.values():
    assigned_splits = {
        path_to_split[key] for key in members
    }

    if len(assigned_splits) != 1:
        raise AssertionError(
            "Leakage detected: a connected duplicate group crosses splits."
        )

expected_classes = set(range(len(class_names)))

for split_name, labels in [
    ("train", train_labels),
    ("val", val_labels),
    ("test", test_labels),
]:
    missing = expected_classes - set(labels)

    if missing:
        missing_names = [class_names[i] for i in sorted(missing)]
        raise ValueError(
            f"{split_name} is missing classes: {missing_names}"
        )

all_split_paths = train_paths + val_paths + test_paths

if len(all_split_paths) != len(set(normalized_path(p) for p in all_split_paths)):
    raise AssertionError("An image path appears more than once in the splits.")

if len(all_split_paths) != len(all_keys):
    raise AssertionError(
        f"Image count mismatch: assigned {len(all_split_paths)}, "
        f"found {len(all_keys)}"
    )


# ============================================================
# 7. SAVE NEW SPLIT AND AUDIT FILES
# ============================================================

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

audit_data = {
    "method": (
        "SHA-256 exact duplicate grouping plus manually reviewed "
        "Apple pHash distance-0 pair grouping"
    ),
    "seed": SEED,
    "total_images": len(all_keys),
    "classes": len(class_names),
    "reviewed_apple_distance_0_pairs_added": approved_pair_count,
    "non_apple_distance_0_pairs_excluded": skipped_non_apple,
    "multi_image_groups": group_audit,
    "split_counts": {
        "train": len(train_paths),
        "val": len(val_paths),
        "test": len(test_paths),
    },
    "cross_split_group_check": "PASS",
}

with AUDIT_FILE.open("w", encoding="utf-8") as file:
    json.dump(audit_data, file, indent=2)


# ============================================================
# 8. PRINT SUMMARY
# ============================================================

total_images = len(all_keys)

print("\n" + "=" * 60)
print("VERIFIED DATASET SPLIT SUMMARY")
print("=" * 60)

for name, paths in [
    ("Training", train_paths),
    ("Validation", val_paths),
    ("Testing", test_paths),
]:
    print(
        f"{name:12}: {len(paths):6} images "
        f"({len(paths) / total_images * 100:.2f}%)"
    )

print("\nClasses in each split:", len(class_names))
print("SHA-256 and reviewed Apple groups crossing splits: 0")
print("All images assigned exactly once: PASS")
print("Saved split:", OUTPUT_FILE.resolve())
print("Saved audit:", AUDIT_FILE.resolve())
print("\nExisting dataset_splits.json and dataset_splits_grouped.json")
print("were not modified.")
print("Existing model checkpoints and results were not modified.")
