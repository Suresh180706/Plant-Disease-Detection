import json
import hashlib
from pathlib import Path
from collections import defaultdict

SPLIT_FILE = Path("dataset_splits.json")

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        "dataset_splits.json was not found."
    )

with SPLIT_FILE.open("r", encoding="utf-8") as f:
    data = json.load(f)

split_names = ["train", "val", "test"]

# Check that each image path occurs in only one split.
path_to_splits = defaultdict(set)

for split in split_names:
    paths = data[f"{split}_paths"]

    for path in paths:
        path_to_splits[str(Path(path).resolve())].add(split)

overlapping_paths = {
    path: splits
    for path, splits in path_to_splits.items()
    if len(splits) > 1
}

print("=" * 60)
print("DATASET SPLIT DIAGNOSTICS")
print("=" * 60)

for split in split_names:
    print(
        f"{split}: "
        f"{len(data[f'{split}_paths'])} images"
    )

print("\nImages assigned to multiple splits:", len(overlapping_paths))

# Hash file contents to identify byte-identical files.
hash_to_paths = defaultdict(list)

for split in split_names:
    for path_string in data[f"{split}_paths"]:
        path = Path(path_string)

        if not path.is_file():
            print("Missing image:", path)
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_to_paths[digest].append((split, str(path)))

duplicate_groups = [
    entries
    for entries in hash_to_paths.values()
    if len(entries) > 1
]

cross_split_duplicates = [
    entries
    for entries in duplicate_groups
    if len({split for split, _ in entries}) > 1
]

print("\nByte-identical duplicate groups:", len(duplicate_groups))
print("Duplicate groups spanning splits:", len(cross_split_duplicates))

for entries in cross_split_duplicates[:10]:
    print("\nDuplicate group:")
    for split, path in entries:
        print(f"  {split}: {path}")

print("\nDiagnostic complete.")
print("No files or split assignments were changed.")