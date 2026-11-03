import json
from pathlib import Path
from collections import defaultdict

import imagehash
from PIL import Image


# =========================================================
# CONFIGURATION
# =========================================================

SPLIT_FILE = Path("dataset_splits_grouped.json")
OUTPUT_DIR = Path("similarity_check")
OUTPUT_DIR.mkdir(exist_ok=True)

# Lower threshold = stricter similarity.
# Start with 6; review the matches visually before drawing conclusions.
HAMMING_THRESHOLD = 6

SPLITS = ("train", "val", "test")


# =========================================================
# PERCEPTUAL HASHING
# =========================================================

def calculate_hash(image_path):
    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            return imagehash.phash(image, hash_size=8)
    except Exception as exc:
        print(f"Could not read: {image_path} ({exc})")
        return None


def hamming_distance(hash_a, hash_b):
    """Count differing bits between two perceptual hashes."""
    return hash_a - hash_b


# =========================================================
# LOAD SPLIT FILE
# =========================================================

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"{SPLIT_FILE} not found. "
        "Run prepare_grouped_dataset.py first."
    )

with SPLIT_FILE.open("r", encoding="utf-8") as file:
    split_data = json.load(file)

records = []

for split_name in SPLITS:
    paths = split_data[f"{split_name}_paths"]
    labels = split_data[f"{split_name}_labels"]

    for path, label in zip(paths, labels):
        records.append({
            "path": str(path),
            "label": int(label),
            "class_name": split_data["class_names"][int(label)],
            "split": split_name,
        })

print("=" * 65)
print("VISUALLY SIMILAR IMAGE CHECK")
print("=" * 65)
print("Images to inspect:", len(records))
print("Perceptual hash threshold:", HAMMING_THRESHOLD)
print("Calculating hashes...")


# =========================================================
# HASH ALL IMAGES
# =========================================================

for index, record in enumerate(records, start=1):
    record["hash"] = calculate_hash(record["path"])

    if index % 5000 == 0:
        print(f"Processed {index}/{len(records)} images")

records = [record for record in records if record["hash"] is not None]

print("Successfully hashed:", len(records))


# =========================================================
# FIND CROSS-SPLIT MATCHES
# =========================================================

# A bucket-based search keeps the work manageable.
# Each 64-bit pHash is split into four 16-bit pieces.
# If two hashes differ in at most 6 bits, at least one piece
# must match exactly. We use this property to generate candidates.

buckets = defaultdict(list)

for record_index, record in enumerate(records):
    value = int(str(record["hash"]), 16)

    for part in range(4):
        piece = (value >> (part * 16)) & 0xFFFF
        buckets[(part, piece)].append(record_index)

print("Searching for similar images across splits...")

matches = set()

for i, record in enumerate(records):
    value = int(str(record["hash"]), 16)
    candidates = set()

    for part in range(4):
        piece = (value >> (part * 16)) & 0xFFFF
        candidates.update(buckets[(part, piece)])

    for j in candidates:
        if j <= i:
            continue

        other = records[j]

        # Only interested in images in different splits.
        if record["split"] == other["split"]:
            continue

        # Different classes can also indicate a dataset issue.
        distance = hamming_distance(record["hash"], other["hash"])

        if distance <= HAMMING_THRESHOLD:
            matches.add((
                i,
                j,
                distance
            ))


# =========================================================
# SAVE RESULTS
# =========================================================

csv_path = OUTPUT_DIR / "similar_image_matches.csv"

import csv

with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)

    writer.writerow([
        "image_1",
        "split_1",
        "class_1",
        "image_2",
        "split_2",
        "class_2",
        "hamming_distance",
    ])

    for i, j, distance in sorted(matches, key=lambda item: item[2]):
        first = records[i]
        second = records[j]

        writer.writerow([
            first["path"],
            first["split"],
            first["class_name"],
            second["path"],
            second["split"],
            second["class_name"],
            distance,
        ])


# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("SIMILARITY CHECK COMPLETED")
print("=" * 65)
print("Cross-split similar image pairs:", len(matches))
print("Results saved to:", csv_path)

if matches:
    print("\nFirst 20 candidate matches:")

    for i, j, distance in sorted(matches, key=lambda item: item[2])[:20]:
        first = records[i]
        second = records[j]

        print(f"\nHamming distance: {distance}")
        print(f"  {first['split']} | {first['class_name']}")
        print(f"  {first['path']}")
        print(f"  {second['split']} | {second['class_name']}")
        print(f"  {second['path']}")

    print(
        "\nIMPORTANT: These are candidate matches, not confirmed leakage. "
        "Open the images and compare them visually."
    )
else:
    print(
        "No cross-split pairs were found at this threshold. "
        "This does not prove that no visually similar images exist."
    )