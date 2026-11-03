
import csv
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CSV_FILE = Path("similarity_check/similar_image_matches.csv")
OUTPUT_DIR = Path("similarity_check/inspection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_PAIRS_PER_SHEET = 20
THUMBNAIL_SIZE = (180, 180)

# --------------------------------------------------
# LOAD MATCHES
# --------------------------------------------------

if not CSV_FILE.exists():
    raise FileNotFoundError(f"File not found: {CSV_FILE}")

with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as file:
    matches = list(csv.DictReader(file))

print("=" * 65)
print("SIMILAR IMAGE PAIR ANALYSIS")
print("=" * 65)

print("Total candidate pairs:", len(matches))

# --------------------------------------------------
# SUMMARY BY HAMMING DISTANCE
# --------------------------------------------------

distance_counts = Counter(
    int(row["hamming_distance"]) for row in matches
)

print("\nPairs by Hamming distance:")

for distance in sorted(distance_counts):
    print(f"Distance {distance}: {distance_counts[distance]} pairs")

# --------------------------------------------------
# SUMMARY BY SPLIT COMBINATION
# --------------------------------------------------

split_counts = Counter()

for row in matches:
    splits = sorted([row["split_1"], row["split_2"]])
    split_counts[" - ".join(splits)] += 1

print("\nPairs by split combination:")

for combination, count in split_counts.most_common():
    print(f"{combination}: {count}")

# --------------------------------------------------
# SAME-CLASS VS DIFFERENT-CLASS MATCHES
# --------------------------------------------------

same_class = 0
different_class = 0

for row in matches:
    if row["class_1"] == row["class_2"]:
        same_class += 1
    else:
        different_class += 1

print("\nClass comparison:")
print("Same class:", same_class)
print("Different classes:", different_class)

# --------------------------------------------------
# GENERATE VISUAL COMPARISON SHEETS
# --------------------------------------------------

def make_contact_sheet(rows, sheet_name):

    rows = rows[:MAX_PAIRS_PER_SHEET]

    if not rows:
        print(f"No pairs found for {sheet_name}")
        return

    tile_width = 600
    tile_height = 245

    sheet = Image.new(
        "RGB",
        (tile_width, tile_height * len(rows)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, row in enumerate(rows):

        y = index * tile_height

        image1_path = Path(row["image_1"])
        image2_path = Path(row["image_2"])

        try:
            with Image.open(image1_path) as im1:
                image1 = im1.convert("RGB")
                image1.thumbnail(THUMBNAIL_SIZE)

            with Image.open(image2_path) as im2:
                image2 = im2.convert("RGB")
                image2.thumbnail(THUMBNAIL_SIZE)

        except Exception as exc:
            draw.text(
                (10, y + 10),
                f"Could not open pair: {exc}",
                fill="red"
            )
            continue

        # Place the two images side by side.
        sheet.paste(image1, (10, y + 35))
        sheet.paste(image2, (215, y + 35))

        distance = row["hamming_distance"]

        draw.text(
            (10, y + 8),
            f"Pair {index + 1} | Hamming distance: {distance}",
            fill="black"
        )

        draw.text(
            (410, y + 40),
            f"Split 1: {row['split_1']}",
            fill="black"
        )

        draw.text(
            (410, y + 65),
            f"Class 1: {row['class_1'][:25]}",
            fill="black"
        )

        draw.text(
            (410, y + 105),
            f"Split 2: {row['split_2']}",
            fill="black"
        )

        draw.text(
            (410, y + 130),
            f"Class 2: {row['class_2'][:25]}",
            fill="black"
        )

        draw.text(
            (410, y + 175),
            "Same class" if row["class_1"] == row["class_2"]
            else "DIFFERENT CLASSES",
            fill="blue" if row["class_1"] == row["class_2"]
            else "red"
        )

        draw.line(
            (0, y + tile_height - 2, tile_width, y + tile_height - 2),
            fill="gray",
            width=1
        )

    output_path = OUTPUT_DIR / f"{sheet_name}.jpg"

    sheet.save(output_path, quality=90)

    print("Saved:", output_path)


# --------------------------------------------------
# CREATE DISTANCE GROUPS
# --------------------------------------------------

groups = {
    "distance_0": [],
    "distance_1_2": [],
    "distance_3_4": [],
    "distance_5_6": [],
}

for row in matches:

    distance = int(row["hamming_distance"])

    if distance == 0:
        groups["distance_0"].append(row)

    elif distance <= 2:
        groups["distance_1_2"].append(row)

    elif distance <= 4:
        groups["distance_3_4"].append(row)

    elif distance <= 6:
        groups["distance_5_6"].append(row)


print("\nGenerating visual comparison sheets...")

for name, rows in groups.items():

    print(f"\n{name}: {len(rows)} pairs")

    make_contact_sheet(rows, name)


print("\n" + "=" * 65)
print("INSPECTION FILES GENERATED")
print("=" * 65)

print("Output folder:", OUTPUT_DIR)
print("Open the generated JPG files to compare image pairs.")
