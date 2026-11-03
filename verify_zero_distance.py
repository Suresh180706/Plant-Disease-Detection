
import csv
from pathlib import Path
from PIL import Image, ImageChops, ImageStat

CSV_FILE = Path("similarity_check/similar_image_matches.csv")
OUTPUT_FILE = Path("similarity_check/zero_distance_verification.csv")

results = []

with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if int(row["hamming_distance"]) != 0:
            continue

        path1 = Path(row["image_1"])
        path2 = Path(row["image_2"])

        try:
            with Image.open(path1) as im1, Image.open(path2) as im2:
                im1 = im1.convert("RGB")
                im2 = im2.convert("RGB")

                same_dimensions = im1.size == im2.size

                if same_dimensions:
                    pixel_identical = ImageChops.difference(
                        im1, im2
                    ).getbbox() is None
                else:
                    pixel_identical = False

                # Compare after resizing to a common size
                common_size = (256, 256)
                resized1 = im1.resize(common_size)
                resized2 = im2.resize(common_size)

                difference = ImageChops.difference(
                    resized1, resized2
                )
                mean_difference = sum(
                    ImageStat.Stat(difference).mean
                ) / 3

                results.append({
                    "image_1": str(path1),
                    "image_2": str(path2),
                    "split_1": row["split_1"],
                    "split_2": row["split_2"],
                    "class": row["class_1"],
                    "same_dimensions": same_dimensions,
                    "pixel_identical": pixel_identical,
                    "mean_pixel_difference": round(
                        mean_difference, 4
                    )
                })

        except Exception as error:
            print(f"Could not compare {path1} and {path2}: {error}")

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    if results:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

print("\nVerification completed!")
print("Pairs checked:", len(results))
print("Pixel-identical pairs:", sum(
    r["pixel_identical"] for r in results
))
print("Results saved to:", OUTPUT_FILE)
