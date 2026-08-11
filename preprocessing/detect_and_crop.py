import os
import pandas as pd
from PIL import Image

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSV_FILE = os.path.join(BASE_DIR, "dataset", "metadata", "annotations.csv")
RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "dataset", "processed", "cropped")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

damage_folder = os.path.join(OUTPUT_FOLDER, "damage")
no_damage_folder = os.path.join(OUTPUT_FOLDER, "no_damage")

os.makedirs(damage_folder, exist_ok=True)
os.makedirs(no_damage_folder, exist_ok=True)

# Read annotation CSV
df = pd.read_csv(CSV_FILE)

count = 0
skipped = 0

# Crop images
for _, row in df.iterrows():

    image_path = os.path.join(RAW_FOLDER, row["filename"])

    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        skipped += 1
        continue

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Cannot open image: {image_path}")
        print(e)
        skipped += 1
        continue

    width, height = image.size

    xmin = max(0, int(row["xmin"]))
    ymin = max(0, int(row["ymin"]))
    xmax = min(width, int(row["xmax"]))
    ymax = min(height, int(row["ymax"]))

    if xmin >= xmax or ymin >= ymax:
        skipped += 1
        continue

    cropped_image = image.crop((xmin, ymin, xmax, ymax))

    if row["dataset_class"] == "damage":
        save_folder = damage_folder
    else:
        save_folder = no_damage_folder

    filename = f"{count:06d}.jpg"

    save_path = os.path.join(save_folder, filename)

    cropped_image.save(save_path)

    count += 1

# Display summary
print("\n========================================")
print("Cropping Completed Successfully")
print("========================================")
print(f"Total Cropped Images : {count}")
print(f"Skipped Images       : {skipped}")
print(f"Saved At             : {OUTPUT_FOLDER}")