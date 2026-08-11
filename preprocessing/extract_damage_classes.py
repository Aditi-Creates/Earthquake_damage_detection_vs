import os
import xml.etree.ElementTree as ET
import pandas as pd
from collections import Counter

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")
METADATA_FOLDER = os.path.join(BASE_DIR, "dataset", "metadata")

os.makedirs(METADATA_FOLDER, exist_ok=True)

OUTPUT_CSV = os.path.join(METADATA_FOLDER, "damage_classes.csv")

# Store damage types
damage_counter = Counter()

# Process XML files
for dataset_class in ["damage", "no_damage"]:

    annotation_folder = os.path.join(
        RAW_FOLDER,
        dataset_class,
        "annotations"
    )

    if not os.path.exists(annotation_folder):
        print(f"Folder not found: {annotation_folder}")
        continue

    xml_files = [
        file for file in os.listdir(annotation_folder)
        if file.endswith(".xml")
    ]

    print(f"Processing {len(xml_files)} XML files from '{dataset_class}'")

    for xml_file in xml_files:

        xml_path = os.path.join(annotation_folder, xml_file)

        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall("object"):

            damage_type = obj.find("name").text.strip()

            damage_counter[damage_type] += 1

# Convert to dataframe
df = pd.DataFrame(
    damage_counter.items(),
    columns=[
        "Damage Type",
        "Total Objects"
    ]
)

# Sort by frequency
df = df.sort_values(
    by="Total Objects",
    ascending=False
)

# Save CSV
df.to_csv(
    OUTPUT_CSV,
    index=False
)

# Display summary
print("\nDamage Classes Summary\n")

print(df.to_string(index=False))

print(f"\nTotal Damage Classes : {len(df)}")

print(f"CSV Saved At : {OUTPUT_CSV}")