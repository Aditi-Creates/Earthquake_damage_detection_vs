import os
import xml.etree.ElementTree as ET
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")
METADATA_FOLDER = os.path.join(BASE_DIR, "dataset", "metadata")

os.makedirs(METADATA_FOLDER, exist_ok=True)

OUTPUT_CSV = os.path.join(METADATA_FOLDER, "annotations.csv")

# Store annotation records
records = []

# Read XML files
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

        filename = root.findtext("filename", "")
        damage_presence = root.findtext("damagePresence", "")
        structure_type = root.findtext("structureType", "")

        width = int(root.find("size/width").text)
        height = int(root.find("size/height").text)

        # Process damage images
        if dataset_class == "damage":

            for obj in root.findall("object"):

                element = obj.attrib.get("element", "")

                name = obj.find("name")

                damage_type = name.text.strip()

                damage_category = name.attrib.get("damage", "")

                bbox = obj.find("bndbox")

                xmin = int(bbox.find("xmin").text)
                ymin = int(bbox.find("ymin").text)
                xmax = int(bbox.find("xmax").text)
                ymax = int(bbox.find("ymax").text)

                records.append({

                    "filename": filename,
                    "dataset_class": dataset_class,
                    "damage_presence": damage_presence,
                    "structure_type": structure_type,
                    "element": element,
                    "damage_type": damage_type,
                    "damage_category": damage_category,
                    "image_width": width,
                    "image_height": height,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax

                })

        # Process no-damage images
        else:

            records.append({

                "filename": filename,
                "dataset_class": dataset_class,
                "damage_presence": damage_presence,
                "structure_type": structure_type,
                "element": "None",
                "damage_type": "None",
                "damage_category": "None",
                "image_width": width,
                "image_height": height,
                "xmin": 0,
                "ymin": 0,
                "xmax": width,
                "ymax": height

            })

# Convert records to DataFrame
df = pd.DataFrame(records)

# Save CSV
df.to_csv(
    OUTPUT_CSV,
    index=False
)

# Display summary
print("\nXML Parsing Completed Successfully")

print(f"Total Records : {len(df)}")

print(f"CSV Saved At  : {OUTPUT_CSV}")

print("\nDamage Images     :", len(df[df["dataset_class"] == "damage"]))

print("No Damage Images  :", len(df[df["dataset_class"] == "no_damage"]))

print("Damage Types Found:", df[df["damage_type"] != "None"]["damage_type"].nunique())