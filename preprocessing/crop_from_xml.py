import os
import cv2
import xml.etree.ElementTree as ET

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_dataset"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

count = 0

# Process damage annotations
annotation_folder = os.path.join(
    RAW_FOLDER,
    "damage",
    "annotations"
)

xml_files = [
    file for file in os.listdir(annotation_folder)
    if file.endswith(".xml")
]

print(f"Processing {len(xml_files)} XML files")

for xml_file in xml_files:

    xml_path = os.path.join(annotation_folder, xml_file)

    tree = ET.parse(xml_path)

    root = tree.getroot()

    filename = root.findtext("filename")

    image_path = os.path.join(
        RAW_FOLDER,
        filename
    )

    image = cv2.imread(image_path)

    if image is None:
        print(f"Image not found : {filename}")
        continue

    for obj in root.findall("object"):

        damage_type = obj.find("name").text.strip()

        bbox = obj.find("bndbox")

        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))

        crop = image[ymin:ymax, xmin:xmax]

        if crop.size == 0:
            continue

        class_folder = os.path.join(
            OUTPUT_FOLDER,
            damage_type.replace("/", "_")
        )

        os.makedirs(class_folder, exist_ok=True)

        save_name = f"{count:06d}.jpg"

        save_path = os.path.join(
            class_folder,
            save_name
        )

        cv2.imwrite(save_path, crop)

        count += 1

print("\nCropping Completed Successfully")

print(f"Total Cropped Images : {count}")

print(f"Saved At : {OUTPUT_FOLDER}")