import os
import xml.etree.ElementTree as ET

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")

OUTPUT_FOLDER = os.path.join(BASE_DIR, "dataset", "yolo", "labels")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# YOLO class mapping
CLASS_MAPPING = {

    "Crack": 0,

    "Spalling": 1,

    "Corrosion/Exposed rebar": 2,

    "Leaching": 3,

    "Debris": 4,

    "Other damage/mechanism": 5,

    "Non structural damage": 6

}

converted = 0

skipped = 0

# Convert bounding box to YOLO format
def convert_bbox(width, height, xmin, ymin, xmax, ymax):

    x_center = ((xmin + xmax) / 2) / width

    y_center = ((ymin + ymax) / 2) / height

    box_width = (xmax - xmin) / width

    box_height = (ymax - ymin) / height

    return x_center, y_center, box_width, box_height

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

    width = int(root.find("size/width").text)

    height = int(root.find("size/height").text)

    output_name = os.path.splitext(xml_file)[0] + ".txt"

    output_path = os.path.join(
        OUTPUT_FOLDER,
        output_name
    )

    yolo_labels = []

    for obj in root.findall("object"):

        damage_type = obj.find("name").text.strip()

        if damage_type not in CLASS_MAPPING:

            skipped += 1

            continue

        class_id = CLASS_MAPPING[damage_type]

        bbox = obj.find("bndbox")

        xmin = float(bbox.find("xmin").text)

        ymin = float(bbox.find("ymin").text)

        xmax = float(bbox.find("xmax").text)

        ymax = float(bbox.find("ymax").text)

        x_center, y_center, box_width, box_height = convert_bbox(

            width,

            height,

            xmin,

            ymin,

            xmax,

            ymax

        )

        yolo_labels.append(

            f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"

        )

    with open(output_path, "w") as file:

        file.write("\n".join(yolo_labels))

    converted += 1

# Create empty labels for no-damage images
no_damage_folder = os.path.join(
    RAW_FOLDER,
    "no_damage",
    "annotations"
)

xml_files = [
    file for file in os.listdir(no_damage_folder)
    if file.endswith(".xml")
]

for xml_file in xml_files:

    output_name = os.path.splitext(xml_file)[0] + ".txt"

    output_path = os.path.join(
        OUTPUT_FOLDER,
        output_name
    )

    open(output_path, "w").close()

# Display summary
print("\nYOLO Labels Generated Successfully")

print(f"Damage Labels     : {converted}")

print(f"No Damage Labels  : {len(xml_files)}")

print(f"Skipped Objects   : {skipped}")

print(f"Saved At          : {OUTPUT_FOLDER}")