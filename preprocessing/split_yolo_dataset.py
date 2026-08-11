import os
import shutil
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FOLDER = os.path.join(BASE_DIR, "dataset", "raw")

LABEL_FOLDER = os.path.join(BASE_DIR, "dataset", "yolo", "labels")

YOLO_FOLDER = os.path.join(BASE_DIR, "dataset", "yolo")

IMAGE_OUTPUT = os.path.join(YOLO_FOLDER, "images")

LABEL_OUTPUT = os.path.join(YOLO_FOLDER, "labels")

# Create output folders
for folder in ["train", "validation", "test"]:

    os.makedirs(os.path.join(IMAGE_OUTPUT, folder), exist_ok=True)

    os.makedirs(os.path.join(LABEL_OUTPUT, folder), exist_ok=True)

# Store all image names
image_list = []

# Read damage images
damage_folder = os.path.join(
    RAW_FOLDER,
    "damage",
    "images"
)

for file in os.listdir(damage_folder):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        image_list.append(
            (
                os.path.join(damage_folder, file),
                os.path.join(
                    LABEL_FOLDER,
                    os.path.splitext(file)[0] + ".txt"
                )
            )
        )

# Read no-damage images
no_damage_folder = os.path.join(
    RAW_FOLDER,
    "no_damage",
    "images"
)

for file in os.listdir(no_damage_folder):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        image_list.append(
            (
                os.path.join(no_damage_folder, file),
                os.path.join(
                    LABEL_FOLDER,
                    os.path.splitext(file)[0] + ".txt"
                )
            )
        )

print(f"Total Images Found : {len(image_list)}")

# Split dataset
train_data, temp_data = train_test_split(

    image_list,

    test_size=0.30,

    random_state=42,

    shuffle=True

)

validation_data, test_data = train_test_split(

    temp_data,

    test_size=0.50,

    random_state=42,

    shuffle=True

)

# Copy files
def copy_dataset(dataset, split_name):

    for image_path, label_path in dataset:

        shutil.copy2(

            image_path,

            os.path.join(

                IMAGE_OUTPUT,

                split_name,

                os.path.basename(image_path)

            )

        )

        shutil.copy2(

            label_path,

            os.path.join(

                LABEL_OUTPUT,

                split_name,

                os.path.basename(label_path)

            )

        )

# Copy train
copy_dataset(train_data, "train")

# Copy validation
copy_dataset(validation_data, "validation")

# Copy test
copy_dataset(test_data, "test")

# Display summary
print("\nYOLO Dataset Split Completed")

print(f"Training Images   : {len(train_data)}")

print(f"Validation Images : {len(validation_data)}")

print(f"Testing Images    : {len(test_data)}")

print(f"Dataset Saved At  : {YOLO_FOLDER}")