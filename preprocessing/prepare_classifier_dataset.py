import os
import shutil
import random
from sklearn.model_selection import train_test_split

random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_dataset"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier"
)

TRAIN_FOLDER = os.path.join(OUTPUT_FOLDER, "train")
VAL_FOLDER = os.path.join(OUTPUT_FOLDER, "validation")
TEST_FOLDER = os.path.join(OUTPUT_FOLDER, "test")

os.makedirs(TRAIN_FOLDER, exist_ok=True)
os.makedirs(VAL_FOLDER, exist_ok=True)
os.makedirs(TEST_FOLDER, exist_ok=True)

total_train = 0
total_val = 0
total_test = 0

classes = [
    folder for folder in os.listdir(INPUT_FOLDER)
    if os.path.isdir(os.path.join(INPUT_FOLDER, folder))
]

for class_name in classes:

    source = os.path.join(INPUT_FOLDER, class_name)

    images = [
        image for image in os.listdir(source)
        if image.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    train_images, temp_images = train_test_split(
        images,
        test_size=0.30,
        random_state=42,
        shuffle=True
    )

    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=42,
        shuffle=True
    )

    train_class = os.path.join(TRAIN_FOLDER, class_name)
    val_class = os.path.join(VAL_FOLDER, class_name)
    test_class = os.path.join(TEST_FOLDER, class_name)

    os.makedirs(train_class, exist_ok=True)
    os.makedirs(val_class, exist_ok=True)
    os.makedirs(test_class, exist_ok=True)

    for image in train_images:

        shutil.copy2(
            os.path.join(source, image),
            os.path.join(train_class, image)
        )

    for image in val_images:

        shutil.copy2(
            os.path.join(source, image),
            os.path.join(val_class, image)
        )

    for image in test_images:

        shutil.copy2(
            os.path.join(source, image),
            os.path.join(test_class, image)
        )

    total_train += len(train_images)
    total_val += len(val_images)
    total_test += len(test_images)

print("\n===================================")
print("Dataset Split Completed")
print("===================================")

print(f"Classes          : {len(classes)}")
print(f"Training Images  : {total_train}")
print(f"Validation Images: {total_val}")
print(f"Testing Images   : {total_test}")

print(f"\nSaved At : {OUTPUT_FOLDER}")