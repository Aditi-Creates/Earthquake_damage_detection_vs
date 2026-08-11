import os
import random
import cv2

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==========================================
# Project Directory
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TRAIN_PATH = os.path.join(

    BASE_DIR,

    "dataset",

    "classifier_clahe",

    "train"

)

# ==========================================
# Target Images Per Class
# ==========================================

TARGET_IMAGES = 2000

# ==========================================
# Data Augmentation
# ==========================================

datagen = ImageDataGenerator(

    rotation_range=30,

    width_shift_range=0.20,

    height_shift_range=0.20,

    zoom_range=0.20,

    shear_range=0.20,

    horizontal_flip=True,

    brightness_range=[0.7,1.3],

    fill_mode="nearest"

)

# ==========================================
# Process Each Class
# ==========================================

for class_name in sorted(os.listdir(TRAIN_PATH)):

    class_folder = os.path.join(

        TRAIN_PATH,

        class_name

    )

    if not os.path.isdir(class_folder):

        continue

    image_files = [

        f

        for f in os.listdir(class_folder)

        if f.lower().endswith(

            (".jpg",".jpeg",".png")

        )

    ]

    current_count = len(image_files)

    print(f"\n{class_name}")

    print(f"Current Images : {current_count}")

    if current_count >= TARGET_IMAGES:

        print("Already Balanced")

        continue

    images_needed = TARGET_IMAGES - current_count

    print(f"Generating {images_needed} Images")

    generated = 0

    while generated < images_needed:

        image_name = random.choice(image_files)

        image_path = os.path.join(

            class_folder,

            image_name

        )

        image = cv2.imread(image_path)

        if image is None:

            continue

        image = cv2.cvtColor(

            image,

            cv2.COLOR_BGR2RGB

        )

        image = image.reshape(

            (1,) + image.shape

        )

        for batch in datagen.flow(

            image,

            batch_size=1

        ):

            save_name = f"aug_{generated}.jpg"

            save_path = os.path.join(

                class_folder,

                save_name

            )

            aug = batch[0].astype("uint8")

            aug = cv2.cvtColor(

                aug,

                cv2.COLOR_RGB2BGR

            )

            cv2.imwrite(

                save_path,

                aug

            )

            generated += 1

            break

    print("Completed")

print("\nDataset Balancing Finished Successfully")