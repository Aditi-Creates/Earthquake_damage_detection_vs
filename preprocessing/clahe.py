import os
import cv2

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Input dataset (train, validation, test)
INPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier"
)

# Output dataset after CLAHE
OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_clahe"
)

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Create CLAHE object
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# Counter for processed images
count = 0

# Process train, validation and test folders
for split in ["train", "validation", "test"]:

    split_input = os.path.join(INPUT_FOLDER, split)

    split_output = os.path.join(OUTPUT_FOLDER, split)

    os.makedirs(split_output, exist_ok=True)

    # Read all damage classes
    classes = [
        folder
        for folder in os.listdir(split_input)
        if os.path.isdir(os.path.join(split_input, folder))
    ]

    # Process every class
    for class_name in classes:

        input_class = os.path.join(
            split_input,
            class_name
        )

        output_class = os.path.join(
            split_output,
            class_name
        )

        os.makedirs(output_class, exist_ok=True)

        # Read images
        images = [
            image
            for image in os.listdir(input_class)
            if image.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        # Process every image
        for image_name in images:

            image_path = os.path.join(
                input_class,
                image_name
            )

            image = cv2.imread(image_path)

            if image is None:
                continue

            # Convert image from BGR to LAB
            lab = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2LAB
            )

            # Split LAB channels
            l, a, b = cv2.split(lab)

            # Apply CLAHE on Lightness channel
            l = clahe.apply(l)

            # Merge channels
            lab = cv2.merge((l, a, b))

            # Convert back to BGR
            result = cv2.cvtColor(
                lab,
                cv2.COLOR_LAB2BGR
            )

            # Save processed image
            save_path = os.path.join(
                output_class,
                image_name
            )

            cv2.imwrite(
                save_path,
                result
            )

            count += 1

# Display summary
print("\n====================================")
print("CLAHE Preprocessing Completed")
print("====================================")
print(f"Processed Images : {count}")
print(f"Saved At : {OUTPUT_FOLDER}")