import os

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

train_path = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_clahe",
    "train"
)

print("\nTraining Images Per Class\n")

for cls in sorted(os.listdir(train_path)):

    folder = os.path.join(train_path, cls)

    if os.path.isdir(folder):

        count = len([

            f for f in os.listdir(folder)

            if f.lower().endswith((".jpg", ".jpeg", ".png"))

        ])

        print(f"{cls:30s} : {count}")