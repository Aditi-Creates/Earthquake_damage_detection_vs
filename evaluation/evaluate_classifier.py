import os
import sys
import numpy as np

# =====================================================
# Project Directory
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(BASE_DIR)

# =====================================================
# TensorFlow
# =====================================================

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =====================================================
# Sklearn
# =====================================================

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# =====================================================
# Plotting
# =====================================================

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# Dataset Path
# =====================================================

TEST_PATH = os.path.join(

    BASE_DIR,

    "dataset",

    "classifier_clahe",

    "test"

)

# =====================================================
# Model Path
# =====================================================

MODEL_PATH = os.path.join(

    BASE_DIR,

    "saved_models",

    "mobilenetv2_best.keras"

)

# =====================================================
# Load Model
# =====================================================

print("\nLoading MobileNetV2 Model...\n")

model = load_model(

    MODEL_PATH

)

print("Model Loaded Successfully")

# =====================================================
# Test Generator
# =====================================================

test_generator = ImageDataGenerator(

    rescale=1.0 / 255

)

# =====================================================
# Load Test Dataset
# =====================================================

test_data = test_generator.flow_from_directory(

    TEST_PATH,

    target_size=(224,224),

    batch_size=32,

    class_mode="categorical",

    shuffle=False

)

print("\n========================================")
print("Classes Found")
print("========================================")

print(test_data.class_indices)

# =====================================================
# Predict Test Images
# =====================================================

print("\nPredicting Test Images...\n")

predictions = model.predict(

    test_data,

    verbose=1

)

# =====================================================
# True Labels
# =====================================================

true_labels = test_data.classes

# =====================================================
# Predicted Labels
# =====================================================

predicted_labels = np.argmax(

    predictions,

    axis=1

)

# =====================================================
# Image Names
# =====================================================

filenames = test_data.filenames

# =====================================================
# Class Names
# =====================================================

class_names = list(

    test_data.class_indices.keys()

)

# =====================================================
# Calculate Accuracy
# =====================================================

accuracy = accuracy_score(

    true_labels,

    predicted_labels

)

print("\n========================================")
print(f"Test Accuracy : {accuracy*100:.2f}%")
print("========================================")

# =====================================================
# Classification Report
# =====================================================

report = classification_report(

    true_labels,

    predicted_labels,

    target_names=class_names

)

print("\n========================================")
print("Classification Report")
print("========================================\n")

print(report)

# =====================================================
# Save Classification Report
# =====================================================

RESULT_FOLDER = os.path.join(

    BASE_DIR,

    "results"

)

os.makedirs(

    RESULT_FOLDER,

    exist_ok=True

)

REPORT_PATH = os.path.join(

    RESULT_FOLDER,

    "classification_report.txt"

)

with open(

    REPORT_PATH,

    "w"

) as file:

    file.write(report)

print("Classification Report Saved Successfully")
# =====================================================
# Wrong Predictions
# =====================================================

print("\n========================================")
print("Wrong Predictions")
print("========================================\n")

wrong_predictions = 0

wrong_prediction_list = []

for i in range(len(true_labels)):

    if true_labels[i] != predicted_labels[i]:

        wrong_predictions += 1

        image_name = filenames[i]

        actual_class = class_names[true_labels[i]]

        predicted_class = class_names[predicted_labels[i]]

        wrong_prediction_list.append(

            (image_name, actual_class, predicted_class)

        )

        print(f"Image          : {image_name}")

        print(f"Actual Class   : {actual_class}")

        print(f"Predicted Class: {predicted_class}")

        print("-"*60)

print(f"\nTotal Wrong Predictions : {wrong_predictions}")

# =====================================================
# Save Wrong Predictions
# =====================================================

WRONG_PATH = os.path.join(

    RESULT_FOLDER,

    "wrong_predictions.txt"

)

with open(

    WRONG_PATH,

    "w"

) as file:

    for image_name, actual_class, predicted_class in wrong_prediction_list:

        file.write(f"Image          : {image_name}\n")

        file.write(f"Actual Class   : {actual_class}\n")

        file.write(f"Predicted Class: {predicted_class}\n")

        file.write("-"*60 + "\n")

print("\nWrong Predictions Saved Successfully")

# =====================================================
# Confusion Matrix
# =====================================================

cm = confusion_matrix(

    true_labels,

    predicted_labels

)

plt.figure(

    figsize=(10,8)

)

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=class_names,

    yticklabels=class_names

)

plt.title(

    "Confusion Matrix"

)

plt.xlabel(

    "Predicted Class"

)

plt.ylabel(

    "True Class"

)

plt.xticks(

    rotation=45,

    ha="right"

)

plt.yticks(

    rotation=0

)

plt.tight_layout()

CONFUSION_PATH = os.path.join(

    RESULT_FOLDER,

    "confusion_matrix.png"

)

plt.savefig(

    CONFUSION_PATH,

    dpi=300

)

plt.show()

print("Confusion Matrix Saved Successfully")

# =====================================================
# Save Accuracy
# =====================================================

ACCURACY_PATH = os.path.join(

    RESULT_FOLDER,

    "accuracy.txt"

)

with open(

    ACCURACY_PATH,

    "w"

) as file:

    file.write(f"Test Accuracy : {accuracy*100:.2f}%")

print("Accuracy Saved Successfully")

# =====================================================
# Class-wise Accuracy
# =====================================================

print("\n========================================")
print("Class-wise Accuracy")
print("========================================")

for i, class_name in enumerate(class_names):

    total = np.sum(true_labels == i)

    correct = np.sum(

        (true_labels == i) & (predicted_labels == i)

    )

    class_accuracy = (correct / total) * 100 if total > 0 else 0

    print(f"{class_name:30s} : {class_accuracy:.2f}%")

# =====================================================
# Final Summary
# =====================================================

print("\n========================================")
print("Evaluation Completed Successfully")
print("========================================")

print(f"Overall Accuracy        : {accuracy*100:.2f}%")

print(f"Wrong Predictions       : {wrong_predictions}")

print(f"Classification Report   : {REPORT_PATH}")

print(f"Wrong Prediction File   : {WRONG_PATH}")

print(f"Confusion Matrix        : {CONFUSION_PATH}")

print(f"Accuracy File           : {ACCURACY_PATH}")