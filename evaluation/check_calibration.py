"""
Confidence Calibration Check for EfficientNetB0 Classifier
=============================================================
Computes Expected Calibration Error (ECE) and generates a reliability
diagram, showing whether the classifier's confidence scores are
trustworthy (e.g. does "80% confident" actually correspond to being
correct ~80% of the time).

Run this from the project root:
    python evaluation/check_calibration.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =====================================================
# EDIT THESE THREE PATHS to match your actual best model run
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "efficientnetb0_reports",
    "2026-07-08_08-37-13",   # <-- change to your actual best EfficientNetB0 run folder
    "efficientnetb0_best.keras"
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_dataset"     # <-- the imbalanced dataset used for your reported results
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "calibration_check")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_BINS = 10  # standard choice for ECE binning

# =====================================================
# Load model (compile=False avoids the custom focal-loss deserialization issue)
# =====================================================

print("Loading model...")
model = load_model(MODEL_PATH, compile=False)
print("Model loaded.")

# =====================================================
# Load validation data (same 20% split used during training)
# =====================================================

from tensorflow.keras.applications.efficientnet import preprocess_input

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print(f"Validation images: {val_generator.samples}")

# =====================================================
# Run predictions
# =====================================================

print("Running predictions...")
predictions = model.predict(val_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
confidences = np.max(predictions, axis=1)
true_classes = val_generator.classes

correct = (predicted_classes == true_classes).astype(int)

# =====================================================
# Compute Expected Calibration Error (ECE)
# =====================================================

bin_boundaries = np.linspace(0, 1, NUM_BINS + 1)
bin_lowers = bin_boundaries[:-1]
bin_uppers = bin_boundaries[1:]

ece = 0.0
bin_accuracies = []
bin_confidences = []
bin_counts = []

for lower, upper in zip(bin_lowers, bin_uppers):
    in_bin = (confidences > lower) & (confidences <= upper)
    prop_in_bin = np.mean(in_bin)

    if prop_in_bin > 0:
        accuracy_in_bin = np.mean(correct[in_bin])
        avg_confidence_in_bin = np.mean(confidences[in_bin])
        ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        bin_accuracies.append(accuracy_in_bin)
        bin_confidences.append(avg_confidence_in_bin)
        bin_counts.append(np.sum(in_bin))
    else:
        bin_accuracies.append(0)
        bin_confidences.append((lower + upper) / 2)
        bin_counts.append(0)

overall_accuracy = np.mean(correct)
overall_confidence = np.mean(confidences)

print()
print("=" * 50)
print("CALIBRATION RESULTS")
print("=" * 50)
print(f"Overall Accuracy         : {overall_accuracy*100:.2f}%")
print(f"Overall Mean Confidence  : {overall_confidence*100:.2f}%")
print(f"Expected Calibration Error (ECE) : {ece:.4f}")
print()
if ece < 0.05:
    verdict = "Well-calibrated (ECE < 0.05)"
elif ece < 0.10:
    verdict = "Reasonably calibrated (0.05 <= ECE < 0.10)"
else:
    verdict = "Poorly calibrated (ECE >= 0.10) — calibration would help"
print(f"Verdict: {verdict}")
print("=" * 50)

# =====================================================
# Reliability diagram
# =====================================================

plt.figure(figsize=(7, 7))
bin_centers = (bin_lowers + bin_uppers) / 2

plt.bar(bin_centers, bin_accuracies, width=1/NUM_BINS, edgecolor='black',
        alpha=0.7, label='Model accuracy per bin')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')

plt.xlabel('Confidence')
plt.ylabel('Accuracy')
plt.title(f'Reliability Diagram (ECE = {ece:.4f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()

output_path = os.path.join(OUTPUT_DIR, "reliability_diagram.png")
plt.savefig(output_path, dpi=300)
plt.close()

# =====================================================
# Save text summary
# =====================================================

summary_path = os.path.join(OUTPUT_DIR, "calibration_summary.txt")
with open(summary_path, "w") as f:
    f.write("EfficientNetB0 Calibration Check\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Validation Images        : {val_generator.samples}\n")
    f.write(f"Overall Accuracy         : {overall_accuracy*100:.2f}%\n")
    f.write(f"Overall Mean Confidence  : {overall_confidence*100:.2f}%\n")
    f.write(f"Expected Calibration Error (ECE) : {ece:.4f}\n")
    f.write(f"Verdict: {verdict}\n\n")
    f.write("Per-bin breakdown:\n")
    f.write(f"{'Confidence Range':<20}{'Avg Confidence':<18}{'Accuracy':<12}{'Count':<8}\n")
    for i in range(NUM_BINS):
        f.write(f"{bin_lowers[i]:.1f}-{bin_uppers[i]:.1f}{'':<12}"
                 f"{bin_confidences[i]*100:.2f}%{'':<10}"
                 f"{bin_accuracies[i]*100:.2f}%{'':<6}"
                 f"{bin_counts[i]}\n")

print()
print(f"Reliability diagram saved to: {output_path}")
print(f"Summary saved to: {summary_path}")