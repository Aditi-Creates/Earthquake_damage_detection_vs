"""
Temperature Scaling Fit
=========================
Learns a single scalar temperature T that corrects the systematic
underconfidence measured earlier (ECE = 0.0592). Uses log(softmax_output)
as a mathematically exact stand-in for pre-softmax logits (this is a
well-known identity: softmax(log(p)/T) == softmax(z/T) for the true
logits z, since log(p) recovers z up to a per-sample additive constant
that cancels exactly inside softmax).

Run from project root:
    python fit_temperature_scaling.py
"""

import os
import json
import numpy as np
from scipy.optimize import minimize_scalar
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# EDIT to match your actual best EfficientNetB0 run
# =====================================================

MODEL_PATH = os.path.join(
    BASE_DIR, "reports", "efficientnetb0_reports",
    "2026-07-08_08-37-13", "efficientnetb0_best.keras"
)
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "classifier_dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "calibration_check")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_BINS = 10

print("Loading model...")
model = load_model(MODEL_PATH, compile=False)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.20)
val_generator = val_datagen.flow_from_directory(
    DATASET_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", subset="validation", shuffle=False
)

print(f"Validation images: {val_generator.samples}")
print("Running predictions...")
probs = model.predict(val_generator, verbose=1)
true_labels = val_generator.classes

# ---- Pseudo-logits via log(p) -- mathematically exact for this purpose ----
eps = 1e-12
pseudo_logits = np.log(probs + eps)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def nll_for_temperature(T):
    scaled = softmax(pseudo_logits / T)
    scaled = np.clip(scaled, eps, 1.0)
    true_class_probs = scaled[np.arange(len(true_labels)), true_labels]
    return -np.mean(np.log(true_class_probs))


def compute_ece(confidences, correct, num_bins=NUM_BINS):
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    for lower, upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > lower) & (confidences <= upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(correct[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(conf_in_bin - acc_in_bin) * prop_in_bin
    return ece


# ---- Baseline (T=1, i.e. uncalibrated) ----
baseline_preds = np.argmax(probs, axis=1)
baseline_conf = np.max(probs, axis=1)
baseline_correct = (baseline_preds == true_labels).astype(int)
baseline_ece = compute_ece(baseline_conf, baseline_correct)

print(f"\nBaseline (T=1.0) -- Accuracy: {np.mean(baseline_correct)*100:.2f}%, "
      f"Mean confidence: {np.mean(baseline_conf)*100:.2f}%, ECE: {baseline_ece:.4f}")

# ---- Fit optimal temperature by minimizing NLL ----
print("\nFitting optimal temperature...")
result = minimize_scalar(nll_for_temperature, bounds=(0.05, 5.0), method="bounded")
optimal_T = result.x
print(f"Optimal temperature: {optimal_T:.4f}")

# ---- Apply calibration and recompute ECE ----
calibrated_probs = softmax(pseudo_logits / optimal_T)
calibrated_preds = np.argmax(calibrated_probs, axis=1)  # same as baseline_preds, argmax is T-invariant
calibrated_conf = np.max(calibrated_probs, axis=1)
calibrated_correct = (calibrated_preds == true_labels).astype(int)
calibrated_ece = compute_ece(calibrated_conf, calibrated_correct)

print(f"\nCalibrated (T={optimal_T:.4f}) -- Accuracy: {np.mean(calibrated_correct)*100:.2f}%, "
      f"Mean confidence: {np.mean(calibrated_conf)*100:.2f}%, ECE: {calibrated_ece:.4f}")

print(f"\nECE improvement: {baseline_ece:.4f} -> {calibrated_ece:.4f} "
      f"({(baseline_ece - calibrated_ece) / baseline_ece * 100:.1f}% reduction)")

# ---- Save the learned temperature for use at inference time ----
temp_config_path = os.path.join(OUTPUT_DIR, "temperature_scaling.json")
with open(temp_config_path, "w") as f:
    json.dump({
        "temperature": float(optimal_T),
        "baseline_ece": float(baseline_ece),
        "calibrated_ece": float(calibrated_ece),
        "baseline_accuracy": float(np.mean(baseline_correct)),
        "baseline_mean_confidence": float(np.mean(baseline_conf)),
        "calibrated_mean_confidence": float(np.mean(calibrated_conf)),
    }, f, indent=2)

print(f"\nSaved temperature config to: {temp_config_path}")

# ---- Save summary text file ----
summary_path = os.path.join(OUTPUT_DIR, "temperature_scaling_summary.txt")
with open(summary_path, "w") as f:
    f.write("Temperature Scaling Fit Summary\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Optimal Temperature (T): {optimal_T:.4f}\n\n")
    f.write(f"Baseline (T=1.0, uncalibrated):\n")
    f.write(f"  Accuracy         : {np.mean(baseline_correct)*100:.2f}%\n")
    f.write(f"  Mean Confidence  : {np.mean(baseline_conf)*100:.2f}%\n")
    f.write(f"  ECE              : {baseline_ece:.4f}\n\n")
    f.write(f"Calibrated (T={optimal_T:.4f}):\n")
    f.write(f"  Accuracy         : {np.mean(calibrated_correct)*100:.2f}%\n")
    f.write(f"  Mean Confidence  : {np.mean(calibrated_conf)*100:.2f}%\n")
    f.write(f"  ECE              : {calibrated_ece:.4f}\n\n")
    f.write(f"ECE reduction: {(baseline_ece - calibrated_ece) / baseline_ece * 100:.1f}%\n")

print(f"Summary saved to: {summary_path}")