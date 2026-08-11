# =====================================================
# MobileNetV2 v2 — Continuation Training
# Loads the best checkpoint from the first run and continues training,
# since that run hit its best score on the final epoch (still improving).
# =====================================================

import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from datetime import datetime

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import AdamW

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

# =====================================================
# Project directory
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "dataset", "classifier_dataset")

# =====================================================
# UPDATE this to your actual first-run folder name
# =====================================================

PREVIOUS_RUN = "2026-07-08_14-23-49"

PREVIOUS_MODEL_PATH = os.path.join(
    BASE_DIR, "reports", "mobilenetv2_v2_reports",
    PREVIOUS_RUN, "mobilenetv2_v2_best.keras"
)

# =====================================================
# New report folder for the continuation run
# =====================================================

RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "mobilenetv2_v2_reports", f"{RUN_NAME}_continued"
)
os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(REPORT_DIR, "mobilenetv2_v2_best.keras")
HISTORY_PATH = os.path.join(REPORT_DIR, "training_history.csv")
LOG_PATH = os.path.join(REPORT_DIR, "training_log.txt")
CLASS_NAMES_PATH = os.path.join(REPORT_DIR, "class_names.json")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

ADDITIONAL_EPOCHS = 25
CONTINUE_LEARNING_RATE = 5e-6   # lower than original stage-2 LR (1e-5),
                                 # since we're fine-tuning an already-trained model
WEIGHT_DECAY = 1e-5

FOCAL_GAMMA = 2.0
FOCAL_BETA = 0.999

print()
print("=" * 60)
print("MobileNetV2 v2 — Continuation Training")
print("=" * 60)
print(f"Loading from : {PREVIOUS_MODEL_PATH}")
print(f"Report Folder : {REPORT_DIR}")
print("=" * 60)

# =====================================================
# Data generators — identical to the original run
# =====================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20,
    rotation_range=30,
    width_shift_range=0.20,
    height_shift_range=0.20,
    zoom_range=0.25,
    shear_range=0.20,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    fill_mode="nearest"
)

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", subset="training", shuffle=True, seed=SEED
)

validation_generator = validation_datagen.flow_from_directory(
    DATASET_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", subset="validation", shuffle=False, seed=SEED
)

CLASS_NAMES = list(train_generator.class_indices.keys())
NUM_CLASSES = train_generator.num_classes

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(CLASS_NAMES, file, indent=4)

# Recreate the same class-balanced weights (deterministic given same data)

labels = train_generator.classes
class_counts = np.bincount(labels, minlength=NUM_CLASSES)

effective_num = 1.0 - np.power(FOCAL_BETA, class_counts)
focal_class_weights = (1.0 - FOCAL_BETA) / effective_num
focal_class_weights = focal_class_weights / np.sum(focal_class_weights) * NUM_CLASSES
focal_class_weights = tf.constant(focal_class_weights, dtype=tf.float32)

# =====================================================
# Recreate the focal loss function (must match original exactly
# to continue training coherently)
# =====================================================

def make_class_balanced_focal_loss(class_weights_tensor, gamma=2.0):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weights = class_weights_tensor * y_true
        weights = tf.reduce_sum(weights, axis=-1, keepdims=True)
        focal_factor = tf.pow(1.0 - y_pred, gamma)
        loss = weights * focal_factor * cross_entropy
        return tf.reduce_sum(loss, axis=-1)
    return loss_fn

focal_loss = make_class_balanced_focal_loss(focal_class_weights, gamma=FOCAL_GAMMA)

# =====================================================
# Load previous best weights and recompile for continuation
# =====================================================

print("\nLoading previous best model...")
model = load_model(PREVIOUS_MODEL_PATH, compile=False)
print("Loaded successfully")

model.compile(
    optimizer=AdamW(learning_rate=CONTINUE_LEARNING_RATE, weight_decay=WEIGHT_DECAY),
    loss=focal_loss,
    metrics=["accuracy"]
)

csv_logger = CSVLogger(HISTORY_PATH, append=False)

checkpoint = ModelCheckpoint(
    MODEL_PATH, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss", factor=0.20, patience=3, min_lr=1e-8, verbose=1
)

print()
print("=" * 60)
print(f"Continuing training for up to {ADDITIONAL_EPOCHS} more epochs")
print(f"Learning rate: {CONTINUE_LEARNING_RATE}")
print("=" * 60)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=ADDITIONAL_EPOCHS,
    callbacks=[checkpoint, early_stop, reduce_lr, csv_logger],
    verbose=1
)

print()
print("Continuation Training Finished")
print("Best Model Saved:", MODEL_PATH)

# =====================================================
# Plots
# =====================================================

plt.figure(figsize=(10, 6))
plt.plot(history.history["accuracy"], linewidth=2, label="Training Accuracy")
plt.plot(history.history["val_accuracy"], linewidth=2, label="Validation Accuracy")
plt.title("MobileNetV2 Accuracy (Continuation Run)")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "accuracy.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(history.history["loss"], linewidth=2, label="Training Loss")
plt.plot(history.history["val_loss"], linewidth=2, label="Validation Loss")
plt.title("MobileNetV2 Loss (Continuation Run)")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "loss.png"), dpi=300)
plt.close()

best_epoch = np.argmax(history.history["val_accuracy"])
best_accuracy = np.max(history.history["val_accuracy"])
best_loss = history.history["val_loss"][best_epoch]

with open(LOG_PATH, "w") as file:
    file.write("MobileNetV2 v2 Continuation Training Log\n")
    file.write("=" * 60 + "\n\n")
    file.write(f"Continued from : {PREVIOUS_MODEL_PATH}\n")
    file.write(f"Additional Epochs Run : {len(history.history['accuracy'])}\n")
    file.write(f"Best Epoch (in this run) : {best_epoch+1}\n")
    file.write(f"Best Validation Accuracy : {best_accuracy:.4f}\n")
    file.write(f"Validation Loss : {best_loss:.4f}\n")
    file.write(f"Training Accuracy : {history.history['accuracy'][best_epoch]:.4f}\n")
    file.write(f"Model Path : {MODEL_PATH}\n")

print()
print(f"Best Validation Accuracy (continuation) : {best_accuracy*100:.2f}%")
print(f"Report Folder : {REPORT_DIR}")