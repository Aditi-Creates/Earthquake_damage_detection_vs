# Import libraries

import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from datetime import datetime

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D
)

from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

from tensorflow.keras.optimizers import AdamW

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

# Project directory

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Dataset folder
DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_clahe",
    "train"
)

# Report folder — separate from your original completed MobileNetV2

RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "mobilenetv2_v2_reports",
    RUN_NAME
)

os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(REPORT_DIR, "mobilenetv2_v2_best.keras")
HISTORY_PATH = os.path.join(REPORT_DIR, "training_history.csv")
SUMMARY_PATH = os.path.join(REPORT_DIR, "model_summary.txt")
LOG_PATH = os.path.join(REPORT_DIR, "training_log.txt")
CONFIG_PATH = os.path.join(REPORT_DIR, "training_config.txt")
CLASS_NAMES_PATH = os.path.join(REPORT_DIR, "class_names.json")

# Random seed

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Training parameters
# NOTE: only 2 stages here (frozen -> partial unfreeze), deliberately
# omitting a 3rd full-unfreeze stage, based on the EfficientNetB0 finding
# that full-backbone unfreezing degraded performance for this dataset.

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS_STAGE1 = 10   # frozen backbone, head only
EPOCHS_STAGE2 = 35   # partial unfreeze (last 50 layers)

LEARNING_RATE_STAGE1 = 1e-3
LEARNING_RATE_STAGE2 = 1e-5

WEIGHT_DECAY = 1e-5

FOCAL_GAMMA = 2.0
FOCAL_BETA = 0.999

print()
print("=" * 60)
print("MobileNetV2 Training (v2: same recipe as EfficientNetB0)")
print("=" * 60)
print(f"Dataset Folder : {DATASET_DIR}")
print(f"Report Folder  : {REPORT_DIR}")
print("=" * 60)

# Data generators (identical augmentation to EfficientNetB0 v2 run)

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
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED
)

validation_generator = validation_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED
)

CLASS_NAMES = list(train_generator.class_indices.keys())
NUM_CLASSES = train_generator.num_classes

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(CLASS_NAMES, file, indent=4)

# Class-balanced weighting (effective number of samples)

labels = train_generator.classes
class_counts = np.bincount(labels, minlength=NUM_CLASSES)

effective_num = 1.0 - np.power(FOCAL_BETA, class_counts)
focal_class_weights = (1.0 - FOCAL_BETA) / effective_num
focal_class_weights = focal_class_weights / np.sum(focal_class_weights) * NUM_CLASSES
focal_class_weights = tf.constant(focal_class_weights, dtype=tf.float32)

# Save training configuration

with open(CONFIG_PATH, "w") as file:
    file.write("MobileNetV2 Training Configuration (v2, fair-comparison recipe)\n")
    file.write("=" * 50 + "\n\n")
    file.write(f"Image Size : {IMAGE_SIZE}\n")
    file.write(f"Batch Size : {BATCH_SIZE}\n")
    file.write(f"Stage 1 Epochs : {EPOCHS_STAGE1} (frozen backbone)\n")
    file.write(f"Stage 2 Epochs : {EPOCHS_STAGE2} (last 50 layers unfrozen)\n")
    file.write(f"Stage 1 Learning Rate : {LEARNING_RATE_STAGE1}\n")
    file.write(f"Stage 2 Learning Rate : {LEARNING_RATE_STAGE2}\n")
    file.write(f"Weight Decay (AdamW) : {WEIGHT_DECAY}\n")
    file.write(f"Loss Function : Class-Balanced Focal Loss (gamma={FOCAL_GAMMA}, beta={FOCAL_BETA})\n")
    file.write(f"Training Images : {train_generator.samples}\n")
    file.write(f"Validation Images : {validation_generator.samples}\n\n")
    file.write("NOTE: Stage 3 (full backbone unfreeze) deliberately omitted,\n")
    file.write("based on EfficientNetB0 v2 finding that it degraded performance.\n\n")
    file.write("Classes\n")
    file.write("-" * 30 + "\n")
    for i, name in enumerate(CLASS_NAMES):
        file.write(f"{i} : {name}  (count={class_counts[i]})\n")

print()
print("Dataset Information")
print(f"Training Images   : {train_generator.samples}")
print(f"Validation Images : {validation_generator.samples}")

# Class-Balanced Focal Loss (identical to EfficientNetB0 v2)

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

# Build MobileNetV2 with the same head design as EfficientNetB0 v2

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.30)(x)
x = Dense(256, activation="swish", kernel_regularizer=l2(1e-4))(x)
x = BatchNormalization()(x)
x = Dropout(0.40)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=AdamW(learning_rate=LEARNING_RATE_STAGE1, weight_decay=WEIGHT_DECAY),
    loss=focal_loss,
    metrics=["accuracy"]
)

with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
    model.summary(print_fn=lambda x: file.write(x + "\n"))

csv_logger = CSVLogger(HISTORY_PATH, append=False)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.20,
    patience=3,
    min_lr=1e-8,
    verbose=1
)

# Stage 1

print()
print("=" * 60)
print("Stage 1 Training (frozen backbone)")
print("=" * 60)

history_stage1 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS_STAGE1,
    callbacks=[
        checkpoint,
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        reduce_lr,
        csv_logger
    ],
    verbose=1
)

print("Stage 1 Completed")

# Stage 2: partial unfreeze (last 50 layers) — final stage

base_model.trainable = True

for layer in base_model.layers[:-50]:
    layer.trainable = False
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=AdamW(learning_rate=LEARNING_RATE_STAGE2, weight_decay=WEIGHT_DECAY),
    loss=focal_loss,
    metrics=["accuracy"]
)

print()
print("=" * 60)
print("Stage 2 Fine-Tuning (last 50 layers unfrozen) — final stage")
print("=" * 60)

stage2_end_epoch = EPOCHS_STAGE1 + EPOCHS_STAGE2

history_stage2 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=stage2_end_epoch,
    initial_epoch=len(history_stage1.history["loss"]),
    callbacks=[
        checkpoint,
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        reduce_lr,
        csv_logger
    ],
    verbose=1
)

print()
print("Training Finished")
print("Best Model Saved:", MODEL_PATH)

# Combine history, save plots

history = {}
for key in history_stage1.history.keys():
    history[key] = history_stage1.history[key] + history_stage2.history[key]

history_df = pd.DataFrame(history)
history_df.to_csv(HISTORY_PATH, index=False)

plt.figure(figsize=(10, 6))
plt.plot(history["accuracy"], linewidth=2, label="Training Accuracy")
plt.plot(history["val_accuracy"], linewidth=2, label="Validation Accuracy")
plt.axvline(x=EPOCHS_STAGE1, color="gray", linestyle="--", alpha=0.5, label="Stage 1→2")
plt.title("MobileNetV2 Accuracy (2-stage, class-balanced focal loss)")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "accuracy.png"), dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(history["loss"], linewidth=2, label="Training Loss")
plt.plot(history["val_loss"], linewidth=2, label="Validation Loss")
plt.axvline(x=EPOCHS_STAGE1, color="gray", linestyle="--", alpha=0.5, label="Stage 1→2")
plt.title("MobileNetV2 Loss (Class-Balanced Focal Loss)")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "loss.png"), dpi=300)
plt.close()

best_epoch = np.argmax(history["val_accuracy"])
best_accuracy = np.max(history["val_accuracy"])
best_loss = history["val_loss"][best_epoch]

with open(LOG_PATH, "w") as file:
    file.write("MobileNetV2 Training Log (v2: same recipe as EfficientNetB0)\n")
    file.write("=" * 60 + "\n\n")
    file.write(f"Total Epochs : {len(history['accuracy'])}\n")
    file.write(f"Best Epoch : {best_epoch+1}\n")
    file.write(f"Best Validation Accuracy : {best_accuracy:.4f}\n")
    file.write(f"Validation Loss : {best_loss:.4f}\n")
    file.write(f"Training Accuracy : {history['accuracy'][best_epoch]:.4f}\n")
    file.write(f"Model Path : {MODEL_PATH}\n")

print()
print(f"Best Validation Accuracy : {best_accuracy*100:.2f}%")
print(f"Report Folder : {REPORT_DIR}")