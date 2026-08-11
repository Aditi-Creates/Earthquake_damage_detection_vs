# Import libraries

import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from datetime import datetime

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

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

from sklearn.utils.class_weight import compute_class_weight

# Project directory

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# Dataset folder
DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "classifier_clahe",
    "train"
)

# Report folder

RUN_NAME = datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "efficientnetb0_reports",
    RUN_NAME
)

os.makedirs(
    REPORT_DIR,
    exist_ok=True
)

# Model path

MODEL_PATH = os.path.join(
    REPORT_DIR,
    "efficientnetb0_best.keras"
)

# History path

HISTORY_PATH = os.path.join(
    REPORT_DIR,
    "training_history.csv"
)

# Model summary

SUMMARY_PATH = os.path.join(
    REPORT_DIR,
    "model_summary.txt"
)

# Training log

LOG_PATH = os.path.join(
    REPORT_DIR,
    "training_log.txt"
)

# Training configuration

CONFIG_PATH = os.path.join(
    REPORT_DIR,
    "training_config.txt"
)

# Class names

CLASS_NAMES_PATH = os.path.join(
    REPORT_DIR,
    "class_names.json"
)

# Random seed

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Training parameters

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS_STAGE1 = 10   # frozen backbone, head only
EPOCHS_STAGE2 = 25   # partial unfreeze (last 50 layers)
EPOCHS_STAGE3 = 15   # full unfreeze, very low LR

LEARNING_RATE_STAGE1 = 1e-3
LEARNING_RATE_STAGE2 = 1e-5
LEARNING_RATE_STAGE3 = 1e-6

WEIGHT_DECAY = 1e-5

# Focal loss parameters

FOCAL_GAMMA = 2.0
FOCAL_BETA = 0.999   # for effective-number class weighting

# Display information

print()
print("=" * 60)
print("EfficientNetB0 Training (v2: focal loss + 3-stage fine-tuning)")
print("=" * 60)
print(f"Dataset Folder : {DATASET_DIR}")
print(f"Report Folder  : {REPORT_DIR}")
print("=" * 60)

# Training data generator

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

# Validation data generator

validation_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20
)

# Training dataset

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED
)

# Validation dataset

validation_generator = validation_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED
)

# Class names

CLASS_NAMES = list(
    train_generator.class_indices.keys()
)

NUM_CLASSES = train_generator.num_classes

# Save class names

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(CLASS_NAMES, file, indent=4)

# Calculate class counts (for effective-number focal loss weighting)

labels = train_generator.classes
class_counts = np.bincount(labels, minlength=NUM_CLASSES)

# Effective number of samples weighting (Cui et al., 2019)
# Generally outperforms plain inverse-frequency class_weight for imbalanced sets

effective_num = 1.0 - np.power(FOCAL_BETA, class_counts)
focal_class_weights = (1.0 - FOCAL_BETA) / effective_num
focal_class_weights = focal_class_weights / np.sum(focal_class_weights) * NUM_CLASSES
focal_class_weights = tf.constant(focal_class_weights, dtype=tf.float32)

# Also compute standard sklearn class weights for reference/logging

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(weights))

# Save training configuration

with open(CONFIG_PATH, "w") as file:
    file.write("EfficientNetB0 Training Configuration (v2)\n")
    file.write("=" * 50 + "\n\n")
    file.write(f"Image Size : {IMAGE_SIZE}\n")
    file.write(f"Batch Size : {BATCH_SIZE}\n")
    file.write(f"Stage 1 Epochs : {EPOCHS_STAGE1} (frozen backbone)\n")
    file.write(f"Stage 2 Epochs : {EPOCHS_STAGE2} (last 50 layers unfrozen)\n")
    file.write(f"Stage 3 Epochs : {EPOCHS_STAGE3} (full backbone unfrozen)\n")
    file.write(f"Stage 1 Learning Rate : {LEARNING_RATE_STAGE1}\n")
    file.write(f"Stage 2 Learning Rate : {LEARNING_RATE_STAGE2}\n")
    file.write(f"Stage 3 Learning Rate : {LEARNING_RATE_STAGE3}\n")
    file.write(f"Weight Decay (AdamW) : {WEIGHT_DECAY}\n")
    file.write(f"Loss Function : Class-Balanced Focal Loss (gamma={FOCAL_GAMMA}, beta={FOCAL_BETA})\n")
    file.write(f"Training Images : {train_generator.samples}\n")
    file.write(f"Validation Images : {validation_generator.samples}\n\n")
    file.write("Classes\n")
    file.write("-" * 30 + "\n")
    for i, name in enumerate(CLASS_NAMES):
        file.write(f"{i} : {name}\n")
    file.write("\n")
    file.write("Class Counts (train)\n")
    file.write("-" * 30 + "\n")
    for i, name in enumerate(CLASS_NAMES):
        file.write(f"{name} : {class_counts[i]}\n")
    file.write("\n")
    file.write("Reference: sklearn balanced class weights (not used directly; focal loss handles balancing)\n")
    file.write("-" * 30 + "\n")
    for key, value in class_weights.items():
        file.write(f"{CLASS_NAMES[key]} : {value:.4f}\n")

# Display dataset information

print()
print("=" * 60)
print("Dataset Information")
print("=" * 60)
print(f"Training Images   : {train_generator.samples}")
print(f"Validation Images : {validation_generator.samples}")
print()
print("Classes")
for index, name in enumerate(CLASS_NAMES):
    print(f"{index} : {name}  (count={class_counts[index]})")
print()
print("Configuration Saved")
print(CONFIG_PATH)

# ---------------------------------------------------------------
# Class-Balanced Focal Loss
# ---------------------------------------------------------------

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

# ---------------------------------------------------------------
# Build EfficientNetB0 with improved head
# ---------------------------------------------------------------

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

# Stage 1: freeze backbone entirely

base_model.trainable = False

# Improved classification head

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.30)(x)
x = Dense(256, activation="swish", kernel_regularizer=l2(1e-4))(x)
x = BatchNormalization()(x)
x = Dropout(0.40)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

# Compile model (Stage 1)

model.compile(
    optimizer=AdamW(
        learning_rate=LEARNING_RATE_STAGE1,
        weight_decay=WEIGHT_DECAY
    ),
    loss=focal_loss,
    metrics=["accuracy"]
)

# Save model summary

with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
    model.summary(print_fn=lambda x: file.write(x + "\n"))

# CSV logger

csv_logger = CSVLogger(HISTORY_PATH, append=False)

# Model checkpoint

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

# Early stopping

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True,
    verbose=1
)

# Reduce learning rate

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.20,
    patience=3,
    min_lr=1e-8,
    verbose=1
)

print()
print("=" * 60)
print("EfficientNetB0 Stage 1: Frozen Backbone")
print("=" * 60)
print(f"Total Classes : {NUM_CLASSES}")
print(f"Learning Rate : {LEARNING_RATE_STAGE1}")
print(f"Epochs        : {EPOCHS_STAGE1}")
print()
print("Model Summary Saved")
print(SUMMARY_PATH)

# ---------------------------------------------------------------
# Stage 1 Training
# ---------------------------------------------------------------

print()
print("=" * 60)
print("Stage 1 Training (frozen backbone)")
print("=" * 60)

history_stage1 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS_STAGE1,
    callbacks=[checkpoint, early_stop, reduce_lr, csv_logger],
    verbose=1
)

print()
print("Stage 1 Completed")
print()

# ---------------------------------------------------------------
# Stage 2: partial unfreeze (last 50 layers)
# ---------------------------------------------------------------

base_model.trainable = True

for layer in base_model.layers[:-50]:
    layer.trainable = False
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=AdamW(
        learning_rate=LEARNING_RATE_STAGE2,
        weight_decay=WEIGHT_DECAY
    ),
    loss=focal_loss,
    metrics=["accuracy"]
)

print()
print("=" * 60)
print("Stage 2 Fine-Tuning (last 50 layers unfrozen)")
print("=" * 60)
print()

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
print("Stage 2 Completed")
print()

# ---------------------------------------------------------------
# Stage 3: full backbone unfreeze, very low LR, discriminative-ish
# ---------------------------------------------------------------

for layer in base_model.layers:
    layer.trainable = True

model.compile(
    optimizer=AdamW(
        learning_rate=LEARNING_RATE_STAGE3,
        weight_decay=WEIGHT_DECAY
    ),
    loss=focal_loss,
    metrics=["accuracy"]
)

print()
print("=" * 60)
print("Stage 3 Fine-Tuning (full backbone unfrozen, very low LR)")
print("=" * 60)
print()

stage3_end_epoch = stage2_end_epoch + EPOCHS_STAGE3

history_stage3 = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=stage3_end_epoch,
    initial_epoch=len(history_stage1.history["loss"]) + len(history_stage2.history["loss"]),
    callbacks=[
        checkpoint,
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        reduce_lr,
        csv_logger
    ],
    verbose=1
)

print()
print("=" * 60)
print("Training Finished")
print("=" * 60)
print()
print("Best Model Saved")
print(MODEL_PATH)

# ---------------------------------------------------------------
# Combine training history across all 3 stages
# ---------------------------------------------------------------

history = {}
for key in history_stage1.history.keys():
    history[key] = (
        history_stage1.history[key]
        + history_stage2.history[key]
        + history_stage3.history.get(key, [])
    )

history_df = pd.DataFrame(history)
history_df.to_csv(HISTORY_PATH, index=False)

# Accuracy graph

plt.figure(figsize=(10, 6))
plt.plot(history["accuracy"], linewidth=2, label="Training Accuracy")
plt.plot(history["val_accuracy"], linewidth=2, label="Validation Accuracy")
plt.axvline(x=EPOCHS_STAGE1, color="gray", linestyle="--", alpha=0.5, label="Stage 1→2")
plt.axvline(x=stage2_end_epoch, color="black", linestyle="--", alpha=0.5, label="Stage 2→3")
plt.title("EfficientNetB0 Accuracy (3-stage fine-tuning)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "accuracy.png"), dpi=300)
plt.close()

# Loss graph

plt.figure(figsize=(10, 6))
plt.plot(history["loss"], linewidth=2, label="Training Loss")
plt.plot(history["val_loss"], linewidth=2, label="Validation Loss")
plt.axvline(x=EPOCHS_STAGE1, color="gray", linestyle="--", alpha=0.5, label="Stage 1→2")
plt.axvline(x=stage2_end_epoch, color="black", linestyle="--", alpha=0.5, label="Stage 2→3")
plt.title("EfficientNetB0 Loss (Class-Balanced Focal Loss)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "loss.png"), dpi=300)
plt.close()

# Save training log

best_epoch = np.argmax(history["val_accuracy"])
best_accuracy = np.max(history["val_accuracy"])
best_loss = history["val_loss"][best_epoch]

with open(LOG_PATH, "w") as file:
    file.write("EfficientNetB0 Training Log (v2: focal loss + 3-stage)\n")
    file.write("=" * 60 + "\n\n")
    file.write(f"Total Epochs : {len(history['accuracy'])}\n")
    file.write(f"Best Epoch : {best_epoch+1}\n")
    file.write(f"Best Validation Accuracy : {best_accuracy:.4f}\n")
    file.write(f"Validation Loss : {best_loss:.4f}\n")
    file.write(f"Training Accuracy : {history['accuracy'][best_epoch]:.4f}\n")
    file.write(f"Training Loss : {history['loss'][best_epoch]:.4f}\n")
    file.write(f"Model Path : {MODEL_PATH}\n")

# Final summary

print()
print("=" * 60)
print("Training Completed Successfully")
print("=" * 60)
print(f"Best Validation Accuracy : {best_accuracy*100:.2f}%")
print(f"Validation Loss          : {best_loss:.4f}")
print()
print("Saved Files")
print("--------------------------------------------")
print(f"Model               : {MODEL_PATH}")
print(f"Training History    : {HISTORY_PATH}")
print(f"Accuracy Graph      : {os.path.join(REPORT_DIR,'accuracy.png')}")
print(f"Loss Graph          : {os.path.join(REPORT_DIR,'loss.png')}")
print(f"Model Summary       : {SUMMARY_PATH}")
print(f"Training Config     : {CONFIG_PATH}")
print(f"Training Log        : {LOG_PATH}")
print(f"Class Names         : {CLASS_NAMES_PATH}")
print()
print(f"Report Folder : {REPORT_DIR}")
print("=" * 60)