import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Project Directory
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(BASE_DIR)

# ==========================================
# File Paths
# ==========================================

HISTORY_PATH = os.path.join(
    BASE_DIR,
    "saved_models",
    "history.npy"
)

GRAPH_DIR = os.path.join(
    BASE_DIR,
    "results",
    "graphs"
)

os.makedirs(
    GRAPH_DIR,
    exist_ok=True
)

# ==========================================
# Load Training History
# ==========================================

history = np.load(
    HISTORY_PATH,
    allow_pickle=True
).item()

print("\nTraining History Loaded Successfully")

# ==========================================
# Accuracy Graph
# ==========================================

plt.figure(figsize=(8,6))

plt.plot(
    history["accuracy"],
    linewidth=2,
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    linewidth=2,
    label="Validation Accuracy"
)

plt.title("MobileNetV2 Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.legend()

accuracy_path = os.path.join(
    GRAPH_DIR,
    "accuracy_curve.png"
)

plt.savefig(
    accuracy_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# Loss Graph
# ==========================================

plt.figure(figsize=(8,6))

plt.plot(
    history["loss"],
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    linewidth=2,
    label="Validation Loss"
)

plt.title("MobileNetV2 Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.legend()

loss_path = os.path.join(
    GRAPH_DIR,
    "loss_curve.png"
)

plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n===================================")
print("Graphs Generated Successfully")
print("===================================")

print("\nAccuracy Graph:")
print(accuracy_path)

print("\nLoss Graph:")
print(loss_path)