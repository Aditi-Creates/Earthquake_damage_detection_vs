import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reconstructed from terminal log — Stage 1 (epochs 1-10) + Stage 2 (epochs 11-35)
# Stage 3 crashed before completion, so only these two stages are included.

REPORT_DIR = r"E:\Earthquake_vs\reports\efficientnetb0_reports\2026-07-29_16-55-19"

history = {
    "accuracy":     [0.4875,0.5767,0.5993,0.6240,0.6337,0.6470,0.6549,0.6565,0.6594,0.6678,
                      0.5789,0.6082,0.6258,0.6427,0.6515,0.6708,0.6654,0.6748,0.6909,0.6929,
                      0.6964,0.7091,0.6986,0.7132,0.7093,0.7196,0.7192,0.7329,0.7204,0.7370,
                      0.7319,0.7384,0.7415,0.7401,0.7532],
    "loss":         [1.1983,0.7610,0.6772,0.6379,0.6044,0.5809,0.5723,0.5630,0.5735,0.5532,
                      0.7258,0.6694,0.6240,0.5841,0.5681,0.5441,0.5370,0.5182,0.5083,0.4972,
                      0.4885,0.4707,0.4726,0.4587,0.4548,0.4465,0.4463,0.4283,0.4356,0.4255,
                      0.4189,0.4099,0.4056,0.4059,0.3828],
    "val_accuracy": [0.4747,0.5311,0.5126,0.5478,0.5287,0.5796,0.5454,0.5659,0.5458,0.5673,
                      0.5246,0.5376,0.5526,0.5656,0.5704,0.5789,0.5837,0.5895,0.5915,0.5929,
                      0.5960,0.6031,0.6042,0.6089,0.6107,0.6148,0.6209,0.6195,0.6209,0.6175,
                      0.6219,0.6270,0.6366,0.6370,0.6393],
    "val_loss":     [1.0215,0.8668,0.8746,0.8113,0.8295,0.7354,0.7864,0.6939,0.7833,0.7361,
                      0.8307,0.7959,0.7636,0.7313,0.7271,0.7068,0.6952,0.6835,0.6788,0.6713,
                      0.6611,0.6485,0.6508,0.6482,0.6354,0.6291,0.6176,0.6125,0.6012,0.6083,
                      0.6014,0.5952,0.5794,0.5822,0.5801],
}

EPOCHS_STAGE1 = 10

os.makedirs(REPORT_DIR, exist_ok=True)

# Save history CSV (was lost when Stage 3 crashed)
history_df = pd.DataFrame(history)
history_df.to_csv(os.path.join(REPORT_DIR, "training_history.csv"), index=False)

# Accuracy graph
plt.figure(figsize=(10, 6))
plt.plot(history["accuracy"], linewidth=2, label="Training Accuracy")
plt.plot(history["val_accuracy"], linewidth=2, label="Validation Accuracy")
plt.axvline(x=EPOCHS_STAGE1, color="gray", linestyle="--", alpha=0.5, label="Stage 1→2")
plt.title("EfficientNetB0 Accuracy (Stage 1 + Stage 2, balanced data)")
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
plt.title("EfficientNetB0 Loss (Stage 1 + Stage 2, balanced data)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "loss.png"), dpi=300)
plt.close()

best_epoch = int(np.argmax(history["val_accuracy"]))
best_accuracy = max(history["val_accuracy"])
best_loss = history["val_loss"][best_epoch]

with open(os.path.join(REPORT_DIR, "training_log.txt"), "w") as f:
    f.write("EfficientNetB0 Training Log (v2: balanced data, Stage 1+2 only)\n")
    f.write("=" * 60 + "\n\n")
    f.write("NOTE: Stage 3 (full backbone unfreeze) was attempted but halted\n")
    f.write("due to system memory exhaustion (7.7GB RAM insufficient for\n")
    f.write("full-backbone gradients). Consistent with the imbalanced-data\n")
    f.write("run's finding that Stage 3 did not improve performance.\n\n")
    f.write(f"Total Epochs : {len(history['accuracy'])}\n")
    f.write(f"Best Epoch : {best_epoch+1}\n")
    f.write(f"Best Validation Accuracy : {best_accuracy:.4f}\n")
    f.write(f"Validation Loss : {best_loss:.4f}\n")

print(f"Best Validation Accuracy: {best_accuracy*100:.2f}% (epoch {best_epoch+1})")
print(f"Saved to: {REPORT_DIR}")