"""
Corrected degenerate box check: flags only boxes where BOTH width and height
are tiny (true annotation errors), not naturally thin/elongated objects
like rebar or hairline cracks.

Run from project root: python audit/check_true_degenerate.py
"""
import os
import glob

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = ['train', 'validation', 'test']
TRUE_DEGENERATE_THRESHOLD = 0.004  # both dims below this = likely a real error
OUTPUT_FILE = 'audit/output/true_degenerate_boxes.txt'

os.makedirs('audit/output', exist_ok=True)

flagged = []

for split in SPLITS:
    label_dir = os.path.join(BASE_PATH, 'labels', split)
    for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
        with open(label_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                bw, bh = float(parts[3]), float(parts[4])
                if bw < TRUE_DEGENERATE_THRESHOLD and bh < TRUE_DEGENERATE_THRESHOLD:
                    flagged.append((label_file, cls_id, bw, bh))

with open(OUTPUT_FILE, 'w') as f:
    f.write(f"Found {len(flagged)} true degenerate boxes (both w and h < {TRUE_DEGENERATE_THRESHOLD})\n\n")
    for label_file, cls_id, bw, bh in flagged:
        f.write(f"{label_file}: cls={cls_id}, w={bw:.4f}, h={bh:.4f}\n")

print(f"Found {len(flagged)} true degenerate boxes")
print(f"Details saved to {OUTPUT_FILE}")