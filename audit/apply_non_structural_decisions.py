"""
Apply keep/remove decisions from the CSV to the actual label files.
Only removes 'Non structural damage' (class 6) lines from files marked 'remove'.
Backs up every file before modifying it. Leaves 'keep' and 'borderline' files untouched.

Run from project root: python audit/apply_non_structural_decisions.py
"""
import os
import csv
import shutil

CSV_PATH = 'audit/output/non_structural_decisions_fixed.csv'
BACKUP_DIR = 'audit/label_backups_nonstructural'
TARGET_CLASS_ID = 6  # Non structural damage

# Decisions that mean "don't touch this file"
KEEP_DECISIONS = {'keep', 'borderline', 'flag'}
REMOVE_DECISIONS = {'remove'}

os.makedirs(BACKUP_DIR, exist_ok=True)

rows = []
with open(CSV_PATH, newline='') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"Total rows in CSV: {len(rows)}")

removed_count = 0
files_modified = 0
skipped_no_decision = 0

for row in rows:
    decision = row['decision'].strip().lower()
    label_file = row['label_file'].strip()

    if not decision:
        skipped_no_decision += 1
        continue

    if decision in KEEP_DECISIONS:
        continue  # do nothing

    if decision not in REMOVE_DECISIONS:
        print(f"WARNING: unrecognized decision '{decision}' for {label_file} — skipping")
        continue

    if not os.path.exists(label_file):
        print(f"WARNING: file not found: {label_file}")
        continue

    with open(label_file) as f:
        lines = f.readlines()

    kept_lines = []
    modified = False
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            kept_lines.append(line)
            continue
        cls_id = int(parts[0])
        if cls_id == TARGET_CLASS_ID:
            removed_count += 1
            modified = True
            continue  # drop this line
        kept_lines.append(line)

    if modified:
        # backup before overwriting
        backup_path = os.path.join(BACKUP_DIR, os.path.basename(label_file))
        shutil.copy2(label_file, backup_path)

        with open(label_file, 'w') as f:
            f.writelines(kept_lines)
        files_modified += 1

print(f"\nRemoved {removed_count} 'Non structural damage' box(es) across {files_modified} files")
print(f"Skipped (no decision filled in): {skipped_no_decision}")
print(f"Backups saved to: {BACKUP_DIR}/")