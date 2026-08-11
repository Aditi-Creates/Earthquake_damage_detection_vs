"""
Fixes the CSV where decision words got typed into the 'index' column
instead of the 'decision' column. Extracts the word, moves it to the
correct column, and restores the numeric index.

Run from project root: python audit/fix_csv_columns.py
"""
import csv

CSV_PATH = 'audit/output/non_structural_decisions.csv'
FIXED_PATH = 'audit/output/non_structural_decisions_fixed.csv'

VALID_DECISIONS = {'keep', 'remove', 'borderline', 'flag'}

fixed_rows = []

with open(CSV_PATH, newline='') as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        index_col, image_file, label_file, decision_col = row

        # index_col looks like "flag 0" or "keep 15" etc.
        parts = index_col.strip().split()
        if len(parts) == 2 and parts[0].lower() in VALID_DECISIONS:
            decision = parts[0].lower()
            true_index = parts[1]
        else:
            # already correct, or unexpected format
            decision = decision_col.strip()
            true_index = index_col.strip()

        fixed_rows.append([true_index, image_file, label_file, decision])

with open(FIXED_PATH, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(fixed_rows)

print(f"Fixed CSV saved to: {FIXED_PATH}")
print(f"Rows processed: {len(fixed_rows)}")

# Quick sanity check: count each decision type
from collections import Counter
counts = Counter(r[3] for r in fixed_rows)
print(f"Decision counts: {dict(counts)}")