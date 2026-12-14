
# Bugs Found and Fixed

## Bug 1: Label Encoding
- Problem: Did not handle uppercase letters or extra spaces.
- Fix: Used strip() and lower().

## Bug 2: Data Leakage
- Problem: Scaler was fitted before splitting the dataset.
- Fix: Split the data first and fit scaler only on training data.

## Bug 3: Threshold Comparison
- Problem: Used > instead of >=.
- Fix: Changed comparison to >=.

## Bug 4: Confusion Matrix Counts
- Problem: False positives and false negatives were incorrectly counted.
- Fix: Corrected the counting conditions.

## Bug 5: Division by Zero
- Problem: Precision and recall caused errors when denominators were zero.
- Fix: Added denominator checks.

## Bug 6: F1 Score
- Problem: Used an incorrect formula.
- Fix: Used the harmonic mean formula.
