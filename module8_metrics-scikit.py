
from __future__ import annotations

"""

Create a Python program:

The program asks the user for input N (positive integer) and reads it.

Then the program asks the user to provide N (x, y) points (one by one) and reads all of them: first: x value, then: y value for every point one by one. X is treated as the ground truth (correct) class label and Y is treated as the predicted class. Both X and Y are either 0 or 1.

In the end, the program outputs: the Precision and Recall based on the inputs.

The basic functionality of data processing (data initialization, data insertion), should be done using Numpy library while the computation (ML) part should be done using Scikit-learn library as much as possible (note: you can combine with what you've done from the previous tasks).

Name this program "module8_metrics-scikit.py"

Reference :
Sofia course material and 
AI online tools 

Sample result:

poornimawari@Poornimas-MacBook-Air NumberManager % /usr/bin/python3 /Users/poornimawari/Documents/python_miscellaneous-main/NumberManager/module8_metrics-scikit.py
Enter N (positive integer): r
Invalid input. Please enter a positive integer.
Enter N (positive integer): -1
N must be a positive integer (greater than 0). Try again.
Enter N (positive integer): 5

Point 1 of 5:
  Enter x (ground truth, 0 or 1): 1
  Enter y (predicted class, 0 or 1): 1

Point 2 of 5:
  Enter x (ground truth, 0 or 1): o
Invalid label. Please enter 0 or 1.
  Enter x (ground truth, 0 or 1): 0
  Enter y (predicted class, 0 or 1): 0

Point 3 of 5:
  Enter x (ground truth, 0 or 1): 1
  Enter y (predicted class, 0 or 1): 0

Point 4 of 5:
  Enter x (ground truth, 0 or 1): 0
  Enter y (predicted class, 0 or 1): 1

Point 5 of 5:
  Enter x (ground truth, 0 or 1): 0
  Enter y (predicted class, 0 or 1): 1

--- Results ---
Precision: 0.3333
Recall:    0.5000

"""

import numpy as np
from sklearn.metrics import confusion_matrix


def read_positive_int() -> int:
  """Prompt the user until a positive integer N is entered."""
  while True:
    raw = input("Enter N (positive integer): ").strip()
    try:
      n = int(raw)
      if n > 0:
        return n
      print("N must be a positive integer (greater than 0). Try again.")
    except ValueError:
      print("Invalid input. Please enter a positive integer.")

def read_binary_label(prompt: str) -> int:
  """Prompt the user until a binary class label (0 or 1) is entered."""
  while True:
    raw = input(prompt).strip()
    if raw in ("0", "1"):
      return int(raw)
    print("Invalid label. Please enter 0 or 1.")

def initialize_arrays(n: int) -> tuple[np.ndarray, np.ndarray]:
  """Initialize NumPy arrays for ground truth x and predicted y values."""
  x_true = np.zeros(n, dtype=int)
  y_pred = np.empty(n, dtype=int)
  return x_true, y_pred

def collect_points(n: int) -> tuple[np.ndarray, np.ndarray]:
  """Read N (x, y) pairs one by one into NumPy arrays."""
  x_true, y_pred = initialize_arrays(n)
  for i in range(n):
    print(f"\nPoint {i + 1} of {n}:")
    x_val = read_binary_label("  Enter x (ground truth, 0 or 1): ")
    y_val = read_binary_label("  Enter y (predicted class, 0 or 1): ")
    x_true[i] = x_val
    y_pred[i] = y_val
  return x_true, y_pred

def get_confusion_counts(x_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
  """Use scikit-learn's confusion_matrix to extract TN, FP, FN, TP."""
  cm = confusion_matrix(x_true, y_pred, labels=[0, 1])
  tn, fp, fn, tp = cm.ravel()
  return int(tn), int(fp), int(fn), int(tp)

def compute_precision(tp: int, fp: int, zero_division: float = 0.0) -> float:
  """Compute precision explicitly from TP and FP: TP / (TP + FP)."""
  denominator = tp + fp
  if denominator == 0:
    return zero_division
  return tp / denominator

def compute_recall(tp: int, fn: int, zero_division: float = 0.0) -> float:
  """Compute recall explicitly from TP and FN: TP / (TP + FN)."""
  denominator = tp + fn
  if denominator == 0:
    return zero_division
  return tp / denominator

def main() -> None:
  n = read_positive_int()
  x_true, y_pred = collect_points(n)

  _, fp, fn, tp = get_confusion_counts(x_true, y_pred)
  precision = compute_precision(tp, fp)
  recall = compute_recall(tp, fn)

  print("\n--- Results ---")
  print(f"Precision: {precision:.4f}")
  print(f"Recall:    {recall:.4f}")

if __name__ == "__main__":
  main()