
"""
Create a Python program:

The program asks the user for input N (positive integer) and reads it.

Then the program asks the user to provide N (x, y) pairs (one by one) and reads all of them: first: x value, then: y value for every pair one by one. X is treated as the input feature and Y is treated as the class label. X is a real number, Y is a non-negative integer.

This set of pairs constitutes the training set TrainS = {(x, y)_i}, i = 1..N.

Then the program asks the user for input M (positive integer) and reads it.

Then the program asks the user to provide M (x, y) pairs (one by one) and reads all of them: first: x value, then: y value for every pair one by one. X is treated as the input feature and Y is treated as the class label. X is a real number, Y is a non-negative integer.

This set of pairs constitutes the test set TestS = {(x, y)_i}, i = 1..M.

In the end, the program outputs: the best k for the kNN Classification method and the corresponding test accuracy. kNN Classifier should be trained on pairs from TrainS, tested on x values from TestS and compared with y values from TestS.

The basic functionality of data processing (data initialization, data insertion), should be done using Numpy library while the computation (ML) part should be done using Scikit-learn library as much as possible (note: you can combine with what you've done from the previous tasks). 

Note: you can try the following range of k: 1 <= k <= 10.



Sample results :
poornimawari@Poornimas-MacBook-Air NumberManager % /usr/bin/python3 /Users/poornimawari/Documents/python_miscellaneous-main/NumberManager/module9_knn_gridsearchcv.py
Enter N (positive integer size of training set TrainS): 4
[TrainS] Pair 1 of 4:
  Enter x (real number): 1
  Enter y (non-negative integer class label): -
Invalid input. Please enter a non-negative integer.
  Enter y (non-negative integer class label): 0
[TrainS] Pair 2 of 4:
  Enter x (real number): 3
  Enter y (non-negative integer class label): 0
[TrainS] Pair 3 of 4:
  Enter x (real number): 4
  Enter y (non-negative integer class label): 0
[TrainS] Pair 4 of 4:
  Enter x (real number): 3.5
  Enter y (non-negative integer class label): 0
Enter M (positive integer size of test set TestS): 4
[TestS] Pair 1 of 4:
  Enter x (real number): 1
  Enter y (non-negative integer class label): 1
[TestS] Pair 2 of 4:
  Enter x (real number): 2
  Enter y (non-negative integer class label): 0
[TestS] Pair 3 of 4:
  Enter x (real number): 3
  Enter y (non-negative integer class label): 0
[TestS] Pair 4 of 4:
  Enter x (real number): 4
  Enter y (non-negative integer class label): 0

--- Results ---
Best k: 1
Test accuracy: 0.7500





"""


import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


def read_positive_int(prompt: str) -> int:
    while True:
        try:
            value = int(input(prompt).strip())
            if value > 0:
                return value
            print("Please enter a positive integer (> 0).")
        except ValueError:
            print("Invalid input. Please enter a positive integer.")


def read_non_negative_int(prompt: str) -> int:
    while True:
        try:
            value = int(input(prompt).strip())
            if value >= 0:
                return value
            print("Please enter a non-negative integer (>= 0).")
        except ValueError:
            print("Invalid input. Please enter a non-negative integer.")


def read_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Invalid input. Please enter a real number.")


def read_dataset(num_samples: int, dataset_name: str) -> tuple[np.ndarray, np.ndarray]:
    X = np.empty((num_samples, 1), dtype=np.float64)
    y = np.empty((num_samples,), dtype=np.int64)

    for i in range(num_samples):
        print(f"[{dataset_name}] Pair {i + 1} of {num_samples}:")
        x_val = read_float("  Enter x (real number): ")
        y_val = read_non_negative_int("  Enter y (non-negative integer class label): ")
        X[i, 0] = x_val
        y[i] = y_val

    return X, y


def build_cv_splitter(y_train: np.ndarray, n_samples: int):
    n_splits = min(5, n_samples)
    if n_splits < 2:
        n_splits = 2

    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0

    if min_class_count >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return KFold(n_splits=min(n_splits, n_samples), shuffle=True, random_state=42)


def main() -> None:
    n_train = read_positive_int("Enter N (positive integer size of training set TrainS): ")
    X_train, y_train = read_dataset(n_train, "TrainS")

    m_test = read_positive_int("Enter M (positive integer size of test set TestS): ")
    X_test, y_test = read_dataset(m_test, "TestS")

    cv_splitter = build_cv_splitter(y_train, n_train)

    # Cap max_feasible_k by the smallest training fold so kneighbors never exceeds n_samples_fit
    min_train_fold_size = min(
        len(train_idx) for train_idx, _ in cv_splitter.split(X_train, y_train)
    )
    max_feasible_k = min(10, max(1, min_train_fold_size - 1))
    param_grid = {"n_neighbors": list(range(1, max_feasible_k + 1))}

    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(
        estimator=knn,
        param_grid=param_grid,
        cv=cv_splitter,
        scoring="accuracy",
    )
    grid_search.fit(X_train, y_train)

    best_k = int(grid_search.best_params_["n_neighbors"])
    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))

    print("\n--- Results ---")
    print(f"Best k: {best_k}")
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()