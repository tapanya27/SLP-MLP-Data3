import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    classification_report
)

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv("train_smote.csv")
test_df = pd.read_csv("test_smote.csv")

x_train_full = train_df.drop(columns=["Class"]).to_numpy(dtype=np.float64)
y_train_full = train_df["Class"].to_numpy(dtype=np.int32)

x_test = test_df.drop(columns=["Class"]).to_numpy(dtype=np.float64)
y_test = test_df["Class"].to_numpy(dtype=np.int32)

print("Train Shape:", x_train_full.shape)
print("Test Shape :", x_test.shape)

import os

print("Current Directory:", os.getcwd())
print("train_smote exists:", os.path.exists("train_smote.csv"))
print("test_smote exists:", os.path.exists("test_smote.csv"))

# ==========================
# DOWNSAMPLING
# ==========================

from sklearn.utils import resample

# Separate classes
X_majority = x_train_full[y_train_full == 0]
X_minority = x_train_full[y_train_full == 1]

y_majority = y_train_full[y_train_full == 0]
y_minority = y_train_full[y_train_full == 1]

print("Before Downsampling:")
print("Majority:", len(y_majority))
print("Minority:", len(y_minority))

# Keep majority class at 5x minority
ratio = 5

X_majority_down, y_majority_down = resample(
    X_majority,
    y_majority,
    replace=False,
    n_samples=ratio * len(y_minority),
    random_state=42
)

# Combine
x_train_full = np.vstack([X_majority_down, X_minority])
y_train_full = np.hstack([y_majority_down, y_minority])

# Shuffle
idx = np.random.permutation(len(y_train_full))
x_train_full = x_train_full[idx]
y_train_full = y_train_full[idx]

print("\nAfter Downsampling:")
print("Majority:", np.sum(y_train_full == 0))
print("Minority:", np.sum(y_train_full == 1))

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()

x_train_full = scaler.fit_transform(x_train_full)
x_test = scaler.transform(x_test)

# =====================================================
# PCA
# =====================================================

pca = PCA(
    n_components=0.95,
    random_state=42
)

x_train_full = pca.fit_transform(x_train_full)
x_test = pca.transform(x_test)

print("\nOriginal Features: 34")
print("Features After PCA:", x_train_full.shape[1])
print(
    "Explained Variance:",
    pca.explained_variance_ratio_.sum()
)

# =====================================================
# STRATIFIED K FOLD
# =====================================================

N_FOLDS = 5

skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42
)

fold_f1_scores = []

# =====================================================
# TRAINING
# =====================================================

for fold, (train_idx, val_idx) in enumerate(
    skf.split(x_train_full, y_train_full),
    start=1
):

    print(f"\n========== Fold {fold} ==========")

    X_train = x_train_full[train_idx]
    X_val = x_train_full[val_idx]

    y_train = y_train_full[train_idx]
    y_val = y_train_full[val_idx]

    svm = LinearSVC(
        class_weight="balanced",
        max_iter=10000,
        random_state=42
    )

    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_val)

    fold_f1 = f1_score(y_val, y_pred)

    fold_f1_scores.append(fold_f1)

    print(
        f"Fold {fold} F1 Score: "
        f"{fold_f1:.4f}"
    )

# =====================================================
# CV RESULTS
# =====================================================

print("\n========== Cross Validation ==========")

print(
    f"Mean F1 Score: "
    f"{np.mean(fold_f1_scores):.4f}"
)

# =====================================================
# FINAL MODEL
# =====================================================

final_model = LinearSVC(
    class_weight="balanced",
    max_iter=10000,
    random_state=42
)

final_model.fit(
    x_train_full,
    y_train_full
)

# =====================================================
# TEST SET EVALUATION
# =====================================================

y_pred_test = final_model.predict(x_test)

print("\n========== TEST RESULTS ==========")

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred_test
    )
)

print(
    "Precision:",
    precision_score(
        y_test,
        y_pred_test
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        y_pred_test
    )
)

print(
    "F1 Score:",
    f1_score(
        y_test,
        y_pred_test
    )
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred_test
    )
)