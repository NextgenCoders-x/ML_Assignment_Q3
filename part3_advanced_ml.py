"""
part3_advanced_ml.py
====================
Part 3 - Advanced Machine Learning

This script builds on the cleaned dataset and Part 2 preprocessing to implement:
  1. Decision Tree Baseline (default parameters)
  2. Controlled Decision Tree (max_depth, min_samples_split)
  3. Gini vs Entropy comparison
  4. Random Forest + Feature Importance
  4A. Gradient Boosting
  4B. Feature Ablation Study
  5. Stratified Cross Validation
  6. GridSearchCV with Pipeline
  7. Manual Learning Curve
  8. Model Serialization (joblib)
"""

# ============================================================
# 0. Import Libraries
# ============================================================
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                    # Non-interactive backend for scripts
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
os.makedirs("images", exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.figsize": (10, 6), "figure.dpi": 150})

print("=" * 70)
print("  Part 3 - Advanced Machine Learning")
print("=" * 70)

# ============================================================
# 1. Load Cleaned Dataset & Reuse Part 2 Preprocessing
# ============================================================
print("\n" + "-" * 70)
print("DATA LOADING & PREPROCESSING (Reused from Part 2)")
print("-" * 70)

df = pd.read_csv("dataset/cleaned_data.csv")
print(f"[OK] Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# --- Target Definition (same as Part 2) ---
median_marks = df["TotalMarks"].median()
y_clf = (df["TotalMarks"] > median_marks).astype(int)
print(f"\nClassification target: TotalMarks > {median_marks}")
print(f"   Class 0 (Below/Equal Median): {(y_clf == 0).sum()}")
print(f"   Class 1 (Above Median):       {(y_clf == 1).sum()}")

# --- Feature Matrix (same as Part 2) ---
drop_cols = ["TotalMarks", "StudentID", "Name", "CGPA", "Result", "PlacementStatus"]
X = df.drop(columns=drop_cols)

# --- Encoding (same as Part 2) ---
le_gender = LabelEncoder()
X["Gender"] = le_gender.fit_transform(X["Gender"])
X = pd.get_dummies(X, columns=["Department"], drop_first=True, dtype=int)

print(f"Encoded feature matrix: {X.shape}")
print(f"Features: {X.columns.tolist()}")

# --- Train/Test Split (same as Part 2) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.20, random_state=42
)
print(f"\nX_train: {X_train.shape}, X_test: {X_test.shape}")

# --- Feature Scaling (same as Part 2) ---
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)
print("[OK] StandardScaler fitted on X_train only (no data leakage)")

# ============================================================
# STEP 1: Decision Tree Baseline
# ============================================================
print("\n" + "=" * 70)
print("  STEP 1: Decision Tree Baseline (Default Parameters)")
print("=" * 70)

dt_baseline = DecisionTreeClassifier()
dt_baseline.fit(X_train_scaled, y_train)

# Training metrics
y_train_pred_bl = dt_baseline.predict(X_train_scaled)
y_train_prob_bl = dt_baseline.predict_proba(X_train_scaled)[:, 1]
train_acc_bl = accuracy_score(y_train, y_train_pred_bl)
train_auc_bl = roc_auc_score(y_train, y_train_prob_bl)

# Test metrics
y_test_pred_bl = dt_baseline.predict(X_test_scaled)
y_test_prob_bl = dt_baseline.predict_proba(X_test_scaled)[:, 1]
test_acc_bl = accuracy_score(y_test, y_test_pred_bl)
test_auc_bl = roc_auc_score(y_test, y_test_prob_bl)

print(f"\n--- Decision Tree Baseline ---")
print(f"   Training Accuracy: {train_acc_bl:.4f}")
print(f"   Test Accuracy:     {test_acc_bl:.4f}")
print(f"   Test ROC-AUC:      {test_auc_bl:.4f}")
print(f"\n   Tree depth:        {dt_baseline.get_depth()}")
print(f"   Number of leaves:  {dt_baseline.get_n_leaves()}")

if train_acc_bl == 1.0 and test_acc_bl < train_acc_bl:
    print("\n   [!] OVERFITTING DETECTED: Perfect training accuracy but lower test accuracy")
    print("       The tree has memorised the training data (each leaf may contain a single sample)")

# ============================================================
# STEP 2: Controlled Decision Tree
# ============================================================
print("\n" + "=" * 70)
print("  STEP 2: Controlled Decision Tree")
print("=" * 70)

dt_controlled = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    random_state=42
)
dt_controlled.fit(X_train_scaled, y_train)

# Training metrics
y_train_pred_ct = dt_controlled.predict(X_train_scaled)
y_train_prob_ct = dt_controlled.predict_proba(X_train_scaled)[:, 1]
train_acc_ct = accuracy_score(y_train, y_train_pred_ct)
train_auc_ct = roc_auc_score(y_train, y_train_prob_ct)

# Test metrics
y_test_pred_ct = dt_controlled.predict(X_test_scaled)
y_test_prob_ct = dt_controlled.predict_proba(X_test_scaled)[:, 1]
test_acc_ct = accuracy_score(y_test, y_test_pred_ct)
test_auc_ct = roc_auc_score(y_test, y_test_prob_ct)

print(f"\n--- Controlled Decision Tree (max_depth=5, min_samples_split=20) ---")
print(f"   Training Accuracy: {train_acc_ct:.4f}")
print(f"   Test Accuracy:     {test_acc_ct:.4f}")
print(f"   Test ROC-AUC:      {test_auc_ct:.4f}")
print(f"\n   Tree depth:        {dt_controlled.get_depth()}")
print(f"   Number of leaves:  {dt_controlled.get_n_leaves()}")

# Comparison
print(f"\n--- Baseline vs Controlled Comparison ---")
comparison_dt = pd.DataFrame({
    "Model": ["DT Baseline (default)", "DT Controlled (depth=5, split=20)"],
    "Train Accuracy": [train_acc_bl, train_acc_ct],
    "Test Accuracy": [test_acc_bl, test_acc_ct],
    "Test ROC-AUC": [test_auc_bl, test_auc_ct],
    "Tree Depth": [dt_baseline.get_depth(), dt_controlled.get_depth()],
    "Leaves": [dt_baseline.get_n_leaves(), dt_controlled.get_n_leaves()]
})
print(comparison_dt.to_string(index=False))

# ============================================================
# STEP 3: Gini vs Entropy
# ============================================================
print("\n" + "=" * 70)
print("  STEP 3: Gini vs Entropy Comparison")
print("=" * 70)

# Gini
dt_gini = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42)
dt_gini.fit(X_train_scaled, y_train)
y_test_pred_gini = dt_gini.predict(X_test_scaled)
y_test_prob_gini = dt_gini.predict_proba(X_test_scaled)[:, 1]
test_acc_gini = accuracy_score(y_test, y_test_pred_gini)
test_auc_gini = roc_auc_score(y_test, y_test_prob_gini)

# Entropy
dt_entropy = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42)
dt_entropy.fit(X_train_scaled, y_train)
y_test_pred_ent = dt_entropy.predict(X_test_scaled)
y_test_prob_ent = dt_entropy.predict_proba(X_test_scaled)[:, 1]
test_acc_ent = accuracy_score(y_test, y_test_pred_ent)
test_auc_ent = roc_auc_score(y_test, y_test_prob_ent)

print(f"\n--- Gini vs Entropy (max_depth=5) ---")
gini_ent_df = pd.DataFrame({
    "Criterion": ["Gini", "Entropy"],
    "Test Accuracy": [test_acc_gini, test_acc_ent],
    "Test ROC-AUC": [test_auc_gini, test_auc_ent]
})
print(gini_ent_df.to_string(index=False))

if abs(test_auc_gini - test_auc_ent) < 0.01:
    print("\n   [NOTE] Gini and Entropy perform similarly on this dataset.")
    print("          Gini is computationally faster (no log calculation).")
else:
    winner = "Gini" if test_auc_gini > test_auc_ent else "Entropy"
    print(f"\n   [NOTE] {winner} performs better by {abs(test_auc_gini - test_auc_ent):.4f} AUC.")

# ============================================================
# STEP 4: Random Forest
# ============================================================
print("\n" + "=" * 70)
print("  STEP 4: Random Forest")
print("=" * 70)

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf.fit(X_train_scaled, y_train)

# Training metrics
y_train_pred_rf = rf.predict(X_train_scaled)
y_train_prob_rf = rf.predict_proba(X_train_scaled)[:, 1]
train_acc_rf = accuracy_score(y_train, y_train_pred_rf)
train_auc_rf = roc_auc_score(y_train, y_train_prob_rf)

# Test metrics
y_test_pred_rf = rf.predict(X_test_scaled)
y_test_prob_rf = rf.predict_proba(X_test_scaled)[:, 1]
test_acc_rf = accuracy_score(y_test, y_test_pred_rf)
test_auc_rf = roc_auc_score(y_test, y_test_prob_rf)

print(f"\n--- Random Forest (n_estimators=100, max_depth=10) ---")
print(f"   Training Accuracy: {train_acc_rf:.4f}")
print(f"   Test Accuracy:     {test_acc_rf:.4f}")
print(f"   Test ROC-AUC:      {test_auc_rf:.4f}")

# Feature Importance
feat_imp = pd.DataFrame({
    "Feature": X_train_scaled.columns,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)

print(f"\n--- Top 5 Feature Importances ---")
print(feat_imp.head(5).to_string(index=False))

# Feature Importance Plot
fig, ax = plt.subplots(figsize=(10, 6))
colors = sns.color_palette("viridis", n_colors=len(feat_imp))
bars = ax.barh(
    feat_imp["Feature"][::-1],
    feat_imp["Importance"][::-1],
    color=colors
)
ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Random Forest - Feature Importance", fontsize=14, fontweight="bold")
ax.tick_params(axis="y", labelsize=10)

# Add value labels on bars
for bar, val in zip(bars, feat_imp["Importance"][::-1]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("images/feature_importance.png", bbox_inches="tight")
plt.close()
print("\n   -> Saved: images/feature_importance.png")

# ============================================================
# STEP 4A: Gradient Boosting
# ============================================================
print("\n" + "=" * 70)
print("  STEP 4A: Gradient Boosting")
print("=" * 70)

gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
gb.fit(X_train_scaled, y_train)

# Training metrics
y_train_pred_gb = gb.predict(X_train_scaled)
y_train_prob_gb = gb.predict_proba(X_train_scaled)[:, 1]
train_acc_gb = accuracy_score(y_train, y_train_pred_gb)
train_auc_gb = roc_auc_score(y_train, y_train_prob_gb)

# Test metrics
y_test_pred_gb = gb.predict(X_test_scaled)
y_test_prob_gb = gb.predict_proba(X_test_scaled)[:, 1]
test_acc_gb = accuracy_score(y_test, y_test_pred_gb)
test_auc_gb = roc_auc_score(y_test, y_test_prob_gb)

print(f"\n--- Gradient Boosting (n_estimators=100, lr=0.1, max_depth=3) ---")
print(f"   Training Accuracy: {train_acc_gb:.4f}")
print(f"   Test Accuracy:     {test_acc_gb:.4f}")
print(f"   Test ROC-AUC:      {test_auc_gb:.4f}")

# ============================================================
# STEP 4B: Feature Ablation Study
# ============================================================
print("\n" + "=" * 70)
print("  STEP 4B: Feature Ablation Study")
print("=" * 70)

# Identify 5 lowest importance features
bottom_5 = feat_imp.tail(5)["Feature"].tolist()
print(f"\n   5 Lowest-Importance Features: {bottom_5}")

# Remove those features
X_train_reduced = X_train_scaled.drop(columns=bottom_5)
X_test_reduced = X_test_scaled.drop(columns=bottom_5)
print(f"   Reduced feature set: {X_train_reduced.shape[1]} features (from {X_train_scaled.shape[1]})")

# Train RF with identical hyperparameters
rf_reduced = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf_reduced.fit(X_train_reduced, y_train)

# Test metrics for reduced model
y_test_prob_rf_red = rf_reduced.predict_proba(X_test_reduced)[:, 1]
test_auc_rf_reduced = roc_auc_score(y_test, y_test_prob_rf_red)

# Full model AUC (already computed)
test_auc_rf_full = test_auc_rf

print(f"\n--- Feature Ablation Comparison ---")
ablation_df = pd.DataFrame({
    "Model": ["Full Model (all features)", "Reduced Model (top features only)"],
    "Num Features": [X_train_scaled.shape[1], X_train_reduced.shape[1]],
    "Test ROC-AUC": [test_auc_rf_full, test_auc_rf_reduced]
})
print(ablation_df.to_string(index=False))

auc_diff = test_auc_rf_full - test_auc_rf_reduced
if abs(auc_diff) < 0.01:
    print(f"\n   [RESULT] Removing 5 low-importance features had minimal impact (AUC diff = {auc_diff:.4f})")
    print("            The top features carry most of the predictive signal.")
elif auc_diff > 0:
    print(f"\n   [RESULT] Removing features decreased AUC by {auc_diff:.4f}")
else:
    print(f"\n   [RESULT] Removing features actually improved AUC by {abs(auc_diff):.4f}")
    print("            The removed features may have been adding noise.")

# ============================================================
# STEP 5: Cross Validation
# ============================================================
print("\n" + "=" * 70)
print("  STEP 5: Stratified Cross Validation (5-Fold)")
print("=" * 70)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Models to evaluate
models_cv = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Controlled DT": DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
}

cv_results = []
print(f"\n{'Model':<25} {'Mean AUC':>10} {'Std':>10}")
print("-" * 47)

for name, model in models_cv.items():
    scores = cross_val_score(
        model, X_train_scaled, y_train,
        cv=skf, scoring="roc_auc"
    )
    mean_auc = scores.mean()
    std_auc = scores.std()
    cv_results.append({
        "Model": name,
        "Mean AUC": round(mean_auc, 4),
        "Std Dev": round(std_auc, 4)
    })
    print(f"   {name:<25} {mean_auc:>8.4f}   {std_auc:>8.4f}")

cv_df = pd.DataFrame(cv_results)
print(f"\n--- Cross Validation Comparison Table ---")
print(cv_df.to_string(index=False))

best_cv_model = cv_df.loc[cv_df["Mean AUC"].idxmax()]
print(f"\n   [BEST] {best_cv_model['Model']} (Mean AUC = {best_cv_model['Mean AUC']:.4f})")

# ============================================================
# STEP 6: GridSearchCV
# ============================================================
print("\n" + "=" * 70)
print("  STEP 6: GridSearchCV with Pipeline")
print("=" * 70)

# Build Pipeline
pipe = Pipeline([
    ("simpleimputer", SimpleImputer(strategy="median")),
    ("standardscaler", StandardScaler()),
    ("randomforestclassifier", RandomForestClassifier(random_state=42))
])

# Parameter Grid
param_grid = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [5, 10, None],
    "randomforestclassifier__min_samples_leaf": [1, 5]
}

grid_search = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0
)

# Use raw (unscaled) X_train since pipeline does its own scaling
grid_search.fit(X_train, y_train)

total_configs = len(param_grid["randomforestclassifier__n_estimators"]) * \
                len(param_grid["randomforestclassifier__max_depth"]) * \
                len(param_grid["randomforestclassifier__min_samples_leaf"])

print(f"\n--- GridSearchCV Results ---")
print(f"   Best Parameters: {grid_search.best_params_}")
print(f"   Best AUC Score:  {grid_search.best_score_:.4f}")
print(f"   Total Configurations Tested: {total_configs}")

best_pipeline = grid_search.best_estimator_

# ============================================================
# STEP 7: Manual Learning Curve
# ============================================================
print("\n" + "=" * 70)
print("  STEP 7: Manual Learning Curve")
print("=" * 70)

fractions = [0.20, 0.40, 0.60, 0.80, 1.00]
lc_results = []

for frac in fractions:
    n_samples = int(len(X_train) * frac)
    X_train_frac = X_train.iloc[:n_samples]
    y_train_frac = y_train.iloc[:n_samples]

    # Clone the best pipeline for fresh training
    from sklearn.base import clone
    pipe_clone = clone(best_pipeline)
    pipe_clone.fit(X_train_frac, y_train_frac)

    # Training AUC
    y_train_prob_lc = pipe_clone.predict_proba(X_train_frac)[:, 1]
    train_auc_lc = roc_auc_score(y_train_frac, y_train_prob_lc)

    # Test AUC
    y_test_prob_lc = pipe_clone.predict_proba(X_test)[:, 1]
    test_auc_lc = roc_auc_score(y_test, y_test_prob_lc)

    lc_results.append({
        "Training Fraction": frac,
        "Num Samples": n_samples,
        "Training AUC": round(train_auc_lc, 4),
        "Test AUC": round(test_auc_lc, 4)
    })

lc_df = pd.DataFrame(lc_results)
print(f"\n--- Learning Curve Data ---")
print(lc_df.to_string(index=False))

# Learning Curve Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(lc_df["Training Fraction"], lc_df["Training AUC"],
        "o-", color="#2196F3", linewidth=2.5, markersize=8, label="Training AUC")
ax.plot(lc_df["Training Fraction"], lc_df["Test AUC"],
        "s--", color="#FF5722", linewidth=2.5, markersize=8, label="Test AUC")
ax.fill_between(lc_df["Training Fraction"],
                lc_df["Training AUC"], lc_df["Test AUC"],
                alpha=0.12, color="gray")
ax.set_xlabel("Training Set Fraction", fontsize=12)
ax.set_ylabel("ROC-AUC Score", fontsize=12)
ax.set_title("Learning Curve (Best Pipeline)", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=11)
ax.set_xticks(fractions)
ax.set_xticklabels([f"{int(f*100)}%" for f in fractions])
ax.set_ylim([0.5, 1.05])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("images/learning_curve.png", bbox_inches="tight")
plt.close()
print("\n   -> Saved: images/learning_curve.png")

# ============================================================
# STEP 8: Model Serialization
# ============================================================
print("\n" + "=" * 70)
print("  STEP 8: Model Serialization")
print("=" * 70)

# Save best pipeline
model_path = "best_model.pkl"
joblib.dump(best_pipeline, model_path)
print(f"\n   [SAVE] Best pipeline saved to: {model_path}")
print(f"   File size: {os.path.getsize(model_path) / 1024:.1f} KB")

# Load again
loaded_model = joblib.load(model_path)
print(f"   [LOAD] Model loaded successfully from: {model_path}")

# Create two handcrafted samples
# Sample 1: High-performing student
sample_1 = pd.DataFrame({
    "Gender": [1],                    # Male
    "Age": [21.0],
    "Attendance": [90.0],
    "StudyHours": [6.0],
    "AssignmentMarks": [42.0],
    "ExamMarks": [85.0],
    "ProjectMarks": [40.0],
    "Department_Computer Science": [1],
    "Department_Electrical": [0],
    "Department_Electronics": [0],
    "Department_Information Technology": [0],
    "Department_Mechanical": [0],
})

# Sample 2: Average student
sample_2 = pd.DataFrame({
    "Gender": [0],                    # Female
    "Age": [20.0],
    "Attendance": [65.0],
    "StudyHours": [2.0],
    "AssignmentMarks": [25.0],
    "ExamMarks": [50.0],
    "ProjectMarks": [22.0],
    "Department_Computer Science": [0],
    "Department_Electrical": [1],
    "Department_Electronics": [0],
    "Department_Information Technology": [0],
    "Department_Mechanical": [0],
})

samples = pd.concat([sample_1, sample_2], ignore_index=True)
print(f"\n--- Handcrafted Samples ---")
print(samples.to_string(index=False))

# Predict
predictions = loaded_model.predict(samples)
probabilities = loaded_model.predict_proba(samples)[:, 1]

print(f"\n--- Predictions ---")
for i, (pred, prob) in enumerate(zip(predictions, probabilities), 1):
    label = "Above Median" if pred == 1 else "Below/Equal Median"
    print(f"   Sample {i}: Predicted = {pred} ({label}), Probability = {prob:.4f}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 70)
print("  [OK] Part 3 - All steps completed successfully!")
print("=" * 70)
print(f"\nFiles generated:")
print(f"   -> images/feature_importance.png")
print(f"   -> images/learning_curve.png")
print(f"   -> best_model.pkl")
print(f"\nKey Results:")
print(f"   DT Baseline Test Acc:       {test_acc_bl:.4f}")
print(f"   DT Controlled Test Acc:     {test_acc_ct:.4f}")
print(f"   Random Forest Test AUC:     {test_auc_rf:.4f}")
print(f"   Gradient Boosting Test AUC: {test_auc_gb:.4f}")
print(f"   GridSearch Best AUC:        {grid_search.best_score_:.4f}")
print(f"   GridSearch Best Params:     {grid_search.best_params_}")
