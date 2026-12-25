"""
CARDIOINTEL — Advanced Training Pipeline
=========================================
Trains multiple models, performs hyperparameter tuning, generates evaluation
artifacts (confusion matrices, ROC curves, classification reports), SHAP
explanations, and saves the best model + scaler + metadata for the Streamlit app.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load & Preprocess ─────────────────────────────────────────────────────
print("=" * 60)
print("  CARDIOINTEL — Training Pipeline")
print("=" * 60)

df = pd.read_csv("heart_disease_uci.csv")
print(f"\n✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# Binary target: 0 = no disease, 1 = disease (num >= 1)
df["target"] = (df["num"] >= 1).astype(int)
print(f"   Target distribution: {dict(df['target'].value_counts())}")

# Drop id and original target
df.drop(columns=["id", "num"], inplace=True)

# ── Handle missing values ────────────────────────────────────────────────────
numeric_cols = ["trestbps", "chol", "thalch", "oldpeak", "ca"]
for c in numeric_cols:
    df[c] = df[c].fillna(df[c].median())

categorical_cols = ["fbs", "exang", "restecg", "slope", "thal"]
for c in categorical_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

print(f"   Missing values after imputation: {df.isnull().sum().sum()}")
assert df.isnull().sum().sum() == 0, f"Still have NaN: {df.isnull().sum()[df.isnull().sum()>0]}"

# ── Feature Engineering ──────────────────────────────────────────────────────
# Create new clinical features
df["age_group"] = pd.cut(df["age"], bins=[0, 40, 55, 70, 100],
                         labels=["young", "middle", "senior", "elderly"])
df["bp_category"] = pd.cut(df["trestbps"], bins=[0, 120, 140, 160, 300],
                           labels=["normal", "elevated", "high_s1", "high_s2"])
df["chol_category"] = pd.cut(df["chol"], bins=[0, 200, 240, 600],
                             labels=["desirable", "borderline", "high"])
df["hr_reserve"] = 220 - df["age"] - df["thalch"]  # Heart rate reserve proxy

# One-hot encode all categoricals
cat_encode = ["cp", "restecg", "slope", "thal", "sex", "dataset", "fbs", "exang",
              "age_group", "bp_category", "chol_category"]
df = pd.get_dummies(df, columns=cat_encode, drop_first=True)

# Separate features and target
y = df["target"]
X = df.drop(columns=["target"])

feature_names = list(X.columns)
print(f"   Total features after engineering: {len(feature_names)}")

# ── 2. Split & Scale ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n📊 Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── 3. Model Training & Hyperparameter Tuning ───────────────────────────────
print("\n🔧 Training models with hyperparameter tuning...\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {}

# Logistic Regression
print("  → Logistic Regression...")
lr_params = {"C": [0.01, 0.1, 1, 10], "penalty": ["l2"]}
lr_grid = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42),
                       lr_params, cv=cv, scoring="f1", n_jobs=-1)
lr_grid.fit(X_train_scaled, y_train)
models["Logistic Regression"] = lr_grid.best_estimator_
print(f"    Best params: {lr_grid.best_params_}  |  CV F1: {lr_grid.best_score_:.4f}")

# SVM
print("  → SVM...")
svm_params = {"C": [0.1, 1, 10], "kernel": ["rbf"], "gamma": ["scale", "auto"]}
svm_grid = GridSearchCV(SVC(probability=True, random_state=42),
                        svm_params, cv=cv, scoring="f1", n_jobs=-1)
svm_grid.fit(X_train_scaled, y_train)
models["SVM"] = svm_grid.best_estimator_
print(f"    Best params: {svm_grid.best_params_}  |  CV F1: {svm_grid.best_score_:.4f}")

# Random Forest
print("  → Random Forest...")
rf_params = {"n_estimators": [100, 200], "max_depth": [5, 10, None],
             "min_samples_split": [2, 5]}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42),
                       rf_params, cv=cv, scoring="f1", n_jobs=-1)
rf_grid.fit(X_train_scaled, y_train)
models["Random Forest"] = rf_grid.best_estimator_
print(f"    Best params: {rf_grid.best_params_}  |  CV F1: {rf_grid.best_score_:.4f}")

# Gradient Boosting
print("  → Gradient Boosting...")
gb_params = {"n_estimators": [100, 200], "max_depth": [3, 5],
             "learning_rate": [0.05, 0.1, 0.2]}
gb_grid = GridSearchCV(GradientBoostingClassifier(random_state=42),
                       gb_params, cv=cv, scoring="f1", n_jobs=-1)
gb_grid.fit(X_train_scaled, y_train)
models["Gradient Boosting"] = gb_grid.best_estimator_
print(f"    Best params: {gb_grid.best_params_}  |  CV F1: {gb_grid.best_score_:.4f}")

# ── 4. Evaluate All Models ───────────────────────────────────────────────────
print("\n📈 Evaluating on test set...\n")

results = []
all_fpr, all_tpr, all_auc = {}, {}, {}

for name, mdl in models.items():
    y_pred = mdl.predict(X_test_scaled)
    y_proba = mdl.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    all_fpr[name] = fpr
    all_tpr[name] = tpr
    all_auc[name] = auc

    results.append({
        "Model": name, "Accuracy": round(acc, 4), "Precision": round(prec, 4),
        "Recall": round(rec, 4), "F1": round(f1, 4), "AUC": round(auc, 4)
    })
    print(f"  {name:25s} → Acc: {acc:.3f}  Prec: {prec:.3f}  Rec: {rec:.3f}  F1: {f1:.3f}  AUC: {auc:.3f}")

results_df = pd.DataFrame(results)

# Pick best model by F1
best_name = results_df.loc[results_df["F1"].idxmax(), "Model"]
best_model = models[best_name]
print(f"\n🏆 Best model: {best_name}")

# ── 5. Ensemble (Voting Classifier) ─────────────────────────────────────────
print("\n🤝 Building Ensemble (Soft Voting)...")
ensemble = VotingClassifier(
    estimators=[(n.lower().replace(" ", "_"), m) for n, m in models.items()],
    voting="soft"
)
ensemble.fit(X_train_scaled, y_train)

y_pred_ens = ensemble.predict(X_test_scaled)
y_proba_ens = ensemble.predict_proba(X_test_scaled)[:, 1]
ens_acc = accuracy_score(y_test, y_pred_ens)
ens_prec = precision_score(y_test, y_pred_ens)
ens_rec = recall_score(y_test, y_pred_ens)
ens_f1 = f1_score(y_test, y_pred_ens)
ens_auc = roc_auc_score(y_test, y_proba_ens)

fpr_e, tpr_e, _ = roc_curve(y_test, y_proba_ens)
all_fpr["Ensemble"] = fpr_e
all_tpr["Ensemble"] = tpr_e
all_auc["Ensemble"] = ens_auc

results.append({
    "Model": "Ensemble (Voting)", "Accuracy": round(ens_acc, 4),
    "Precision": round(ens_prec, 4), "Recall": round(ens_rec, 4),
    "F1": round(ens_f1, 4), "AUC": round(ens_auc, 4)
})
results_df = pd.DataFrame(results)
print(f"  Ensemble → Acc: {ens_acc:.3f}  Prec: {ens_prec:.3f}  Rec: {ens_rec:.3f}  F1: {ens_f1:.3f}  AUC: {ens_auc:.3f}")

# Decide final model — use ensemble if it beats the best individual
if ens_f1 >= results_df[results_df["Model"] != "Ensemble (Voting)"]["F1"].max():
    final_model = ensemble
    final_name = "Ensemble (Voting)"
    print(f"\n✅ Final model selected: Ensemble (Voting)")
else:
    final_model = best_model
    final_name = best_name
    print(f"\n✅ Final model selected: {best_name}")

# ── 6. Generate Evaluation Plots ─────────────────────────────────────────────
os.makedirs("assets", exist_ok=True)

# 6a. ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"]
for i, (name, fpr) in enumerate(all_fpr.items()):
    ax.plot(fpr, all_tpr[name], color=colors[i % len(colors)],
            label=f"{name} (AUC={all_auc[name]:.3f})", linewidth=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("assets/roc_curves.png", dpi=150)
plt.close()
print("\n📊 Saved: assets/roc_curves.png")

# 6b. Confusion Matrix for final model
y_pred_final = final_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_final)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
ax.set_title(f"Confusion Matrix — {final_name}", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("assets/confusion_matrix.png", dpi=150)
plt.close()
print("📊 Saved: assets/confusion_matrix.png")

# 6c. Feature Importance (for tree-based final model or fallback to best_model)
# Use a tree-based model for feature importances (GB or RF, not SVM)
imp_model = models.get("Gradient Boosting", models.get("Random Forest", best_model))
if hasattr(imp_model, "feature_importances_"):
    importances = imp_model.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#e74c3c")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title("Top 15 Feature Importances", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets/feature_importance.png", dpi=150)
    plt.close()
    print("📊 Saved: assets/feature_importance.png")

# 6d. Model Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 5))
metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
x = np.arange(len(results_df))
width = 0.15
for i, m in enumerate(metrics):
    ax.bar(x + i * width, results_df[m], width, label=m)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(results_df["Model"], rotation=15, ha="right")
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Score")
ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("assets/model_comparison.png", dpi=150)
plt.close()
print("📊 Saved: assets/model_comparison.png")

# ── 7. SHAP Explanations ────────────────────────────────────────────────────
try:
    import shap
    print("\n🔍 Generating SHAP explanations...")
    # Use the best individual tree-based model for SHAP
    # Use a tree-based model for SHAP (GB or RF, not SVM)
    shap_model = models.get("Gradient Boosting", models.get("Random Forest", best_model))
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_test_scaled)

    # For binary classifiers shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X_test_scaled, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("assets/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 Saved: assets/shap_summary.png")

    # Save shap values for per-prediction waterfall in the app
    joblib.dump(explainer, "shap_explainer.pkl")
    print("📦 Saved: shap_explainer.pkl")
except ImportError:
    print("⚠️  shap not installed — skipping SHAP plots (pip install shap)")
except Exception as e:
    print(f"⚠️  SHAP generation failed: {e}")

# ── 8. Save Artifacts ────────────────────────────────────────────────────────
print("\n💾 Saving model artifacts...")

joblib.dump(final_model, "heart_model.pkl")
# Save a tree-based model for feature importances in the app
tree_model = models.get("Gradient Boosting", models.get("Random Forest"))
joblib.dump(tree_model, "best_individual_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save metadata for the app
metadata = {
    "final_model": final_name,
    "best_individual": best_name,
    "feature_names": feature_names,
    "results": results,
    "train_size": int(X_train.shape[0]),
    "test_size": int(X_test.shape[0]),
    "n_features": len(feature_names),
    "dataset_rows": int(df.shape[0]),
    "trained_at": datetime.now().isoformat(),
    "classification_report": classification_report(y_test, y_pred_final, output_dict=True)
}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

results_df.to_csv("assets/model_results.csv", index=False)

print(f"\n{'=' * 60}")
print(f"  ✅ Training complete!")
print(f"  📦 Model: {final_name}")
print(f"  📊 Test F1: {results_df[results_df['Model']==final_name.replace('Ensemble (Voting)','Ensemble (Voting)')]['F1'].values[0]:.4f}")
print(f"  📁 Artifacts saved to ./assets/")
print(f"{'=' * 60}")
