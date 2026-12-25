# 🫀 CARDIOINTEL — Heart Disease Prediction Intelligence System

> **Advanced ML-powered heart disease risk prediction with SHAP explainability, ensemble modeling, and personalized health recommendations.**

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-Academic-green)

---

## 📸 Features

| Feature | Description |
|---------|-------------|
| 🩺 **Risk Prediction** | Real-time heart disease probability with 4-tier risk classification |
| 🤝 **Ensemble Model** | Soft voting classifier (LR + SVM + RF + GB) — **F1: 0.887, AUC: 0.928** |
| 🔍 **SHAP Explainability** | Global & per-prediction feature importance explanations |
| 💊 **Health Recommendations** | Personalized clinical advice based on patient parameters |
| 📊 **Model Dashboard** | Interactive radar charts, ROC curves, confusion matrices |
| 🔬 **Data Explorer** | Interactive histograms, scatter plots, correlation heatmaps |
| 📋 **Patient History** | Session-based tracking with CSV export |
| 🎨 **Modern UI** | Gradient branding, animated gauges, dark-theme optimized |

---

## 🏗️ Architecture

```
CARDIOINTEL v2.0
├── Data Layer
│   ├── UCI Heart Disease Dataset (920 patients, 4 centers)
│   ├── Missing value imputation (median/mode)
│   └── Feature engineering (age groups, BP/chol categories, HR reserve)
├── Model Layer
│   ├── Logistic Regression (GridSearchCV tuned)
│   ├── SVM with RBF kernel (GridSearchCV tuned)
│   ├── Random Forest (GridSearchCV tuned)
│   ├── Gradient Boosting (GridSearchCV tuned)
│   └── Ensemble — Soft Voting (final model)
└── Presentation Layer
    ├── Streamlit dashboard (5 tabs)
    ├── Plotly interactive visualizations
    ├── SHAP explainability engine
    └── Personalized recommendation engine
```

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| Logistic Regression | 0.859 | 0.845 | 0.912 | 0.877 | 0.914 |
| SVM | 0.859 | 0.839 | 0.922 | 0.879 | 0.922 |
| Random Forest | 0.842 | 0.841 | 0.882 | 0.861 | 0.917 |
| Gradient Boosting | 0.853 | 0.857 | 0.882 | 0.870 | 0.920 |
| **Ensemble (Voting)** | **0.870** | **0.855** | **0.922** | **0.887** | **0.928** |

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone https://github.com/tribhuvan-labs/CardioIntel.git
cd CardioIntel
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```
This runs the full pipeline: preprocessing → feature engineering → hyperparameter tuning → ensemble building → evaluation plots → SHAP analysis.

### 3. Launch the App
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 📁 Project Structure

```
CardioIntel/
├── app.py                              # Streamlit dashboard (5 tabs)
├── train_model.py                      # Complete training pipeline
├── CARDIOINTEL_v2.ipynb                # Google Colab / Jupyter notebook
├── heart_disease_uci.csv               # UCI Heart Disease dataset (920 records)
├── heart_model.pkl                     # Trained Soft-Voting Ensemble model
├── best_individual_model.pkl           # Gradient Boosting model (feature importances)
├── scaler.pkl                          # StandardScaler (30 features)
├── shap_explainer.pkl                  # SHAP TreeExplainer
├── model_metadata.json                 # Training results & feature names
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── CardioIntel_Mini_Project_Report.pdf # B.Tech Mini Project Report
├── CardioIntel_Presentation.pptx       # Mini Project Presentation (PPTX)
├── CardioIntel_Presentation.pdf        # Mini Project Presentation (PDF)
└── assets/
    ├── roc_curves.png                  # ROC curves for all models
    ├── confusion_matrix.png            # Confusion matrix
    ├── feature_importance.png          # Top 15 feature importances
    ├── model_comparison.png            # Model comparison bar chart
    ├── shap_summary.png                # SHAP summary plot
    └── model_results.csv               # Results table
```

---

## 📋 Dataset

- **Source:** [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Centers:** Cleveland, Hungary, Switzerland, VA Long Beach
- **Records:** 920 patients
- **Features:** 13 clinical attributes + 17 engineered features
- **Target:** Binary (0 = No Disease, 1 = Heart Disease)

---

## ⚠️ Disclaimer

> **This is an academic research project.** CARDIOINTEL is NOT a medical diagnostic tool and should NOT be used to make clinical decisions. Always consult a qualified healthcare professional for medical advice.

---

## 🛠️ Tech Stack

- **Python 3.9+** — Core language
- **Scikit-learn** — ML models & preprocessing
- **Streamlit** — Interactive web dashboard
- **Plotly** — Rich visualizations & gauges
- **SHAP** — Model explainability
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Static plots

---

*Built with ❤️ — CARDIOINTEL v2.0*
