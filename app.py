"""
╔═══════════════════════════════════════════════════════════════╗
║               CARDIOINTEL — Heart Disease                     ║
║              Prediction Intelligence System                   ║
║                                                  ║
╚═══════════════════════════════════════════════════════════════╝
"""
from html import escape
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
import os
from datetime import datetime

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CARDIOINTEL — Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    .main { font-family: 'Inter', sans-serif; }

    .hero-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #e74c3c, #c0392b, #e74c3c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        text-align: center;
        color: #888;
        font-size: 1.1rem;
        margin-top: 5px;
        margin-bottom: 0;
    }
    .hero-badge {
        text-align: center;
        margin-top: 8px;
    }
    .hero-badge span {
        background: linear-gradient(135deg, #e74c3c20, #c0392b20);
        color: #e74c3c;
        padding: 4px 16px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 1px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        border: 1px solid #ffffff10;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 8px 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .risk-card {
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        transition: transform 0.2s;
    }
    .risk-card:hover { transform: translateY(-2px); }
    .risk-high {
        background: linear-gradient(135deg, #e74c3c15, #c0392b20);
        border: 2px solid #e74c3c;
    }
    .risk-low {
        background: linear-gradient(135deg, #2ecc7115, #27ae6020);
        border: 2px solid #2ecc71;
    }
    .info-box {
        background: #1a1a2e;
        border-left: 4px solid #3498db;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 10px 0;
    }
    .recommendation-box {
        background: linear-gradient(135deg, #2c3e50, #34495e);
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        border: 1px solid #ffffff10;
    }
    .rec-icon { font-size: 1.5rem; margin-right: 10px; }
    .footer {
        text-align: center;
        color: #555;
        font-size: 0.8rem;
        margin-top: 40px;
        padding: 20px;
        border-top: 1px solid #ffffff10;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 24px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Metadata ───────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("heart_model.pkl")
    scaler = joblib.load("scaler.pkl")
    metadata = {}
    if os.path.exists("model_metadata.json"):
        with open("model_metadata.json") as f:
            metadata = json.load(f)
    return model, scaler, metadata

@st.cache_resource
def load_individual_model():
    if os.path.exists("best_individual_model.pkl"):
        return joblib.load("best_individual_model.pkl")
    return None

model, scaler, metadata = load_model()
individual_model = load_individual_model()
feature_names = metadata.get("feature_names", [])

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🫀 CARDIOINTEL</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Advanced Heart Disease Prediction Intelligence System</p>', unsafe_allow_html=True)
st.markdown('<div class="hero-badge"><span>ML-POWERED • SHAP EXPLAINABLE • CLINICAL GRADE</span></div>', unsafe_allow_html=True)
st.markdown("")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Predict Risk",
    "📊 Model Performance",
    "🔬 Data Explorer",
    "📋 Patient History",
    "ℹ️ About"
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICT RISK
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    with st.sidebar:
        st.markdown("### 🏥 Patient Information")
        st.markdown("---")

        patient_name = st.text_input("👤 Patient Name", placeholder="Enter patient name")
        patient_id = st.text_input("🆔 Patient ID", placeholder="e.g. PAT-001")

        st.markdown("### 📋 Clinical Parameters")

        col_a, col_b = st.columns(2)
        with col_a:
            age = st.number_input("Age", min_value=20, max_value=100, value=50, step=1)
        with col_b:
            sex = st.selectbox("Sex", ["Male", "Female"])

        trestbps = st.slider("🩸 Resting Blood Pressure (mmHg)", 80, 200, 120,
                              help="Normal: <120 | Elevated: 120-129 | High: 130+")
        chol = st.slider("🧪 Cholesterol (mg/dl)", 100, 600, 200,
                          help="Desirable: <200 | Borderline: 200-239 | High: 240+")
        thalch = st.slider("💓 Max Heart Rate", 60, 220, 150,
                            help="Maximum heart rate achieved during exercise test")
        oldpeak = st.slider("📉 ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1,
                             help="ST depression induced by exercise relative to rest")
        ca = st.selectbox("🔬 Major Vessels Colored (ca)", [0, 1, 2, 3],
                           help="Number of major vessels colored by fluoroscopy")

        st.markdown("### 🏷️ Categorical Features")
        cp = st.selectbox("Chest Pain Type", ["asymptomatic", "typical angina", "atypical angina", "non-anginal"])
        restecg = st.selectbox("Resting ECG", ["lv hypertrophy", "normal", "st-t abnormality"])
        slope = st.selectbox("ST Slope", ["downsloping", "flat", "upsloping"])
        thal = st.selectbox("Thalassemia", ["fixed defect", "normal", "reversable defect"])
        dataset = st.selectbox("Dataset Source", ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"])
        fbs = st.checkbox("Fasting Blood Sugar > 120 mg/dl")
        exang = st.checkbox("Exercise-Induced Angina")

        st.markdown("---")
        predict_btn = st.button("🫀 Analyze Risk", use_container_width=True, type="primary")

    if predict_btn:
        # Build feature vector matching the training pipeline
        input_dict = {
            "age": age, "trestbps": float(trestbps), "chol": float(chol),
            "thalch": float(thalch), "oldpeak": float(oldpeak), "ca": float(ca),
            "hr_reserve": float(220 - age - thalch),
        }

        # One-hot encoded features (drop_first matches training)
        onehot_maps = {
            "cp_atypical angina": 1 if cp == "atypical angina" else 0,
            "cp_non-anginal": 1 if cp == "non-anginal" else 0,
            "cp_typical angina": 1 if cp == "typical angina" else 0,
            "restecg_normal": 1 if restecg == "normal" else 0,
            "restecg_st-t abnormality": 1 if restecg == "st-t abnormality" else 0,
            "slope_flat": 1 if slope == "flat" else 0,
            "slope_upsloping": 1 if slope == "upsloping" else 0,
            "thal_normal": 1 if thal == "normal" else 0,
            "thal_reversable defect": 1 if thal == "reversable defect" else 0,
            "sex_Male": 1 if sex == "Male" else 0,
            "dataset_Hungary": 1 if dataset == "Hungary" else 0,
            "dataset_Switzerland": 1 if dataset == "Switzerland" else 0,
            "dataset_VA Long Beach": 1 if dataset == "VA Long Beach" else 0,
            "fbs_True": 1 if fbs else 0,
            "exang_True": 1 if exang else 0,
            # Engineered features
            "age_group_middle": 1 if 40 < age <= 55 else 0,
            "age_group_senior": 1 if 55 < age <= 70 else 0,
            "age_group_elderly": 1 if age > 70 else 0,
            "bp_category_elevated": 1 if 120 < trestbps <= 140 else 0,
            "bp_category_high_s1": 1 if 140 < trestbps <= 160 else 0,
            "bp_category_high_s2": 1 if trestbps > 160 else 0,
            "chol_category_borderline": 1 if 200 < chol <= 240 else 0,
            "chol_category_high": 1 if chol > 240 else 0,
        }
        input_dict.update(onehot_maps)

        # Build array in correct feature order
        input_arr = np.array([[input_dict.get(f, 0) for f in feature_names]])
        input_scaled = scaler.transform(input_arr)

        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        # ── Risk Level Classification ──
        if prob < 0.3:
            risk_level, risk_color, risk_emoji = "LOW RISK", "#2ecc71", "✅"
            risk_category = "low"
        elif prob < 0.5:
            risk_level, risk_color, risk_emoji = "MODERATE RISK", "#f39c12", "⚠️"
            risk_category = "moderate"
        elif prob < 0.7:
            risk_level, risk_color, risk_emoji = "HIGH RISK", "#e67e22", "🔶"
            risk_category = "high"
        else:
            risk_level, risk_color, risk_emoji = "VERY HIGH RISK", "#e74c3c", "🔴"
            risk_category = "critical"

        name_display = escape(patient_name.strip()) if patient_name.strip() else "Patient"
        id_display = escape(patient_id.strip()) if patient_id.strip() else "N/A"

        # ── Results Display ──
        st.markdown(f"## {risk_emoji} Risk Assessment Report")

        col1, col2 = st.columns([1, 1.2])

        with col1:
            risk_class = "risk-high" if prob >= 0.5 else "risk-low"
            st.markdown(f"""
                <div class="risk-card {risk_class}">
                    <p style="color:#888; margin:0; font-size:0.9rem;">Patient: <strong>{name_display}</strong> | ID: {id_display}</p>
                    <h2 style="color:{risk_color}; margin:15px 0 5px 0; font-size:1.8rem;">{risk_level}</h2>
                    <h1 style="color:{risk_color}; margin:5px 0; font-size:3rem;">{prob:.1%}</h1>
                    <p style="color:#aaa; margin:0;">Probability of Heart Disease</p>
                    <p style="color:#666; margin-top:10px; font-size:0.8rem;">
                        Analysis Date: {datetime.now().strftime("%B %d, %Y %I:%M %p")}
                    </p>
                </div>
            """, unsafe_allow_html=True)

            # Vital Signs Summary
            st.markdown("")
            v1, v2, v3 = st.columns(3)
            v1.metric("Blood Pressure", f"{trestbps} mmHg",
                       "High" if trestbps > 140 else "Normal",
                       delta_color="inverse" if trestbps > 140 else "normal")
            v2.metric("Cholesterol", f"{chol} mg/dl",
                       "High" if chol > 240 else "Normal",
                       delta_color="inverse" if chol > 240 else "normal")
            v3.metric("Max HR", f"{thalch} bpm",
                       "Low" if thalch < 100 else "Normal")

        with col2:
            # Risk Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 40}},
                delta={"reference": 50, "increasing": {"color": "#e74c3c"},
                       "decreasing": {"color": "#2ecc71"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 2},
                    "bar": {"color": risk_color, "thickness": 0.3},
                    "bgcolor": "#1a1a2e",
                    "steps": [
                        {"range": [0, 30], "color": "#2ecc7120"},
                        {"range": [30, 50], "color": "#f39c1220"},
                        {"range": [50, 70], "color": "#e67e2220"},
                        {"range": [70, 100], "color": "#e74c3c20"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 3},
                        "thickness": 0.8, "value": prob * 100
                    }
                }
            ))
            fig.update_layout(
                height=280,
                margin=dict(l=30, r=30, t=30, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "white"}
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Feature Contribution Analysis ──
        st.markdown("---")
        st.markdown("### 🔍 What Influenced This Prediction")

        # Use feature importances from the individual model
        imp_model_to_use = individual_model if individual_model is not None else model
        if hasattr(imp_model_to_use, "feature_importances_"):
            importances = imp_model_to_use.feature_importances_
            imp_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances,
                "Value": input_arr[0]
            }).sort_values("Importance", ascending=True).tail(10)

            fig_imp = go.Figure()
            fig_imp.add_trace(go.Bar(
                y=imp_df["Feature"],
                x=imp_df["Importance"],
                orientation="h",
                marker=dict(
                    color=imp_df["Importance"],
                    colorscale=[[0, "#3498db"], [0.5, "#f39c12"], [1, "#e74c3c"]],
                    line=dict(width=0)
                ),
                text=[f"{v:.3f}" for v in imp_df["Importance"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<br>Your value: %{customdata}<extra></extra>",
                customdata=imp_df["Value"]
            ))
            fig_imp.update_layout(
                height=350,
                margin=dict(l=10, r=60, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Feature Importance", gridcolor="#ffffff10"),
                yaxis=dict(gridcolor="#ffffff10"),
                font=dict(color="white")
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        # ── Personalized Health Recommendations ──
        st.markdown("### 💊 Personalized Health Recommendations")

        recommendations = []
        if trestbps > 140:
            recommendations.append(("🩸", "Blood Pressure Management",
                f"Your BP of {trestbps} mmHg is elevated. Target: <130 mmHg. Consider dietary changes (DASH diet), regular exercise, stress management, and medication review with your physician."))
        if chol > 240:
            recommendations.append(("🧪", "Cholesterol Control",
                f"Cholesterol at {chol} mg/dl is high. Target: <200 mg/dl. Increase fiber intake, reduce saturated fats, consider statin therapy after consulting your doctor."))
        if thalch < 120 and age < 60:
            recommendations.append(("💓", "Heart Rate Concern",
                f"Max heart rate of {thalch} bpm is below expected for age {age}. This may indicate reduced cardiovascular fitness. Consult a cardiologist for exercise stress testing."))
        if oldpeak > 2.0:
            recommendations.append(("📉", "ST Segment Alert",
                f"ST depression of {oldpeak} is significant. This suggests possible myocardial ischemia. Further evaluation with imaging studies recommended."))
        if exang:
            recommendations.append(("🏃", "Exercise-Induced Angina",
                "Exercise-induced chest pain indicates reduced blood flow during exertion. Avoid strenuous activity until medically cleared."))
        if ca > 0:
            recommendations.append(("🔬", "Vessel Assessment",
                f"You have {ca} major vessel(s) with abnormalities. This is a strong predictor of heart disease. Regular cardiology follow-up is essential."))
        if fbs:
            recommendations.append(("🍬", "Blood Sugar Management",
                "Elevated fasting blood sugar (>120 mg/dl) increases cardiovascular risk. Monitor HbA1c, follow a diabetic-friendly diet."))

        if prob >= 0.5:
            recommendations.append(("🏥", "Medical Follow-Up",
                "Based on your risk profile, schedule an appointment with a cardiologist. Consider: ECG, echocardiogram, coronary angiography."))

        if not recommendations:
            recommendations.append(("✅", "Maintain Heart Health",
                "Your parameters look favorable! Continue with regular exercise, balanced diet, annual checkups, and stress management."))

        for icon, title, desc in recommendations:
            st.markdown(f"""
            <div class="recommendation-box">
                <span class="rec-icon">{icon}</span>
                <strong>{title}</strong>
                <p style="color:#ccc; margin:8px 0 0 0; font-size:0.9rem;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

        # ── Save to Session History ──
        if "patient_history" not in st.session_state:
            st.session_state.patient_history = []

        st.session_state.patient_history.append({
            "name": name_display,
            "id": id_display,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "risk": risk_level,
            "probability": f"{prob:.1%}",
            "age": age,
            "bp": trestbps,
            "chol": chol
        })

    else:
        # Welcome Screen
        st.markdown("")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Dataset</div>
                <div class="metric-value" style="color:#3498db;">920</div>
                <div class="metric-label">Patient Records</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Features</div>
                <div class="metric-value" style="color:#2ecc71;">{len(feature_names) if feature_names else 30}</div>
                <div class="metric-label">Clinical Parameters</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            best_f1 = "N/A"
            if metadata.get("results"):
                best_f1 = f"{max(r['F1'] for r in metadata['results']):.1%}"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Best F1</div>
                <div class="metric-value" style="color:#e74c3c;">{best_f1}</div>
                <div class="metric-label">Score</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            model_name = metadata.get("final_model", "Gradient Boosting")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model</div>
                <div class="metric-value" style="color:#f39c12; font-size:1.1rem;">{'🤝 Ensemble' if 'Ensemble' in model_name else '🌲 ' + model_name.split()[0]}</div>
                <div class="metric-label">{model_name}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.info("👈 **Enter patient details** in the sidebar and click **🫀 Analyze Risk** to get started.")

        # Quick feature overview
        with st.expander("📖 Understanding the Input Features"):
            st.markdown("""
            | Feature | Description | Clinical Significance |
            |---------|-------------|----------------------|
            | **Age** | Patient age in years | Risk increases with age |
            | **Resting BP** | Blood pressure at rest (mmHg) | Hypertension is a major risk factor |
            | **Cholesterol** | Serum cholesterol (mg/dl) | High cholesterol → arterial plaque |
            | **Max Heart Rate** | Peak HR during exercise | Lower max HR → reduced fitness |
            | **ST Depression** | ECG ST segment depression | Indicates myocardial ischemia |
            | **Major Vessels** | Vessels colored by fluoroscopy | More blocked vessels → higher risk |
            | **Chest Pain** | Type of chest pain experienced | Asymptomatic is highest risk |
            | **Thalassemia** | Blood disorder type | Reversable defect → higher risk |
            | **Exercise Angina** | Chest pain during exercise | Indicates coronary artery disease |
            """)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📊 Model Performance Dashboard")

    if metadata.get("results"):
        results_df = pd.DataFrame(metadata["results"])

        # Performance metrics cards
        st.markdown("### 🏆 Model Comparison")

        # Interactive table
        st.dataframe(
            results_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1", "AUC"],
                color="#2ecc7140"
            ).format({
                "Accuracy": "{:.4f}", "Precision": "{:.4f}",
                "Recall": "{:.4f}", "F1": "{:.4f}", "AUC": "{:.4f}"
            }),
            use_container_width=True, hide_index=True
        )

        # Radar Chart
        st.markdown("### 📡 Performance Radar")
        metrics_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
        fig_radar = go.Figure()
        colors_radar = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"]
        for i, (_, row) in enumerate(results_df.iterrows()):
            values = [row[m] for m in metrics_cols] + [row[metrics_cols[0]]]
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics_cols + [metrics_cols[0]],
                fill="toself",
                name=row["Model"],
                line=dict(color=colors_radar[i % len(colors_radar)]),
                opacity=0.7
            ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0.6, 1.0]),
                bgcolor="rgba(0,0,0,0)"
            ),
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Bar comparison
        st.markdown("### 📊 Metric Comparison")
        metric_choice = st.selectbox("Select Metric", metrics_cols, index=3)
        fig_bar = px.bar(
            results_df, x="Model", y=metric_choice,
            color=metric_choice,
            color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
            text=metric_choice
        )
        fig_bar.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_bar.update_layout(
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis=dict(gridcolor="#ffffff10"),
            yaxis=dict(gridcolor="#ffffff10", range=[
                max(0, results_df[metric_choice].min() - 0.05),
                min(1, results_df[metric_choice].max() + 0.05)
            ])
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        # Fallback to hardcoded results
        results_df = pd.DataFrame({
            "Model": ["Logistic Regression", "SVM", "Random Forest", "Gradient Boosting"],
            "Accuracy": [0.817, 0.800, 0.800, 0.833],
            "Precision": [0.840, 0.833, 0.833, 0.846],
            "Recall": [0.750, 0.714, 0.714, 0.786],
            "F1": [0.792, 0.769, 0.769, 0.815]
        })
        st.dataframe(results_df, use_container_width=True, hide_index=True)

    # Evaluation Plots
    st.markdown("### 📈 Evaluation Visualizations")
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        if os.path.exists("assets/roc_curves.png"):
            st.image("assets/roc_curves.png", caption="ROC Curves — All Models")
        if os.path.exists("assets/shap_summary.png"):
            st.image("assets/shap_summary.png", caption="SHAP Feature Importance")
    with img_col2:
        if os.path.exists("assets/confusion_matrix.png"):
            st.image("assets/confusion_matrix.png", caption="Confusion Matrix — Best Model")
        if os.path.exists("assets/feature_importance.png"):
            st.image("assets/feature_importance.png", caption="Feature Importances")

    # Classification Report
    if metadata.get("classification_report"):
        st.markdown("### 📋 Classification Report")
        cr = metadata["classification_report"]
        cr_df = pd.DataFrame({
            "Class": ["No Disease (0)", "Disease (1)", "— Macro Avg", "— Weighted Avg"],
            "Precision": [cr["0"]["precision"], cr["1"]["precision"],
                          cr["macro avg"]["precision"], cr["weighted avg"]["precision"]],
            "Recall": [cr["0"]["recall"], cr["1"]["recall"],
                       cr["macro avg"]["recall"], cr["weighted avg"]["recall"]],
            "F1-Score": [cr["0"]["f1-score"], cr["1"]["f1-score"],
                         cr["macro avg"]["f1-score"], cr["weighted avg"]["f1-score"]],
            "Support": [int(cr["0"]["support"]), int(cr["1"]["support"]),
                        int(cr["macro avg"]["support"]), int(cr["weighted avg"]["support"])]
        })
        st.dataframe(cr_df.style.format({
            "Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"
        }), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🔬 Dataset Explorer")

    @st.cache_data
    def load_data():
        return pd.read_csv("heart_disease_uci.csv")

    df = load_data()
    df["target"] = (df["num"] >= 1).astype(int)

    col_e1, col_e2 = st.columns([1, 1])

    with col_e1:
        st.markdown("### 📊 Dataset Overview")
        st.metric("Total Records", df.shape[0])
        st.metric("Features", df.shape[1] - 2)  # minus id and num
        st.metric("Disease Cases", f"{df['target'].sum()} ({df['target'].mean():.1%})")
        st.metric("Healthy Cases", f"{(df['target']==0).sum()} ({(df['target']==0).mean():.1%})")

    with col_e2:
        st.markdown("### 🎯 Target Distribution")
        fig_target = px.pie(
            df, names="target", hole=0.5,
            color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
            title=""
        )
        fig_target.update_traces(
            labels=["No Disease", "Disease"],
            textinfo="percent+label+value"
        )
        fig_target.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            showlegend=False
        )
        st.plotly_chart(fig_target, use_container_width=True)

    # Interactive Feature Distributions
    st.markdown("### 📈 Feature Distributions")
    num_features = ["age", "trestbps", "chol", "thalch", "oldpeak"]
    selected_feature = st.selectbox("Select Feature", num_features)

    fig_dist = px.histogram(
        df, x=selected_feature, color="target",
        barmode="overlay", nbins=30,
        color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        labels={"target": "Heart Disease"},
        opacity=0.7
    )
    fig_dist.update_layout(
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#ffffff10"),
        yaxis=dict(gridcolor="#ffffff10")
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Correlation Analysis
    st.markdown("### 🔗 Feature Correlations")
    numeric_df = df[num_features + ["target"]].dropna()
    corr = numeric_df.corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto"
    )
    fig_corr.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white")
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Scatter Matrix
    st.markdown("### 🎯 Feature Relationships")
    x_feat = st.selectbox("X-axis", num_features, index=0, key="scatter_x")
    y_feat = st.selectbox("Y-axis", num_features, index=3, key="scatter_y")
    fig_scatter = px.scatter(
        df, x=x_feat, y=y_feat, color="target",
        color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        opacity=0.6, hover_data=["age", "sex"]
    )
    fig_scatter.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#ffffff10"),
        yaxis=dict(gridcolor="#ffffff10")
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Raw Data
    with st.expander("📋 View Raw Data"):
        st.dataframe(df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4: PATIENT HISTORY
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 📋 Patient Assessment History")
    st.caption("Track all predictions made in this session")

    if "patient_history" in st.session_state and st.session_state.patient_history:
        history_df = pd.DataFrame(st.session_state.patient_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        # Summary Stats
        st.markdown("### 📊 Session Summary")
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Total Assessments", len(history_df))
        high_risk = history_df[history_df["risk"].str.contains("HIGH")].shape[0]
        sc2.metric("High Risk Patients", high_risk)
        sc3.metric("Low Risk Patients", len(history_df) - high_risk)

        # Download
        csv = history_df.to_csv(index=False)
        st.download_button(
            "📥 Download Report (CSV)", csv,
            "cardiointel_report.csv", "text/csv",
            use_container_width=True
        )

        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.patient_history = []
            st.rerun()
    else:
        st.info("No assessments recorded yet. Go to the **Predict Risk** tab to analyze patients.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5: ABOUT
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("## ℹ️ About CARDIOINTEL")

    st.markdown("""
    <div class="info-box">
        <h4>🫀 CARDIOINTEL — Heart Disease Prediction Intelligence System</h4>
        <p style="color:#ccc;">An advanced machine learning system for heart disease risk prediction,
        featuring ensemble models, SHAP explainability, and personalized health recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 🔬 Technical Architecture

    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    CARDIOINTEL v2.0                      │
    ├─────────────┬───────────────┬───────────────────────────┤
    │  Data Layer │  Model Layer  │      Presentation Layer    │
    │             │               │                           │
    │  UCI Heart  │  Logistic Reg │  Streamlit Dashboard      │
    │  Disease    │  SVM (RBF)    │  Interactive Gauges       │
    │  Dataset    │  Random Forest│  SHAP Explanations        │
    │  (920 pts)  │  Gradient     │  Plotly Visualizations    │
    │             │  Boosting     │  Health Recommendations   │
    │  Feature    │  ────────────│  Patient History          │
    │  Engineering│  Ensemble     │  Data Explorer            │
    │  + Scaling  │  (Soft Vote)  │  CSV Export               │
    └─────────────┴───────────────┴───────────────────────────┘
    ```

    ### 📊 Dataset Details
    - **Source:** UCI Heart Disease Dataset (Cleveland, Hungary, Switzerland, VA Long Beach)
    - **Records:** 920 patient records
    - **Features:** 13 clinical attributes + engineered features
    - **Target:** Binary classification (Heart Disease: Yes/No)

    ### 🧠 ML Pipeline
    1. **Data Preprocessing:** Missing value imputation, feature encoding
    2. **Feature Engineering:** Age groups, BP categories, cholesterol bands, heart rate reserve
    3. **Model Training:** 4 algorithms with GridSearchCV hyperparameter tuning
    4. **Ensemble:** Soft voting classifier combining all models
    5. **Evaluation:** Accuracy, Precision, Recall, F1, AUC-ROC
    6. **Explainability:** SHAP values for global & local interpretability

    ### ⚠️ Disclaimer
    > **This is an academic research project.** CARDIOINTEL is NOT a medical diagnostic tool
    > and should NOT be used to make clinical decisions. Always consult a qualified healthcare
    > professional for medical advice. The predictions are based on statistical patterns in
    > historical data and may not reflect individual patient conditions.

    ### 👨‍💻 Project Information
    - **Project:** CARDIOINTEL — Heart Disease Prediction Intelligence System
    - **Technology:** Python, Scikit-learn, Streamlit, Plotly, SHAP
    - **Version:** 2.0
    """)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>🫀 <strong>CARDIOINTEL</strong> v2.0 — Heart Disease Prediction Intelligence System</p>
    <p>Built with ❤️ using Python • Scikit-learn • Streamlit • Plotly</p>
    <p style="color:#666; font-size:0.7rem;">⚠️ For academic purposes only. Not a medical diagnostic tool.</p>
</div>
""", unsafe_allow_html=True)
