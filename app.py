import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Diabetes AI System",
    page_icon="🩺",
    layout="wide"
)

# =========================
# LOAD MODEL, SCALER & THRESHOLD
# =========================
model     = joblib.load("model.pkl")
scaler    = joblib.load("scaler.pkl")
THRESHOLD = joblib.load("threshold.pkl")   
# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.main { background-color: #F5F7FA; }
.title { text-align:center; color:#0A2647; font-size:42px; font-weight:bold; }
.subtitle { text-align:center; color:gray; margin-bottom:20px; }
.result-box {
    padding:20px; border-radius:12px;
    text-align:center; font-size:24px; font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("<div class='title'>🩺 Diabetes Prediction AI System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Machine Learning Powered Healthcare Assistant</div>", unsafe_allow_html=True)
st.write("---")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Prediction", "📊 Model Comparison", "ℹ️ About"])
st.sidebar.success("SMOTE Balanced Dataset + AI Prediction")

# =========================
# MODEL COMPARISON PAGE
# =========================
if page == "📊 Model Comparison":

    st.header("📊 Model Performance Comparison")
    st.info(
        "⚠️ Dataset is imbalanced (diabetic cases ~35%). "
        "Fixed with SMOTE oversampling + threshold optimization. "
        "Metrics evaluated on held-out test set."
    )
    comparison_df = pd.DataFrame({
        "Model":     ["Logistic Regression", "Random Forest"],
        "Accuracy":  [0.7532, 0.7662],
        "Precision": [0.6111, 0.6174],
        "Recall":    [0.8148, 0.8765],
        "F1 Score":  [0.6984, 0.7245],
        "ROC AUC":   [0.8397, 0.8367]
    })

    st.dataframe(comparison_df)

    # Accuracy Chart
    st.subheader("📈 Accuracy Comparison")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comparison_df["Model"], comparison_df["Accuracy"], color=["#60A5FA", "#34D399"])
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    st.pyplot(fig)

    # Recall vs Precision
    st.subheader("📊 Recall vs Precision")
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(comparison_df["Model"]))
    width = 0.35
    ax3.bar(x - width/2, comparison_df["Recall"],    width, label="Recall")
    ax3.bar(x + width/2, comparison_df["Precision"], width, label="Precision")
    ax3.set_xticks(x)
    ax3.set_xticklabels(comparison_df["Model"])
    ax3.set_ylabel("Score")
    ax3.set_title("Recall vs Precision per Model")
    ax3.legend()
    st.pyplot(fig3)
    st.caption("Recall is prioritised in medical diagnosis to minimise false negatives.")

    # Feature Importance
    st.subheader("📊 Feature Importance")
    features   = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DPF","Age"]
    importance = [0.08, 0.35, 0.07, 0.05, 0.06, 0.16, 0.09, 0.14]
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.barh(features, importance, color="#F59E0B")
    ax2.set_title("Random Forest Feature Importance")
    st.pyplot(fig2)
    st.success("Random Forest trained on SMOTE-balanced scaled data for accurate predictions.")

# =========================
# ABOUT PAGE
# =========================
elif page == "ℹ️ About":

    st.header("ℹ️ About This Project")
    st.markdown(f"""
This AI system predicts diabetes risk using Machine Learning models
trained on the Pima Indians Diabetes dataset.

### ✔ Models Used
- Logistic Regression
- Random Forest Classifier

### ✔ Imbalanced Dataset Handling
- **SMOTE** (Synthetic Minority Oversampling Technique)
- StandardScaler applied **before** SMOTE
- Random Forest trained on **scaled data** (critical fix)
- Threshold auto-optimised to **{THRESHOLD:.2f}** for best F1 score
- Recall prioritised to reduce missed diabetes cases

### ✔ Technologies
- Streamlit
- Python
- Scikit-learn
- imbalanced-learn (SMOTE)

### ✔ Goal
Accurate early detection of diabetes risk for any patient input.
""")

# =========================
# PREDICTION PAGE
# =========================
else:

    st.header("🧪 Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies   = st.number_input("Pregnancies",              min_value=0,   max_value=20,  value=1)
        glucose       = st.number_input("Glucose",                  min_value=0,   max_value=300, value=120)
        bloodpressure = st.number_input("Blood Pressure",           min_value=0,   max_value=200, value=70)
        skinthickness = st.number_input("Skin Thickness",           min_value=0,   max_value=100, value=20)

    with col2:
        insulin = st.number_input("Insulin",                        min_value=0,   max_value=900, value=79)
        bmi     = st.number_input("BMI",                            min_value=0.0, max_value=70.0,value=25.0)
        dpf     = st.number_input("Diabetes Pedigree Function",     min_value=0.0, max_value=3.0, value=0.5)
        age     = st.number_input("Age",                            min_value=1,   max_value=120, value=30)

    st.write("---")

    # BMI Indicator
    if bmi < 18.5:
        st.info("Underweight BMI")
    elif bmi < 25:
        st.success("Normal BMI")
    elif bmi < 30:
        st.warning("Overweight BMI")
    else:
        st.error("Obesity Risk")

    # Glucose Indicator
    if glucose < 140:
        st.success("Normal Glucose Level")
    elif glucose < 200:
        st.warning("Prediabetes Risk")
    else:
        st.error("High Diabetes Risk")

    # Prediction
    if st.button("🔍 Predict Diabetes"):

        # Build input array in the SAME column order as training data
        input_data = np.array([[
            pregnancies,
            glucose,
            bloodpressure,
            skinthickness,
            insulin,
            bmi,
            dpf,
            age
        ]])

        # Scale using the saved scaler (same scaler used during training)
        input_scaled = scaler.transform(input_data)

        # Get probability from model (already trained on scaled data)
        probability = model.predict_proba(input_scaled)[0][1]

        # Use the threshold that was optimised in the notebook
        prediction = 1 if probability >= THRESHOLD else 0

        st.subheader("📋 Prediction Result")
        st.progress(int(probability * 100))
        st.write(f"### Risk Probability: {probability*100:.2f}%")
        st.caption(f"Threshold set to {THRESHOLD:.2f} (auto-optimised for best F1 score).")

        if prediction == 1:
            st.markdown("""
            <div class='result-box' style='background-color:#FECACA;color:#991B1B;'>
            ⚠️ HIGH RISK OF DIABETES
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='result-box' style='background-color:#DCFCE7;color:#166534;'>
            ✅ LOW RISK OF DIABETES
            </div>""", unsafe_allow_html=True)

        # Summary Table
        st.subheader("📄 Patient Summary")
        summary_df = pd.DataFrame({
            "Feature": ["Pregnancies","Glucose","Blood Pressure","Skin Thickness","Insulin","BMI","DPF","Age"],
            "Value":   [pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, dpf, age]
        })
        st.table(summary_df)

        # Diabetes Information
        with st.expander("ℹ️ Diabetes Information"):
            st.markdown("""
### Symptoms
- Frequent urination
- Fatigue
- Blurry vision
- Increased thirst

### Prevention
- Regular exercise
- Healthy diet
- Weight management
- Routine medical checkups
""")

# =========================
# FOOTER
# =========================
st.write("---")
st.markdown("""
<center>
<h4>🩺 AI Diabetes Prediction System</h4>
<p>Developed using Streamlit + Machine Learning | SMOTE Balanced Dataset</p>
</center>
""", unsafe_allow_html=True)
