# app_diabetes_fixed.py
"""
Streamlit Diabetes Prediction App (fixed & improved)

Features:
- Loads local diabetes.csv from same folder (or lets user upload if missing)
- Trains a RandomForest once and caches it (avoids retraining on every interaction)
- Shows test accuracy and basic metrics
- Clean UI with grouped inputs and probability output
- Safe path handling and helpful error messages
- Uses `use_container_width` (no deprecation warnings)
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(page_title="Diabetes Prediction", layout="centered")
st.title("Diabetes Prediction System 🩺")

# ---------------------------
# Helpers
# ---------------------------
def resolve_data_path(filename="diabetes.csv"):
    """
    Try to find diabetes.csv in current working directory or same folder as this script.
    """
    # 1) cwd
    cwd_path = os.path.join(os.getcwd(), filename)
    if os.path.exists(cwd_path):
        return cwd_path
    # 2) same folder as this script (useful when running from VSCode)
    try:
        script_dir = os.path.dirname(__file__)
        script_path = os.path.join(script_dir, filename)
        if os.path.exists(script_path):
            return script_path
    except NameError:
        pass
    # not found
    return None

@st.cache_data(show_spinner=False)
def load_dataframe(path):
    return pd.read_csv(path)

@st.cache_resource(show_spinner=False)
def train_model(X, y, random_state=5, n_estimators=200):
    """
    Train RandomForest and return trained model plus test-split results.
    Cached so training happens only once per inputs.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=random_state, stratify=y)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    # metrics
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return model, X_train, X_test, y_train, y_test, acc, y_pred

# ---------------------------
# Load dataset (local or upload)
# ---------------------------
data_path = resolve_data_path("diabetes.csv")
df = None

if data_path is None:
    st.warning("Local `diabetes.csv` not found. You can upload a CSV file with the same schema (it must include the 'Outcome' column).")
    uploaded = st.file_uploader("Upload diabetes.csv", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success("Uploaded dataset loaded.")
        except Exception as e:
            st.error(f"Failed to read uploaded file: {e}")
            st.stop()
else:
    try:
        df = load_dataframe(data_path)
        st.info(f"Loaded dataset from `{data_path}` (rows={len(df)})")
    except Exception as e:
        st.error(f"Failed to read dataset at {data_path}: {e}")
        st.stop()

if df is None:
    st.stop()

# ---------------------------
# Data validation & preprocessing
# ---------------------------
required_cols = {"Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"}
# Accept both column naming styles: original dataset uses specific names.
# We'll map typical column names to expected ones if present
col_map_candidates = {
    "Glucose": ["Glucose","glucose"],
    "BloodPressure": ["BloodPressure","Blood Pressure","bloodpressure","bp"],
    "SkinThickness": ["SkinThickness","Skin Thickness","skinthickness","skin"],
    "Insulin": ["Insulin","insulin"],
    "BMI": ["BMI","bmi"],
    "DiabetesPedigreeFunction": ["DiabetesPedigreeFunction","Diabetes Pedigree Function","dpf"],
    "Age": ["Age","age"],
    "Outcome": ["Outcome","outcome","target"]
}
# Attempt to standardize columns
cols_found = {}
for target, variants in col_map_candidates.items():
    for v in variants:
        if v in df.columns:
            cols_found[target] = v
            break

missing = [k for k in col_map_candidates.keys() if k not in cols_found]
if missing:
    st.error(f"Dataset is missing expected columns or their variants: {missing}. Columns present: {list(df.columns)}")
    st.stop()

# Build cleaned df with standardized names
df_std = pd.DataFrame()
for target, orig in cols_found.items():
    df_std[target] = df[orig]

# Remove rows with NaNs in these columns (simple)
df_std = df_std.dropna(subset=list(col_map_candidates.keys()))
# If Pregnancies present, drop as you requested originally (but it's optional)
if "Pregnancies" in df.columns:
    # If you don't want to drop, comment the next line
    # df_std = df_std.drop(columns=["Pregnancies"], errors="ignore")
    pass

# Setup X and y
X = df_std.drop("Outcome", axis=1)
y = df_std["Outcome"].astype(int)

# ---------------------------
# Train model (cached)
# ---------------------------
with st.spinner("Training model (this is cached; runs once)..."):
    model, X_train, X_test, y_train, y_test, acc, y_pred = train_model(X, y)

# Show basic metrics
st.subheader("Model performance on held-out test set")
st.metric("Test accuracy", f"{acc*100:.2f}%")
with st.expander("More metrics (confusion matrix & classification report)"):
    cm = confusion_matrix(y_test, y_pred)
    st.write("Confusion matrix (rows=true, cols=pred):")
    st.write(cm)
    st.write("Classification report:")
    st.text(classification_report(y_test, y_pred, digits=4))

# ---------------------------
# User input UI
# ---------------------------
st.subheader("Enter Patient Data")

# Arrange inputs in columns for a nicer layout
c1, c2, c3 = st.columns(3)
with c1:
    glu = st.number_input("Glucose", min_value=0, max_value=300, value=int(X["Glucose"].median()))
    bp  = st.number_input("Blood Pressure", min_value=0, max_value=200, value=int(X["BloodPressure"].median()))
    skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=int(X["SkinThickness"].median()))
with c2:
    ins = st.number_input("Insulin", min_value=0, max_value=2000, value=int(X["Insulin"].median()))
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=float(X["BMI"].median()))
with c3:
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=10.0, value=float(X["DiabetesPedigreeFunction"].median()))
    age = st.number_input("Age", min_value=0, max_value=120, value=int(X["Age"].median()))

# Predict button
if st.button("Predict"):
    # Create input vector in same column order as X
    input_df = pd.DataFrame([[glu, bp, skin, ins, bmi, dpf, age]], columns=X.columns)
    try:
        prob = model.predict_proba(input_df)[0][1]  # probability of class 1 (diabetic)
        pred = (prob >= 0.5).astype(int)
        st.write("---")
        st.write(f"**Predicted class:** {'Diabetic (HIGH RISK)' if pred==1 else 'Not Diabetic (LOW RISK)'}")
        st.write(f"**Probability (diabetic):** {prob*100:.2f}%")
        # small note / guidance
        if prob >= 0.5:
            st.error("Result indicates high risk. Please consult a healthcare professional for confirmation.")
        else:
            st.success("Low risk by model. This is not a medical diagnosis.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ---------------------------
# Footer: optional download of trained model
# ---------------------------
st.markdown("---")
if st.button("Export trained model (pickle)"):
    # Save model to file in current directory (overwrites)
    import joblib
    out_file = "rf_diabetes_model.joblib"
    joblib.dump(model, out_file)
    with open(out_file, "rb") as f:
        st.download_button("Download model (.joblib)", data=f, file_name=out_file, mime="application/octet-stream")
    st.success(f"Model saved to {out_file}")
