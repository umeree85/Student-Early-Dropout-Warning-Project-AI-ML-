# Libraries: app ke liye zaroori tools import ho rahe hain
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

# Features: woh 7 inputs jin par model chalta hai
FEATURES = [
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Tuition fees up to date",
    "Age at enrollment",
    "Admission grade",
]

# Page setup: browser tab ka title aur icon
st.set_page_config(page_title="Student Dropout Warning", page_icon="🎓")


# Model: data download, training aur test scores (sirf pehli dafa)
@st.cache_resource(show_spinner="Training model (first run only)...")
def load_model():
    data = fetch_ucirepo(id=697)
    X = data.data.features[FEATURES]
    y = (data.data.targets["Target"] == "Dropout").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    }
    return model, scores


# Model load: trained model aur us ke scores le rahe hain
model, scores = load_model()

# Heading: page ka title aur instruction
st.title("🎓 Student Early Dropout Warning")
st.write("Enter the student's details to estimate dropout risk.")

# Input form: student ki details yahan se li jati hain
with st.form("student"):
    left, right = st.columns(2)
    with left:
        units1 = st.number_input("1st sem: units approved", 0, 30, 5)
        grade1 = st.number_input("1st sem: grade (0-20)", 0.0, 20.0, 12.0)
        age = st.number_input("Age at enrollment", 16, 70, 20)
        fees = st.selectbox("Tuition fees up to date?", ["Yes", "No"])
    with right:
        units2 = st.number_input("2nd sem: units approved", 0, 30, 5)
        grade2 = st.number_input("2nd sem: grade (0-20)", 0.0, 20.0, 12.0)
        admission = st.number_input("Admission grade (0-200)", 0.0, 200.0, 125.0)
    submitted = st.form_submit_button("Predict risk")

# Prediction: dropout probability aur risk level dikhana
if submitted:
    values = [units2, grade2, units1, grade1, int(fees == "Yes"), age, admission]
    student = pd.DataFrame([values], columns=FEATURES)
    probability = model.predict_proba(student)[0][1]
    st.metric("Dropout probability", f"{probability:.1%}")
    if probability < 0.4:
        st.success("Low Risk")
    elif probability < 0.7:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")

# Sidebar: model ki performance dikhana
with st.sidebar:
    st.header("Model performance (test set)")
    for name, value in scores.items():
        st.write(f"**{name}:** {value:.3f}")
    st.caption("Random Forest on 7 features. A support tool, not a final decision.")
