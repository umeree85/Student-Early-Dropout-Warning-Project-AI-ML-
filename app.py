import os
from functools import lru_cache

import pandas as pd
import gradio as gr
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo


KEY_FEATURES = [
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Tuition fees up to date",
    "Age at enrollment",
    "Admission grade",
]


@lru_cache(maxsize=1)
def load_model():
    dataset = fetch_ucirepo(id=697)
    features = dataset.data.features
    target = (dataset.data.targets["Target"] == "Dropout").astype(int)

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(features, target)
    return features, model


X, model = load_model()


def predict_dropout(
    second_semester_approved,
    second_semester_grade,
    first_semester_approved,
    first_semester_grade,
    tuition_fees_up_to_date,
    age_at_enrollment,
    admission_grade,
):
    values = [
        second_semester_approved,
        second_semester_grade,
        first_semester_approved,
        first_semester_grade,
        tuition_fees_up_to_date,
        age_at_enrollment,
        admission_grade,
    ]
    student = {column: float(X[column].median()) for column in X.columns}
    for column, value in zip(KEY_FEATURES, values):
        if column == "Tuition fees up to date":
            student[column] = int(value == "Yes")
        else:
            student[column] = float(value)

    student_data = pd.DataFrame([student], columns=X.columns)
    probability = float(model.predict_proba(student_data)[0][1])
    if probability < 0.4:
        risk = "Low Risk"
    elif probability < 0.7:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    return risk, f"{probability:.2%}"


inputs = []
for column in KEY_FEATURES:
    values = pd.to_numeric(X[column], errors="coerce").dropna()
    if sorted(values.unique()) == [0, 1]:
        inputs.append(gr.Radio(["No", "Yes"], label=column, value="No"))
    else:
        inputs.append(
            gr.Number(label=column, value=float(values.median()))
        )

demo = gr.Interface(
    fn=predict_dropout,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="Dropout Risk Level"),
        gr.Textbox(label="Probability of Dropout"),
    ],
    title="Student Early Dropout Warning System",
    description=(
        "Enter key student details to estimate dropout risk. "
        "Other features are filled with their dataset medians."
    ),
)

demo.launch(share=not bool(os.getenv("SPACE_ID")))
