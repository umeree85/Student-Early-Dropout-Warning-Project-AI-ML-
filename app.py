# Libraries: app, data aur ML ke tools
import io
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

# Settings: assessment components aur zaroori columns
ITEMS = {
    "Quiz": ["Quiz1", "Quiz2", "Quiz3", "Quiz4"],
    "Assignment": ["Assignment1", "Assignment2", "Assignment3", "Assignment4"],
    "Sessional": ["Sessional1", "Sessional2"],
    "Mid": ["Mid"],
    "Final": ["Final"],
}
KEYS = ["StudentID", "Name", "Semester", "Course", "CreditHours"]
MARKS = [c for cols in ITEMS.values() for c in cols]
MIN_HISTORY = 30

# CGPA conditions: sir ki fixed values (app se edit nahi hoti)
PASSING, LOW, MEDIUM = 2.00, 1.90, 1.85


# Sample data: demo ke liye farzi students (asli nahi)
NAMES = ["Ali Raza", "Ayesha Khan", "Bilal Ahmed", "Hira Fatima", "Usman Tariq", "Zainab Noor",
         "Hamza Sheikh", "Maryam Iqbal", "Saad Mahmood", "Iqra Javed", "Danish Ali", "Sana Malik"]


def sample_workbook(with_data=True):
    rng = np.random.default_rng(7)
    setup = pd.DataFrame({"Component": list(ITEMS), "Weight": [10, 10, 20, 20, 40],
                          "MaxMarks": [10, 10, 20, 30, 50]})
    grades = pd.DataFrame({"Percentage": [0, 50, 60, 70, 85, 100],
                           "GradePoint": [0, 1.0, 2.0, 3.0, 4.0, 4.0]})
    max_of = dict(zip(setup.Component, setup.MaxMarks))

    def rows(n, prefix, semester, courses, final):
        out = []
        for i in range(1, n + 1):
            ability = rng.uniform(0.35, 0.92)
            if not final and i <= 3:
                ability = 0.60
            for course, credit in courses:
                row = {"StudentID": f"{prefix}{i:03d}", "Name": NAMES[i - 1] if prefix == "S" else f"Past Student {i}",
                       "Semester": semester, "Course": course, "CreditHours": credit}
                for comp, cols in ITEMS.items():
                    for col in cols:
                        harder = 0.07 if comp == "Final" else 0
                        score = np.clip(ability - harder + rng.normal(0, 0.09), 0, 1)
                        row[col] = round(score * max_of[comp], 1)
                if not final:
                    row["Final"] = np.nan
                out.append(row)
        return pd.DataFrame(out, columns=KEYS + MARKS)

    courses = [("Artificial Intelligence", 4), ("Computer Networks", 4), ("Database Systems", 3)]
    marks = rows(12, "S", "Fall 2026", courses, final=False)
    history = rows(150, "H", "Spring 2026", courses, final=True)
    students = pd.DataFrame({"StudentID": [f"S{i:03d}" for i in range(1, 13)],
                             "PreviousCGPA": [1.98, 1.89, 1.70, *rng.uniform(2.0, 3.4, 9).round(2)],
                             "PreviousCredits": 99})
    if not with_data:
        marks, history, students = marks.iloc[:0], history.iloc[:0], students.iloc[:0]
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in [("Marks", marks), ("Students", students), ("Setup", setup),
                            ("Grades", grades), ("History", history)]:
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


# Validation: Excel ki galtiyan pakarna
def check_marks(df, max_of, sheet):
    missing = [c for c in KEYS + MARKS if c not in df.columns]
    if missing:
        raise ValueError(f"{sheet} sheet is missing columns: {', '.join(missing)}")
    if df[KEYS].isna().any().any():
        raise ValueError(f"{sheet}: StudentID, Name, Semester, Course and CreditHours cannot be empty")
    if df.duplicated(["StudentID", "Semester", "Course"]).any():
        raise ValueError(f"{sheet}: a course is listed twice for the same student")
    if not (pd.to_numeric(df.CreditHours, errors="coerce") > 0).all():
        raise ValueError(f"{sheet}: CreditHours must be a number above 0")
    for comp, cols in ITEMS.items():
        for col in cols:
            values = pd.to_numeric(df[col], errors="coerce")
            bad = (values.isna() & df[col].notna()) | (values < 0) | (values > max_of[comp])
            if bad.any():
                rows = ", ".join(str(i + 2) for i in df.index[bad][:5])
                raise ValueError(f"{sheet}: {col} has an invalid value in Excel row {rows} (allowed: 0 to {max_of[comp]})")
            df[col] = values


# Percentages: har component ki student wise percentage
def component_percent(df, max_of):
    return pd.DataFrame({comp: df[cols].mean(axis=1) / max_of[comp] * 100
                         for comp, cols in ITEMS.items()}, index=df.index)


# ML model: purane results se Final exam predict karna
def train_model(history, max_of):
    pct = component_percent(history, max_of)
    data = pct.assign(student=history.StudentID).dropna()
    if len(data) < MIN_HISTORY or data.student.nunique() < 10:
        return None
    X, y = data[["Quiz", "Assignment", "Sessional", "Mid"]], data["Final"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(X, y, data.student))
    model = LinearRegression()
    model.fit(X.iloc[train], y.iloc[train])
    error = mean_absolute_error(y.iloc[test], model.predict(X.iloc[test]))
    baseline = mean_absolute_error(y.iloc[test], X.iloc[test].mean(axis=1))
    model.fit(X, y)
    return model, error, baseline, len(data)


# Risk rule: sir ke CGPA conditions
def risk_level(gpa, passing, low, medium):
    if pd.isna(gpa):
        return "No data"
    gpa = round(gpa, 2)
    if gpa >= passing:
        return "Pass"
    if gpa >= low:
        return "Low Risk"
    if gpa >= medium:
        return "Medium Risk"
    return "High Risk"


# Course prediction: har course ki expected percentage aur grade point
def predict_courses(marks, weight_of, max_of, grades, trained):
    pct = component_percent(marks, max_of)
    weights = pd.Series(weight_of)
    current = (pct * weights).sum(axis=1, min_count=1) / (pct.notna() * weights).sum(axis=1)
    filled = pct.apply(lambda col: col.fillna(current))
    method = pd.Series("Predicted", index=marks.index)
    method[pct.Final.notna()] = "Actual"
    if trained and trained[1] < trained[2]:
        features = ["Quiz", "Assignment", "Sessional", "Mid"]
        use = pct.Final.isna() & pct[features].notna().all(axis=1)
        if use.any():
            filled.loc[use, "Final"] = trained[0].predict(pct.loc[use, features])
    total = (filled * weights).sum(axis=1, min_count=1) / weights.sum()
    result = marks[KEYS].copy()
    for comp in ITEMS:
        result[comp + " %"] = pct[comp].round(1)
    result["Predicted %"] = total.round(1)
    points = np.interp(total.fillna(0), grades.Percentage, grades.GradePoint)
    result["GradePoint"] = pd.Series(points, index=marks.index).where(total.notna()).round(2)
    result["Final exam"] = method.where(total.notna(), "No marks")
    weakest = pct.drop(columns="Final")
    result["Weakest area"] = weakest.apply(
        lambda r: r.idxmin() if r.notna().any() else "-", axis=1)
    return result


# GPA: credit hours ke hisaab se weighted average
def weighted_gpa(frame):
    valid = frame.dropna(subset=["GradePoint"])
    credits = valid.CreditHours.sum()
    return ((valid.GradePoint * valid.CreditHours).sum() / credits, credits) if credits else (np.nan, 0)


# Analysis: workbook parh kar course, semester aur CGPA results banana
def analyse(file, passing, low, medium):
    book = pd.read_excel(file, sheet_name=None)
    for sheet in ["Marks", "Setup", "Grades"]:
        if sheet not in book:
            raise ValueError(f"'{sheet}' sheet is missing. Please use the template.")
    setup = book["Setup"].set_index("Component")
    if set(ITEMS) - set(setup.index):
        raise ValueError("The Setup sheet must list all five components")
    weight_of, max_of = setup.Weight.to_dict(), setup.MaxMarks.to_dict()
    grades = book["Grades"].sort_values("Percentage")
    marks = book["Marks"]
    if marks.empty:
        raise ValueError("The Marks sheet is empty")
    check_marks(marks, max_of, "Marks")
    trained = None
    history = book.get("History")
    if history is not None and not history.empty:
        check_marks(history, max_of, "History")
        trained = train_model(history, max_of)
    courses = predict_courses(marks, weight_of, max_of, grades, trained)
    courses["Risk"] = courses.GradePoint.apply(risk_level, args=(passing, low, medium))

    previous = book.get("Students", pd.DataFrame())
    if not previous.empty:
        previous = previous.drop_duplicates("StudentID").set_index("StudentID")
    semesters, overall = [], []
    for (sid, semester), group in courses.groupby(["StudentID", "Semester"]):
        gpa, _ = weighted_gpa(group)
        semesters.append({"StudentID": sid, "Name": group.Name.iloc[0], "Semester": semester,
                          "SGPA": round(gpa, 2), "Risk": risk_level(gpa, passing, low, medium)})
    for sid, group in courses.groupby("StudentID"):
        gpa, credits = weighted_gpa(group)
        includes_previous = False
        if sid in previous.index:
            old_gpa = previous.PreviousCGPA[sid]
            old_credits = previous.PreviousCredits[sid]
            if pd.notna(old_gpa) and old_credits > 0:
                points = old_gpa * old_credits + (gpa * credits if credits else 0)
                gpa, includes_previous = points / (old_credits + credits), True
        overall.append({"StudentID": sid, "Name": group.Name.iloc[0], "CGPA": round(gpa, 2),
                        "Previous included": "Yes" if includes_previous else "No",
                        "Risk": risk_level(gpa, passing, low, medium)})
    return courses, pd.DataFrame(semesters), pd.DataFrame(overall), trained


# Report: results ko Excel mein download karna
def report(courses, semesters, overall):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="CGPA", index=False)
        semesters.to_excel(writer, sheet_name="Semester", index=False)
        courses.to_excel(writer, sheet_name="Courses", index=False)
    return buffer.getvalue()


# Page: title aur sidebar ki settings
st.set_page_config(page_title="Student Early Warning System", page_icon="🎓", layout="wide")
st.title("🎓 Student Early Warning System")
st.caption("Course, semester and CGPA risk analysis for instructors")
with st.sidebar:
    st.header("CGPA conditions")
    st.markdown(f"""
| CGPA | Result |
|---|---|
| {PASSING:.2f} or above | Pass |
| {LOW:.2f} to {PASSING - 0.01:.2f} | Low Risk |
| {MEDIUM:.2f} to {LOW - 0.01:.2f} | Medium Risk |
| Below {MEDIUM:.2f} | High Risk |
""")
    st.download_button("Download blank template", sample_workbook(False), "template.xlsx")
    st.download_button("Download sample data", sample_workbook(), "sample_data.xlsx")

# Upload: instructor ki Excel sheet
upload = st.file_uploader("Upload the instructor’s Excel sheet", type="xlsx")
demo = st.checkbox("Show demo (sample data)")
source = upload if upload else (io.BytesIO(sample_workbook()) if demo else None)
if demo and not upload:
    st.caption("Sample data for demonstration. These are not real students.")
if source is None:
    st.info("Download the template, fill in the marks and upload it here. "
            "Leave a quiz or exam empty if it has not been held yet; enter 0 for absent.")
    st.stop()
try:
    courses, semesters, overall, trained = analyse(source, PASSING, LOW, MEDIUM)
except Exception as error:
    st.error(f"Could not process the sheet: {error}")
    st.stop()

# Tabs: CGPA, semester, course aur student ka alag view
tab1, tab2, tab3, tab4 = st.tabs(["CGPA overview", "Semester", "Course", "Student detail"])
with tab1:
    levels = ["Pass", "Low Risk", "Medium Risk", "High Risk"]
    counts = overall.Risk.value_counts()
    for box, level in zip(st.columns(4), levels):
        box.metric(level, int(counts.get(level, 0)))
    st.dataframe(overall.sort_values("CGPA"), hide_index=True)
with tab2:
    term = st.selectbox("Semester", sorted(semesters.Semester.astype(str).unique()))
    st.dataframe(semesters[semesters.Semester.astype(str) == term].sort_values("SGPA"), hide_index=True)
with tab3:
    course = st.selectbox("Course", sorted(courses.Course.astype(str).unique()))
    view = courses[courses.Course.astype(str) == course]
    st.bar_chart(view.Risk.value_counts())
    st.dataframe(view.sort_values("GradePoint"), hide_index=True)
with tab4:
    sid = st.selectbox("Student ID", sorted(courses.StudentID.astype(str).unique()))
    one = courses[courses.StudentID.astype(str) == sid]
    st.dataframe(one[["Semester", "Course", "Predicted %", "GradePoint", "Risk",
                      "Weakest area", "Final exam"]], hide_index=True)
    st.subheader("Quiz, Assignment, Sessional, Mid, Final (%)")
    chart = one.set_index("Course")[[c + " %" for c in ITEMS]]
    st.bar_chart(chart, stack=False)

# Model details: viva ke liye, band rehta hai
with st.expander("How is the final exam predicted?"):
    if trained and trained[1] < trained[2]:
        _, error, baseline, count = trained
        st.write(f"A Linear Regression model trained on {count} past records. Average error on "
                 f"test students: {error:.1f}% (simple average: {baseline:.1f}%).")
    else:
        st.write("From the student's current average, because there is not enough past data "
                 "for a better model.")

# Download: poori report Excel mein
st.download_button("Download full report", report(courses, semesters, overall), "risk_report.xlsx")
