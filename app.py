# Libraries: app, data aur ML ke tools
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from ucimlrepo import fetch_ucirepo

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

# Grading scale: (minimum %, letter, grade point) - Student Handbook se confirm karein
GRADE_SCALE = [(85, "A", 4.00), (80, "A-", 3.66), (75, "B+", 3.33), (70, "B", 3.00),
               (65, "B-", 2.66), (61, "C+", 2.33), (58, "C", 2.00), (50, "D", 1.00), (0, "F", 0.00)]


# Grade: percentage se letter grade aur grade point
def grade_of(percent):
    if pd.isna(percent):
        return "-", np.nan
    for minimum, letter, point in GRADE_SCALE:
        if int(percent + 0.5) >= minimum:
            return letter, point
    return "F", 0.0


# Sample data: demo ke liye farzi students (asli nahi)
NAMES = ["Ali Raza", "Ayesha Khan", "Bilal Ahmed", "Hira Fatima", "Usman Tariq", "Zainab Noor",
         "Hamza Sheikh", "Maryam Iqbal", "Saad Mahmood", "Iqra Javed", "Danish Ali", "Sana Malik"]


def sample_workbook(with_data=True):
    rng = np.random.default_rng(7)
    setup = pd.DataFrame({"Component": list(ITEMS), "Weight": [10, 10, 20, 20, 40],
                          "MaxMarks": [10, 10, 20, 30, 50]})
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
                            ("History", history)]:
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
def predict_courses(marks, weight_of, max_of, trained):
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
    graded = [grade_of(value) for value in total]
    result["Grade"] = [letter for letter, _ in graded]
    result["GradePoint"] = [point for _, point in graded]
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
    for sheet in ["Marks", "Setup"]:
        if sheet not in book:
            raise ValueError(f"'{sheet}' sheet is missing. Please use the template.")
    setup = book["Setup"].set_index("Component")
    if set(ITEMS) - set(setup.index):
        raise ValueError("The Setup sheet must list all five components")
    weight_of, max_of = setup.Weight.to_dict(), setup.MaxMarks.to_dict()
    marks = book["Marks"]
    if marks.empty:
        raise ValueError("The Marks sheet is empty")
    check_marks(marks, max_of, "Marks")
    trained = None
    history = book.get("History")
    if history is not None and not history.empty:
        check_marks(history, max_of, "History")
        trained = train_model(history, max_of)
    courses = predict_courses(marks, weight_of, max_of, trained)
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
    return courses, pd.DataFrame(semesters), pd.DataFrame(overall), trained, weight_of, max_of, previous


# Report: results ko Excel mein download karna
def report(courses, semesters, overall):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="CGPA", index=False)
        semesters.to_excel(writer, sheet_name="Semester", index=False)
        courses.to_excel(writer, sheet_name="Courses", index=False)
    return buffer.getvalue()


# Default weightage aur max marks (Excel ki Setup sheet inhein badal sakti hai)
WEIGHTS = {"Quiz": 10, "Assignment": 10, "Sessional": 20, "Mid": 20, "Final": 40}
MAXIMUM = {"Quiz": 10, "Assignment": 10, "Sessional": 20, "Mid": 30, "Final": 50}
NAVY, GOLD = "#0B2A5B", "#C9A227"


# Branding: Riphah header, rang aur logo (logo.png folder mein ho to)
def brand():
    style = (f"<style>[data-testid='stSidebar'] {{border-right:4px solid {GOLD};}}"
             f"h1, h2, h3 {{color:{NAVY};}}</style>")
    banner = (f"<div style='background:{NAVY};color:white;padding:18px 24px;border-radius:8px;"
              f"border-bottom:5px solid {GOLD};margin-bottom:12px'>"
              "<b style='font-size:1.5rem'>Riphah International University</b><br>"
              "Lahore Campus · Student Early Warning System</div>")
    st.markdown(style + banner, unsafe_allow_html=True)
    if os.path.exists("logo.png"):
        st.logo("logo.png", size="large")


# Data: upload hui sheet ko sab pages ke liye yaad rakhna
def load_data():
    with st.sidebar:
        st.subheader("Data")
        upload = st.file_uploader("Instructor Excel sheet", type="xlsx")
        if upload:
            st.session_state.file = upload.getvalue()
        demo = st.checkbox("Use sample data", value=st.session_state.get("demo", False))
        st.session_state.demo = demo
        st.download_button("Download blank template", sample_workbook(False), "template.xlsx")
        st.download_button("Download sample data", sample_workbook(), "sample_data.xlsx")
        if "file" in st.session_state and st.button("Remove uploaded sheet"):
            del st.session_state.file
            st.rerun()
    content = st.session_state.get("file") or (sample_workbook() if demo else None)
    if content is None:
        return None
    if "file" not in st.session_state:
        st.caption("Sample data for demonstration. These are not real students.")
    try:
        return analyse(io.BytesIO(content), PASSING, LOW, MEDIUM)
    except Exception as error:
        st.error(f"Could not process the sheet: {error}")
        st.stop()


def need_data(data):
    if data is None:
        st.info("Upload the instructor's Excel sheet from the sidebar, or tick 'Use sample data'.")
        st.stop()


# Final exam mein kitne marks chahiye (har grade ke liye)
def needed_in_final(earned, weight_of, max_of):
    rows = []
    for minimum, letter, point in GRADE_SCALE[:-1]:
        marks = max(0.0, (minimum - 0.5 - earned) / weight_of["Final"] * max_of["Final"])
        possible = marks <= max_of["Final"]
        rows.append({"Target grade": letter, "Grade point": point,
                     f"Final marks needed (out of {max_of['Final']:g})":
                         f"{np.ceil(marks * 2) / 2:g}" if possible else "Not possible"})
    return pd.DataFrame(rows)


# Page 1: CGPA aur semester ka overview
def overview_page():
    st.header("Overview")
    need_data(DATA)
    courses, semesters, overall = DATA[:3]
    counts = overall.Risk.value_counts()
    for box, level in zip(st.columns(4), ["Pass", "Low Risk", "Medium Risk", "High Risk"]):
        box.metric(level, int(counts.get(level, 0)))
    st.subheader("CGPA")
    st.dataframe(overall.sort_values("CGPA"), hide_index=True)
    st.subheader("Semester")
    term = st.selectbox("Semester", sorted(semesters.Semester.astype(str).unique()))
    st.dataframe(semesters[semesters.Semester.astype(str) == term].sort_values("SGPA"), hide_index=True)
    st.download_button("Download full report", report(courses, semesters, overall), "risk_report.xlsx")


# Page 2: har course ka apna section, alag options ke saath
def course_page():
    st.header("Courses")
    need_data(DATA)
    courses, weight_of, max_of = DATA[0], DATA[4], DATA[5]
    names = sorted(courses.Course.astype(str).unique())
    course = st.selectbox("Course", names)
    view = courses[courses.Course.astype(str) == course]
    marks_tab, risk_tab, part_tab, need_tab = st.tabs(
        ["Marks sheet", "Risk", "Components", "Marks needed in final"])
    with marks_tab:
        table = view[["StudentID", "Name", "Semester"]].copy()
        for comp in ITEMS:
            table[f"{comp} (/{weight_of[comp]:g})"] = (view[comp + " %"] * weight_of[comp] / 100).round(1)
        table["Total (/100)"] = view["Predicted %"]
        table[["Grade", "GradePoint", "Final exam"]] = view[["Grade", "GradePoint", "Final exam"]]
        st.dataframe(table, hide_index=True)
        st.caption("An empty Final means the exam is not marked yet; 'Predicted' totals include an estimate for it.")
    with risk_tab:
        st.bar_chart(view.Risk.value_counts())
        st.dataframe(view[["StudentID", "Name", "Predicted %", "Grade", "Risk", "Weakest area"]]
                     .sort_values("Predicted %"), hide_index=True)
    with part_tab:
        st.write("Class average (%) by component")
        st.bar_chart(view[[c + " %" for c in ITEMS]].mean().dropna())
    with need_tab:
        sid = st.selectbox("Student ID", view.StudentID.astype(str))
        row = view[view.StudentID.astype(str) == sid].iloc[0]
        known = {c: row[c + " %"] for c in WEIGHTS if c != "Final" and pd.notna(row[c + " %"])}
        if not known:
            st.info("No marks yet for this student.")
        else:
            current = sum(known[c] * weight_of[c] for c in known) / sum(weight_of[c] for c in known)
            earned = sum(known.get(c, current) * weight_of[c] / 100 for c in weight_of if c != "Final")
            st.metric("Marks secured before final", f"{earned:.1f} / {100 - weight_of['Final']:g}")
            if len(known) < 4:
                st.caption("Components not held yet are assumed at the current average.")
            st.dataframe(needed_in_final(earned, weight_of, max_of), hide_index=True)


# Page 3: bina Excel ke marks calculate karna
def calculator_page():
    st.header("Marks Calculator")
    st.caption("Leave a box empty if that assessment has not been held. Enter 0 for absent.")
    percent = {}
    for comp, cols in ITEMS.items():
        st.subheader(f"{comp} (weight {WEIGHTS[comp]}%)")
        values = [box.number_input(f"{col} (/{MAXIMUM[comp]})", 0.0, float(MAXIMUM[comp]), None,
                                   key="calc_" + col)
                  for box, col in zip(st.columns(4), cols)]
        given = [v for v in values if v is not None]
        if given:
            percent[comp] = sum(given) / len(given) / MAXIMUM[comp] * 100
    if not percent:
        st.info("Enter at least one mark.")
        return
    held = sum(WEIGHTS[c] for c in percent)
    scored = sum(percent[c] * WEIGHTS[c] / 100 for c in percent)
    current = scored / held * 100
    total = scored + (100 - held) * current / 100
    letter, point = grade_of(total)
    a, b, c, d = st.columns(4)
    a.metric("Marks secured", f"{scored:.1f} / {held}")
    b.metric("Projected total", f"{total:.1f} / 100")
    c.metric("Grade", letter)
    d.metric("Grade point", f"{point:.2f}")
    if "Final" not in percent:
        earned = sum(percent.get(c, current) * WEIGHTS[c] / 100 for c in WEIGHTS if c != "Final")
        st.subheader("Marks needed in final")
        st.dataframe(needed_in_final(earned, WEIGHTS, MAXIMUM), hide_index=True)


# Page 4: GPA finalize karna
def gpa_page():
    st.header("GPA Finalization")
    source = st.radio("Courses from", ["Enter manually", "Uploaded sheet"], horizontal=True)
    old_gpa, old_credits, label = 0.0, 0.0, "manual"
    if source == "Uploaded sheet":
        need_data(DATA)
        courses = DATA[0]
        sid = st.selectbox("Student ID", sorted(courses.StudentID.astype(str).unique()))
        terms = sorted(courses[courses.StudentID.astype(str) == sid].Semester.astype(str).unique())
        term = st.selectbox("Semester", terms)
        pick = courses[(courses.StudentID.astype(str) == sid) & (courses.Semester.astype(str) == term)]
        start = pd.DataFrame({"Course": pick.Course, "Credit hours": pick.CreditHours,
                              "Total marks (/100)": pick["Predicted %"],
                              "Final marks entered": pick["Final exam"] == "Actual"})
        label = f"{sid}_{term}"
        previous = DATA[6]
        points = 0.0
        if sid in previous.index.astype(str):
            record = previous[previous.index.astype(str) == sid].iloc[0]
            if pd.notna(record.PreviousCGPA) and record.PreviousCredits > 0:
                old_credits = float(record.PreviousCredits)
                points = record.PreviousCGPA * old_credits
        others = courses[(courses.StudentID.astype(str) == sid) & (courses.Semester.astype(str) != term)]
        others = others.dropna(subset=["GradePoint"])
        points += (others.GradePoint * others.CreditHours).sum()
        old_credits += float(others.CreditHours.sum())
        old_gpa = points / old_credits if old_credits else 0.0
        st.caption(f"Student: {pick.Name.iloc[0]}. Previous CGPA is filled from the sheet.")
    else:
        start = pd.DataFrame({"Course": ["Course 1", "Course 2", "Course 3"], "Credit hours": [3, 3, 3],
                              "Total marks (/100)": [None, None, None],
                              "Final marks entered": [True, True, True]})
    table = st.data_editor(start.reset_index(drop=True), num_rows="dynamic", hide_index=True,
                           key="gpa_" + label, column_config={
        "Credit hours": st.column_config.NumberColumn(min_value=1, max_value=6, step=1),
        "Total marks (/100)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0)})
    left, right = st.columns(2)
    old_gpa = left.number_input("Previous CGPA", 0.0, 4.0, float(old_gpa), key="pg_" + label)
    old_credits = right.number_input("Previous credit hours", 0, 250, int(old_credits), key="pc_" + label)

    table = table.copy()
    for col in ["Credit hours", "Total marks (/100)"]:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    incomplete = table[["Credit hours", "Total marks (/100)"]].isna().any(axis=1)
    valid = table[~incomplete].copy()
    if valid.empty:
        st.info("Enter credit hours and total marks.")
        return
    valid["Grade"] = [grade_of(v)[0] for v in valid["Total marks (/100)"]]
    valid["Grade point"] = [grade_of(v)[1] for v in valid["Total marks (/100)"]]
    credits = valid["Credit hours"].sum()
    sgpa = (valid["Grade point"] * valid["Credit hours"]).sum() / credits
    cgpa = (sgpa * credits + old_gpa * old_credits) / (credits + old_credits)
    st.dataframe(valid[["Course", "Credit hours", "Total marks (/100)", "Grade", "Grade point"]],
                 hide_index=True)
    a, b, c = st.columns(3)
    a.metric("Semester GPA", f"{sgpa:.2f}")
    b.metric("CGPA", f"{cgpa:.2f}")
    c.metric("Status", risk_level(cgpa, PASSING, LOW, MEDIUM))

    if incomplete.any():
        st.warning("Some courses have no marks or credit hours, so the GPA cannot be finalized.")
    elif not valid["Final marks entered"].fillna(False).all():
        st.warning("Provisional: some final exam marks are still predicted.")
    else:
        result = valid.assign(SGPA=round(sgpa, 2), CGPA=round(cgpa, 2))
        st.download_button("Finalize and download result",
                           result.to_csv(index=False).encode("utf-8"), f"result_{label}.csv")


# Page 5: pehla project - dropout prediction
@st.cache_resource(show_spinner="Training dropout model (first run only)...")
def dropout_model():
    data = fetch_ucirepo(id=697)
    X = data.data.features[DROPOUT_FEATURES]
    y = (data.data.targets["Target"] == "Dropout").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
              "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)}
    return model, scores


def dropout_page():
    _, middle, _ = st.columns([1, 4, 1])
    model, scores = dropout_model()
    with st.sidebar:
        st.header("Model performance (test set)")
        for name, value in scores.items():
            st.write(f"**{name}:** {value:.3f}")
        st.caption("Random Forest on 7 features. A support tool, not a final decision.")
    with middle:
        st.title("🎓 Student Early Dropout Warning")
        st.write("Enter the student's details to estimate dropout risk.")
        bulk, single = st.tabs(["Upload Excel sheet", "Single student"])
        with bulk:
            dropout_upload(model)
        with single:
            dropout_form(model)


# Excel template: dropout page ke liye 7 inputs wali sheet
def dropout_template(with_data):
    rows = [["D001", "Sample Student A", 6, 14.0, 6, 14.0, "Yes", 19, 140.0],
            ["D002", "Sample Student B", 3, 10.5, 4, 11.0, "Yes", 22, 120.0],
            ["D003", "Sample Student C", 0, 0.0, 1, 9.0, "No", 27, 105.0]]
    frame = pd.DataFrame(rows if with_data else [], columns=["StudentID", "Name"] + DROPOUT_FEATURES)
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


# Excel check: columns aur values ki ranges
def read_dropout_sheet(file):
    frame = pd.read_excel(file)
    missing = [c for c in ["StudentID", "Name"] + DROPOUT_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}. Use the template on this page.")
    if frame.empty:
        raise ValueError("The sheet is empty.")
    values = frame[DROPOUT_FEATURES].copy()
    fees = "Tuition fees up to date"
    values[fees] = values[fees].astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    limits = dict(zip(DROPOUT_FEATURES, [(0, 30), (0, 20), (0, 30), (0, 20), (0, 1), (16, 70), (0, 200)]))
    for column, (lowest, highest) in limits.items():
        values[column] = pd.to_numeric(values[column], errors="coerce")
        bad = ~values[column].between(lowest, highest)
        if bad.any():
            rows = ", ".join(str(i + 2) for i in frame.index[bad][:5])
            raise ValueError(f"'{column}' is empty or invalid in Excel row {rows}.")
    return frame[["StudentID", "Name"]].copy(), values


# Upload: poori class ka dropout risk ek saath
def dropout_upload(model):
    left, right = st.columns(2)
    left.download_button("Download blank template", dropout_template(False), "dropout_template.xlsx")
    right.download_button("Download sample sheet", dropout_template(True), "dropout_sample.xlsx")
    upload = st.file_uploader("Upload the instructor's Excel sheet", type="xlsx", key="dropout_file")
    if not upload:
        return
    try:
        students, values = read_dropout_sheet(upload)
    except Exception as error:
        st.error(f"Could not process the sheet: {error}")
        return
    probability = model.predict_proba(values)[:, 1]
    students["Dropout probability %"] = (probability * 100).round(1)
    students["Risk"] = ["Low Risk" if p < 0.4 else "Medium Risk" if p < 0.7 else "High Risk"
                        for p in probability]
    counts = students.Risk.value_counts()
    for box, level in zip(st.columns(3), ["Low Risk", "Medium Risk", "High Risk"]):
        box.metric(level, int(counts.get(level, 0)))
    st.dataframe(students.sort_values("Dropout probability %", ascending=False), hide_index=True)
    st.download_button("Download results", students.to_csv(index=False).encode("utf-8"),
                       "dropout_results.csv")


# Form: pehle project wale 7 inputs aur result
def dropout_form(model):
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
    if submitted:
        values = [units2, grade2, units1, grade1, int(fees == "Yes"), age, admission]
        probability = model.predict_proba(pd.DataFrame([values], columns=DROPOUT_FEATURES))[0][1]
        st.metric("Dropout probability", f"{probability:.1%}")
        if probability < 0.4:
            st.success("Low Risk")
        elif probability < 0.7:
            st.warning("Medium Risk")
        else:
            st.error("High Risk")


DROPOUT_FEATURES = [
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Tuition fees up to date", "Age at enrollment", "Admission grade"]

# App: page setup, branding aur navigation
st.set_page_config(page_title="Riphah Student Early Warning", page_icon="🎓", layout="wide")
brand()
page = st.navigation([
    st.Page(overview_page, title="Overview", url_path="overview", default=True),
    st.Page(course_page, title="Courses", url_path="courses"),
    st.Page(calculator_page, title="Marks Calculator", url_path="calculator"),
    st.Page(gpa_page, title="GPA Finalization", url_path="gpa"),
    st.Page(dropout_page, title="Dropout Predictor", url_path="dropout"),
])
DATA = None if page.title == "Dropout Predictor" else load_data()
page.run()
st.divider()
st.caption("Student project by Muhammad Umer Abdullah. Not an official Riphah system. "
           "Verify results against official university records.")
