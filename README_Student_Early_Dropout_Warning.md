<div align="center">

# 🎓 Student Early Dropout Warning

### Predicting at-risk students with Machine Learning

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Random%20Forest-Classifier-159D8C?style=for-the-badge" alt="Random Forest">
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Status-Academic%20Project-5865F2?style=for-the-badge" alt="Academic Project">
</p>

**An academic machine-learning project that uses student records to estimate dropout risk and support early intervention.**

</div>

---

## 📌 Overview

Student dropout can often be preceded by academic and administrative warning signs. This project explores how machine learning can identify patterns in student records and estimate whether a student may leave their programme.

The main notebook uses the **UCI Predict Students' Dropout and Academic Success dataset (ID: 697)**. It prepares the data, trains classification models, evaluates their performance, examines feature importance, and converts predicted dropout probabilities into three risk categories.

> **Important:** This project is a decision-support prototype. Its predictions should support human review and student assistance; they should never be used as the sole basis for decisions about a student.

## ✨ Project Highlights

- Uses a real dataset containing **4,424 student records** and **36 features**.
- Predicts **Dropout** versus **Not Dropout**.
- Trains and evaluates Logistic Regression, Random Forest, and XGBoost.
- Uses class balancing for Logistic Regression and Random Forest.
- Converts predicted probabilities into **Low**, **Medium**, and **High** risk levels.
- Displays the ten most important features from the Random Forest model.
- Includes a separate Streamlit-based marks and CGPA analysis utility in `app.py` (details in [Repository Contents](#-repository-contents)).

## 🧠 Machine Learning Workflow

```mermaid
flowchart TD
    A["UCI Student Dataset<br/>4,424 records · 36 features"] --> B["Data Preparation"]
    B --> C["Target Encoding<br/>Dropout = 1 · Other = 0"]
    C --> D["Stratified Train/Test Split<br/>80% train · 20% test"]
    D --> E["Model Training"]
    E --> F["Logistic Regression"]
    E --> G["Random Forest"]
    E --> H["XGBoost"]
    F --> I["Model Evaluation"]
    G --> I
    H --> I
    I --> J["Feature Importance"]
    I --> K["Dropout Probability"]
    K --> L["Low · Medium · High Risk"]
```

## 📂 Dataset

| Item | Description |
|---|---|
| Dataset | Predict Students' Dropout and Academic Success |
| Source | UCI Machine Learning Repository |
| Dataset ID | `697` |
| Student records | `4,424` |
| Input features | `36` |
| Dropout records | `1,421` (about 32%) |
| Other outcomes | `3,003` Graduate or Enrolled records |

The target is encoded as:

- `1` — Dropout
- `0` — Not Dropout (Graduate or Enrolled)

Dataset source: [UCI Machine Learning Repository — Dataset 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

## ⚙️ Models and Evaluation

The notebook compares three classification algorithms:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.873 | 0.787 | **0.831** | 0.808 |
| Random Forest | 0.881 | 0.828 | 0.796 | **0.811** |
| XGBoost | **0.882** | **0.860** | 0.757 | 0.805 |

**How to read these metrics**

- **Accuracy:** proportion of all predictions that were correct.
- **Precision:** among students predicted as dropouts, the proportion who were actually dropouts.
- **Recall:** among actual dropouts, the proportion detected by the model.
- **F1-score:** combined measure of precision and recall.

Random Forest achieved the highest F1-score among the three models, while Logistic Regression achieved the highest recall. For an early-warning use case, recall is particularly relevant because failing to identify an at-risk student may mean missing an opportunity to offer support.

## 🚦 Risk Classification

The notebook converts the Random Forest dropout probability into risk groups:

| Predicted dropout probability | Risk level |
|---|---|
| 0% to 40% | 🟢 Low |
| Above 40% to 70% | 🟡 Medium |
| Above 70% | 🔴 High |

On the 885-student test set, the 36-feature Random Forest produced:

| Risk level | Students |
|---|---:|
| Low | 559 |
| Medium | 130 |
| High | 196 |
| **Total** | **885** |

These are project-defined probability thresholds, not official institutional risk standards.

## 🔎 Important Features

The Random Forest feature-importance analysis highlights the features that contributed most to its predictions. The leading features in the lab results include:

1. Curricular units 2nd semester (approved)
2. Curricular units 2nd semester (grade)
3. Curricular units 1st semester (approved)
4. Curricular units 1st semester (grade)
5. Tuition fees up to date
6. Age at enrollment
7. Admission grade

Feature importance describes how useful a feature was to the model. **It does not prove that the feature causes a student to drop out.**

## 🗂️ Repository Contents

```text
Student-Early-Dropout-Warning/
│
├── Student Early Dropout Warning Project.ipynb
│   └── Main notebook for dataset preparation,
│       model training, evaluation and risk analysis
│
├── app.py
│   └── Separate Streamlit utility for Excel-based
│       marks, predicted final marks and CGPA risk analysis
│
├── model.pkl
│   └── Serialized model file currently included in the repository
│
├── requirements.txt
│   └── Python dependencies
│
└── README.md
    └── Project documentation
```

### A note about `app.py`

The current `app.py` in this repository is a **separate academic marks and CGPA analysis tool**. It accepts an Excel workbook, analyses course marks, can use Linear Regression to estimate final-exam marks when enough historical data is available, and produces CGPA/risk summaries.

It is **not the seven-feature UCI dropout-prediction Streamlit app described in the lab manual**. The notebook is the main implementation of the UCI dropout-classification experiment. Keep this distinction clear when demonstrating the repository.

## 🛠️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/umeree85/Student-Early-Dropout-Warning-Project-AI-ML-.git
cd Student-Early-Dropout-Warning-Project-AI-ML-
```

### 2. Create and activate a virtual environment (recommended)

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ucimlrepo xgboost matplotlib joblib
```

### 4. Run the notebook

Open `Student Early Dropout Warning Project.ipynb` in **Google Colab** or Jupyter Notebook and run the cells in order.

The notebook retrieves the UCI dataset using `ucimlrepo`. An internet connection is required for the initial dataset fetch.

> **Notebook maintenance note:** The notebook file currently contains unresolved Git merge-conflict markers. These must be resolved before Jupyter/Colab can parse the notebook correctly. Open the notebook's raw JSON, resolve the `<<<<<<<`, `=======`, and `>>>>>>>` sections by keeping the correct version, and save a valid `.ipynb` file before running it.

## 🌐 Streamlit Utility

To run the separate Excel marks and CGPA utility contained in `app.py`:

```bash
streamlit run app.py
```

The app provides blank and sample Excel templates, workbook analysis, course/semester/student views, and an Excel report download.

This utility is separate from the UCI dropout-classification notebook; do not present it as the deployed interface for the Random Forest dropout model.

## ⚠️ Limitations

- The UCI dataset represents students from one institution in Portugal.
- The notebook uses second-semester academic information, so it does not demonstrate a fully first-semester-only warning system.
- Results on this dataset may not generalize to other universities or student populations.
- The model identifies statistical patterns; it does not establish the causes of dropout.
- Predictions require human interpretation and should be used to guide supportive follow-up.

## 🚀 Future Improvements

- Validate the model using student data from local institutions.
- Add attendance and engagement indicators where appropriate and permitted.
- Evaluate the model on external data to test generalization.
- Calibrate and validate risk thresholds with educators.
- Connect the notebook's dropout model to a dedicated, consistent Streamlit interface.
- Monitor model performance and fairness before any real-world deployment.

## 👨‍💻 Project Information

**Project:** Student Early Dropout Warning  
**Course:** Artificial Intelligence (Theory + Lab)  
**Institution:** Riphah International University, Lahore Campus  
**Author:** Muhammad Umer Abdullah

---

<div align="center">

**Built as an academic AI & Machine Learning project**

*Predict early. Review carefully. Support students.*

</div>
