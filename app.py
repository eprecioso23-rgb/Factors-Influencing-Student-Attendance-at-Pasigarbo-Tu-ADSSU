import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="Pasigarbo Attendance Analytics", page_icon="📊", layout="wide")
st.title("Pasigarbo Attendance Analytics Dashboard")
st.caption("Survey-based predictive analytics and decision support system for ADSSU")

SAMPLE_PATH = Path(__file__).parent / "data" / "pasigarbo_sample_dataset.csv"

# Flexible header matching: supports the sample column names and common Google Forms question wording.
ALIASES = {
    "Year_Level": ["year_level", "current year level", "what is your current year level?", "year level"],
    "Department": ["department", "college or department", "what is your college or department?"],
    "Attended_Pasigarbo": [
        "attended_pasigarbo", "did you attend the most recent pasigarbo event at adssu?",
        "did you attend pasigarbo?", "attendance"
    ],
    "Interest_Rating": ["interest_rating", "how interested are you in the activities and competitions?"],
    "Announcement_Awareness": ["announcement_awareness", "how aware are you of the event schedule and announcements?"],
    "Class_Schedule_Factor": ["class_schedule_factor", "did your class schedule allow you to attend the event?"],
    "Free_Time_Factor": ["free_time_factor", "did you have enough free time to attend the event?"],
    "Transportation_Factor": ["transportation_factor", "did transportation and distance affect your attendance?"],
    "Budget_Factor": ["budget_factor", "was your available budget enough for event expenses?"],
    "Peer_Encouragement": ["peer_encouragement", "were you encouraged by friends or classmates to attend?"],
    "Attendance_Frequency": ["attendance_frequency", "if yes, how often did you attend?"],
    "Main_Reason_for_Not_Attending": ["main_reason_for_not_attending", "what was your main reason for not attending?"]
}

REQUIRED = ["Year_Level", "Department", "Attended_Pasigarbo",
            "Interest_Rating", "Announcement_Awareness", "Class_Schedule_Factor",
            "Free_Time_Factor", "Transportation_Factor", "Budget_Factor", "Peer_Encouragement"]
LIKERT = ["Interest_Rating", "Announcement_Awareness", "Class_Schedule_Factor",
          "Free_Time_Factor", "Transportation_Factor", "Budget_Factor", "Peer_Encouragement"]

def norm(s):
    return " ".join(str(s).strip().lower().replace("_", " ").replace("-", " ").split())

def standardize_columns(df):
    df = df.copy()
    rename = {}
    normalized = {norm(c): c for c in df.columns}
    for canonical, aliases in ALIASES.items():
        candidates = [canonical] + aliases
        for alias in candidates:
            key = norm(alias)
            if key in normalized:
                rename[normalized[key]] = canonical
                break
    return df.rename(columns=rename)

def normalize_attendance(series):
    yes = {"yes", "y", "attended", "1", "true"}
    no = {"no", "n", "did not attend", "not attended", "0", "false"}
    def cv(v):
        if pd.isna(v): return np.nan
        x = norm(v)
        if x in yes: return "Yes"
        if x in no: return "No"
        return str(v).strip()
    return series.map(cv)

def load_uploaded(upload):
    if upload.name.lower().endswith(".csv"):
        return pd.read_csv(upload)
    return pd.read_excel(upload)

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload your actual Google Forms responses", type=["csv", "xlsx", "xls"])
if uploaded is not None:
    try:
        raw = load_uploaded(uploaded)
        data = standardize_columns(raw)
        source_label = f"Uploaded file: {uploaded.name}"
        st.sidebar.success("Your uploaded dataset is being used.")
    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")
        st.stop()
else:
    if SAMPLE_PATH.exists():
        data = pd.read_csv(SAMPLE_PATH)
        source_label = "Demo sample dataset (synthetic)"
        st.sidebar.info("No file uploaded. Showing the synthetic demo dataset.")
    else:
        st.error("No dataset found. Upload your Google Forms CSV or Excel file.")
        st.stop()

data = standardize_columns(data)
missing = [c for c in REQUIRED if c not in data.columns]
if missing:
    st.error("Some required columns could not be matched in your file.")
    st.write("**Missing fields:**", ", ".join(missing))
    st.write("**Columns found in your file:**", list(data.columns))
    st.info("Rename your Google Forms export columns to the field names listed in the README, or update the ALIASES section in app.py to match your exact question wording.")
    st.stop()

data["Attended_Pasigarbo"] = normalize_attendance(data["Attended_Pasigarbo"])
for c in LIKERT:
    data[c] = pd.to_numeric(data[c], errors="coerce")
data["Year_Level"] = data["Year_Level"].astype("string")
data["Department"] = data["Department"].astype("string")
data = data.dropna(subset=["Attended_Pasigarbo"])
data = data[data["Attended_Pasigarbo"].isin(["Yes", "No"])]

st.caption(source_label)
st.caption(f"Records available for analysis: **{len(data):,}**")

if len(data) == 0:
    st.warning("There are no usable Yes/No attendance responses in this dataset.")
    st.stop()

# Filters
st.sidebar.subheader("Filters")
years = sorted(data["Year_Level"].dropna().unique().tolist())
departments = sorted(data["Department"].dropna().unique().tolist())
selected_years = st.sidebar.multiselect("Year level", years, default=years)
selected_departments = st.sidebar.multiselect("College / department", departments, default=departments)
filtered = data[data["Year_Level"].isin(selected_years) & data["Department"].isin(selected_departments)].copy()
if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

total = len(filtered)
attendees = int((filtered["Attended_Pasigarbo"] == "Yes").sum())
nonattendees = int((filtered["Attended_Pasigarbo"] == "No").sum())
rate = attendees / total * 100 if total else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Survey responses", f"{total:,}")
c2.metric("Attended", f"{attendees:,}")
c3.metric("Did not attend", f"{nonattendees:,}")
c4.metric("Attendance rate", f"{rate:.1f}%")

left, right = st.columns(2)
with left:
    st.subheader("Attendance distribution")
    counts = filtered["Attended_Pasigarbo"].value_counts().reindex(["Yes", "No"], fill_value=0)
    st.bar_chart(counts)
with right:
    st.subheader("Attendance by year level")
    pivot = pd.crosstab(filtered["Year_Level"], filtered["Attended_Pasigarbo"])
    st.bar_chart(pivot)

st.subheader("Factors influencing attendance")
factor_summary = filtered[LIKERT].mean(numeric_only=True).sort_values(ascending=False).rename("Average rating").to_frame()
st.dataframe(factor_summary.round(2), use_container_width=True)
st.bar_chart(factor_summary)

if "Attendance_Frequency" in filtered.columns:
    st.subheader("Attendance frequency (attendees only)")
    freq = filtered.loc[filtered["Attended_Pasigarbo"] == "Yes", "Attendance_Frequency"].dropna().value_counts()
    if not freq.empty:
        st.bar_chart(freq)

if "Main_Reason_for_Not_Attending" in filtered.columns:
    st.subheader("Reported reasons for not attending")
    reasons = filtered.loc[filtered["Attended_Pasigarbo"] == "No", "Main_Reason_for_Not_Attending"].dropna().value_counts()
    if not reasons.empty:
        st.bar_chart(reasons)

st.subheader("Decision Tree Classification")
st.write("The model predicts reported attendance using year level, department, and the seven survey factor ratings. Attendance frequency and reasons for non-attendance are excluded to avoid target leakage.")
model_df = data.dropna(subset=["Attended_Pasigarbo"]).copy()
features = ["Year_Level", "Department"] + LIKERT
X = model_df[features]
y = model_df["Attended_Pasigarbo"]
if y.nunique() < 2 or y.value_counts().min() < 2 or len(model_df) < 10:
    st.warning("The model needs at least 10 usable records and at least 2 responses in each attendance class. Add more actual responses before interpreting model results.")
else:
    test_size = max(0.2, 2 / len(model_df))
    test_size = min(test_size, 0.4)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        categorical = ["Year_Level", "Department"]
        numeric = LIKERT
        preprocessor = ColumnTransformer([
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric)
        ])
        model = Pipeline([
            ("prep", preprocessor),
            ("tree", DecisionTreeClassifier(random_state=42, max_depth=4, class_weight="balanced"))
        ])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y_test, pred):.2%}")
        m2.metric("Precision (weighted)", f"{precision_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m3.metric("Recall (weighted)", f"{recall_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m4.metric("F1-score (weighted)", f"{f1_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        st.write("**Confusion matrix**")
        labels = ["No", "Yes"]
        cm = confusion_matrix(y_test, pred, labels=labels)
        st.dataframe(pd.DataFrame(cm, index=[f"Actual {x}" for x in labels],
                                  columns=[f"Predicted {x}" for x in labels]))
        st.write("**Classification report**")
        st.code(classification_report(y_test, pred, zero_division=0))
        st.caption("Metrics are based on a held-out portion of the currently loaded dataset. Results may change as more responses are collected.")
    except Exception as e:
        st.warning(f"The model could not be trained with this dataset: {e}")

st.subheader("Data preview")
st.dataframe(filtered.head(100), use_container_width=True)
st.download_button("Download filtered responses as CSV",
                   filtered.to_csv(index=False).encode("utf-8"),
                   file_name="pasigarbo_filtered_responses.csv", mime="text/csv")

st.info("Decision-support note: Use the results to identify areas that may need better announcements, scheduling, accessibility, or student engagement. Do not treat survey patterns as proof of cause and effect.")
