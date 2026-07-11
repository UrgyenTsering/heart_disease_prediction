import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import config
from data_cleaning import load_data

st.set_page_config(page_title="Heart Disease Prediction Dashboard", layout="wide")

THEME_KEY = "dashboard_theme"

if THEME_KEY not in st.session_state:
    st.session_state[THEME_KEY] = "light"


def toggle_theme():
    st.session_state[THEME_KEY] = "dark" if st.session_state[THEME_KEY] == "light" else "light"


if st.session_state[THEME_KEY] == "dark":
    theme_bg = "#0f172a"
    theme_panel = "#111827"
    theme_text = "#f8fafc"
    theme_muted = "#94a3b8"
    theme_accent = "#38bdf8"
    theme_card = "#1f2937"
else:
    theme_bg = "#f8fbff"
    theme_panel = "#ffffff"
    theme_text = "#0f172a"
    theme_muted = "#475569"
    theme_accent = "#2563eb"
    theme_card = "#ffffff"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(135deg, {theme_bg} 0%, {'#111827' if st.session_state[THEME_KEY] == 'dark' else '#eef5ff'} 100%);
        color: {theme_text};
    }}
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background: {theme_panel};
        padding: 0.3rem;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 3rem;
        padding: 0 1rem;
        border-radius: 10px;
        color: {theme_muted};
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(90deg, #2563eb, #3b82f6);
        color: white;
    }}
    h1, h2, h3 {{
        color: {theme_text};
    }}
    .stAlert, .stSuccess, .stError, .stInfo {{
        border-radius: 12px;
    }}
    div[data-testid="stMetric"] {{
        background: {theme_card};
        border: 1px solid {'#334155' if st.session_state[THEME_KEY] == 'dark' else '#dbeafe'};
        padding: 0.8rem;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }}
    .card {{
        background: {theme_card};
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
        border: 1px solid {'#334155' if st.session_state[THEME_KEY] == 'dark' else '#e2e8f0'};
    }}
    .badge {{
        display: inline-block;
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        font-weight: 700;
        color: white;
        margin-top: 0.5rem;
    }}
    .badge-high {{ background: #dc2626; }}
    .badge-low {{ background: #16a34a; }}
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_FILES = {
    "SVC": "best_model_svc.pkl",
    "KNN": "best_model_knn.pkl",
    "Logistic Regression": "best_model_logistic_regression.pkl",
    "Random Forest": "best_model_random_forest.pkl",
}


@st.cache_data(show_spinner=False)
def load_dataset():
    
    return load_data(str(config.CLEAN_DATA_PATH))


@st.cache_data(show_spinner=False)
def load_metrics():
    metrics_path = ROOT_DIR / "models" / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def load_selected_model(model_name: str):
    model_path = ROOT_DIR / "models" / MODEL_FILES[model_name]
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def get_feature_template():
    return list(config.FEATURE_COLUMNS)


def build_prediction_frame(inputs: dict) -> pd.DataFrame:
    feature_names = get_feature_template()
    row = {name: [inputs[name]] for name in feature_names}
    return pd.DataFrame(row)


def get_prediction_probability(model, feature_frame: pd.DataFrame) -> float:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_frame)
        return float(probabilities[0][1])

    if hasattr(model, "decision_function"):
        decision = model.decision_function(feature_frame)[0]
        return float(1 / (1 + np.exp(-decision)))

    return 0.5


def render_accuracy_chart(metrics: dict):
    chart_df = pd.DataFrame({"Model": list(metrics.keys()), "Accuracy": list(metrics.values())})
    chart_df = chart_df.sort_values("Accuracy", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(chart_df["Model"], chart_df["Accuracy"], color="#4C78A8")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    ax.set_xticklabels(chart_df["Model"], rotation=25, ha="right")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def render_eda(df: pd.DataFrame):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write(
        "This section provides a deeper understanding of the dataset through exploratory analysis. "
        "It highlights how the target variable is distributed and how important patient characteristics differ between low-risk and high-risk groups."
    )
    st.info(
        "Use these visuals to spot patterns, understand feature behavior, and support the interpretation of the predictive model."
    )
    st.subheader("Target Distribution")
    st.caption("This bar chart shows how many patients fall into each outcome class, helping you understand class balance before prediction.")
    target_counts = df[config.TARGET_COLUMN_CLEANED].value_counts().reindex([0, 1])
    st.bar_chart(target_counts)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Age Distribution by Risk")
        st.caption("The age histogram compares the age spread for patients with and without the target outcome, revealing whether age is a strong differentiator.")
        fig_age, ax_age = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x="age", hue=config.TARGET_COLUMN_CLEANED, kde=True, ax=ax_age)
        ax_age.set_title("Age Distribution")
        st.pyplot(fig_age)

    with col2:
        st.subheader("Blood Pressure by Risk")
        st.caption("This box plot compares systolic blood pressure across outcome groups and helps identify how blood pressure relates to risk.")
        fig_bp, ax_bp = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x=config.TARGET_COLUMN_CLEANED, y="sysBP", ax=ax_bp)
        ax_bp.set_title("Systolic BP by Outcome")
        ax_bp.set_xticklabels(["No Risk", "Risk"])
        st.pyplot(fig_bp)

    st.subheader("Correlation Heatmap")
    st.caption("The correlation heatmap shows the strength of relationships between numeric variables, helping identify features that may influence the model.")
    numeric_cols = [col for col in config.NUMERIC_COLUMNS if col in df.columns]
    corr = df[numeric_cols].corr()
    fig_corr, ax_corr = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax_corr)
    ax_corr.set_title("Numeric Feature Correlation")
    st.pyplot(fig_corr)
    st.markdown('</div>', unsafe_allow_html=True)


def render_dataset_description(df: pd.DataFrame):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Dataset Description")
    st.success("This tab explains the dataset structure and the clinical features used for prediction.")
    st.write(
        "This section explains the cleaned dataset and the main characteristics of the features used for prediction. "
        "It gives an overview of the data structure, the target variable, and the types of information the machine learning model uses."
    )
    st.write(
        "This cleaned dataset contains health and lifestyle attributes used to predict heart-stroke risk."
    )
    st.markdown(
        f"- Rows: {df.shape[0]}\n"
        f"- Columns: {df.shape[1]}\n"
        f"- Target column: {config.TARGET_COLUMN_CLEANED}\n"
        f"- Positive cases: {int(df[config.TARGET_COLUMN_CLEANED].sum())}"
    )
    st.markdown("### Column Types")
    dtype_summary = df.dtypes.rename("dtype").reset_index().rename(columns={"index": "Column"})
    st.dataframe(dtype_summary, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def render_data_explorer(df: pd.DataFrame):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write(
        "Browse the dataset directly by viewing sample rows, checking specific slices of the data, and reviewing summary statistics. "
        "This tab is useful for inspecting the table structure and understanding its content before running predictions."
    )
    st.info("Preview the dataset in a compact and interactive way before moving to analysis and prediction.")
    st.subheader("Dataset Preview")
    view_option = st.radio("Preview", ["Head", "Tail", "Sample"], horizontal=True, key="data_preview")
    row_count = st.slider("Number of rows", 5, 30, 10, key="data_rows")

    if view_option == "Head":
        st.dataframe(df.head(row_count), use_container_width=True)
    elif view_option == "Tail":
        st.dataframe(df.tail(row_count), use_container_width=True)
    else:
        st.dataframe(df.sample(row_count, random_state=42), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def render_prediction_panel():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write(
        "Use this tab to enter patient details and generate a risk prediction with one of the pre-trained models. "
        "The selected model evaluates the input values and returns a prediction along with an estimated probability of risk."
    )
    st.info("Fill in the patient profile below and click Predict Risk to see the model's output.")
    st.subheader("Make a Prediction")
    st.caption("This uses your saved pre-trained model from the models folder.")

    selected_model = st.selectbox("Choose a pre-trained model", list(MODEL_FILES.keys()))

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=90, value=50)
            gender = st.selectbox("Gender", ["F", "M"], index=0)
            education = st.selectbox("Education", ["uneducated", "primary_school", "graduate", "postgraduate"], index=1)
            exercise = st.selectbox("Exercise", ["daily", "weekly", "monthly"], index=0)
        with col2:
            cigs_per_day = st.number_input("Cigarettes per day", min_value=0.0, max_value=60.0, value=0.0)
            tot_chol = st.number_input("Total Cholesterol", min_value=100.0, max_value=400.0, value=220.0)
            sys_bp = st.number_input("Systolic BP", min_value=80.0, max_value=220.0, value=130.0)
            dia_bp = st.number_input("Diastolic BP", min_value=50.0, max_value=140.0, value=80.0)
        with col3:
            bmi = st.number_input("BMI", min_value=15.0, max_value=60.0, value=25.0)
            heart_rate = st.number_input("Heart Rate", min_value=40.0, max_value=140.0, value=75.0)
            glucose = st.number_input("Glucose", min_value=40.0, max_value=220.0, value=80.0)
            diabetes = st.selectbox("Diabetes", [0, 1], index=0)

        current_smoker = st.selectbox("Current Smoker", [0, 1], index=0)
        prevalent_stroke = st.selectbox("Prevalent Stroke", [0, 1], index=0)
        prevalent_hyp = st.selectbox("Prevalent Hypertension", [0, 1], index=0)

        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        model = load_selected_model(selected_model)
        inputs = {
            "age": age,
            "Gender": gender,
            "education": education,
            "Exercise": exercise,
            "cigsPerDay": cigs_per_day,
            "currentSmoker": current_smoker,
            "prevalentStroke": prevalent_stroke,
            "prevalentHyp": prevalent_hyp,
            "diabetes": diabetes,
            "totChol": tot_chol,
            "sysBP": sys_bp,
            "diaBP": dia_bp,
            "BMI": bmi,
            "heartRate": heart_rate,
            "glucose": glucose,
        }

        feature_frame = build_prediction_frame(inputs)
        prediction = int(model.predict(feature_frame)[0])
        probability = get_prediction_probability(model, feature_frame)

        st.subheader("Prediction Result")
        badge_class = "badge-high" if prediction == 1 else "badge-low"
        badge_text = "HIGH RISK" if prediction == 1 else "LOW RISK"
        st.markdown(f'<div class="badge {badge_class}">{badge_text}</div>', unsafe_allow_html=True)
        st.write(f"The selected model predicts a {('high' if prediction == 1 else 'low')} risk outcome with an estimated confidence of {probability * 100:.1f}%.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Model", selected_model)
        with col_b:
            st.metric("Risk Probability", f"{probability * 100:.1f}%")
        st.progress(probability)
    st.markdown('</div>', unsafe_allow_html=True)


def render_model_performance(metrics: dict):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write(
        "Compare the trained models by accuracy and review the performance summary for each classifier. "
        "This tab helps you understand which model is strongest for this dataset and how the available models rank."
    )
    st.info("Use this section to compare classifiers and understand the trade-offs between model performance.")
    st.subheader("Model Performance")
    st.pyplot(render_accuracy_chart(metrics))
    st.markdown("**Accuracy Summary**")
    for model_name, accuracy in sorted(metrics.items(), key=lambda item: item[1], reverse=True):
        st.write(f"- {model_name}: {accuracy:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)


def main():
    df = load_dataset()
    metrics = load_metrics()

    col_title, col_toggle = st.columns([4, 1])
    with col_title:
        st.title("Heart Disease Prediction Dashboard")
    with col_toggle:
        st.button("🌙 Dark Mode" if st.session_state[THEME_KEY] == "light" else "☀️ Light Mode", on_click=toggle_theme)

    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 50%, #60a5fa 100%); padding: 1.2rem 1.3rem; border-radius: 14px; color: white; margin-bottom: 1.2rem;">
        <strong>AI-powered heart risk demo</strong><br>
        Explore the cleaned dataset, review model performance, and run live predictions with pre-trained classifiers.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Dataset Description", "Data Explorer", "EDA & Visuals", "Prediction", "Model Performance"])

    with tab1:
        render_dataset_description(df)

    with tab2:
        render_data_explorer(df)

    with tab3:
        render_eda(df)

    with tab4:
        render_prediction_panel()

    with tab5:
        render_model_performance(metrics)


if __name__ == "__main__":
    main()
