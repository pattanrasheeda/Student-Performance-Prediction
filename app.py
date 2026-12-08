from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).parent / "data" / "student_scores.csv"
FEATURE_COLUMNS = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_completion",
    "sleep_hours",
]
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, "exam_score"]


@st.cache_resource
def train_model():
    """Train and evaluate a score-prediction model from the sample CSV."""
    data = pd.read_csv(DATA_PATH)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(
            "The dataset is missing these columns: " + ", ".join(missing_columns)
        )
    if len(data) < 8:
        raise ValueError("The dataset must contain at least 8 student records.")
    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("The dataset contains blank values in required columns.")

    features = data[FEATURE_COLUMNS]
    target = data["exam_score"]
    train_features, test_features, train_target, test_target = train_test_split(
        features, target, test_size=0.25, random_state=42
    )

    evaluation_model = RandomForestRegressor(n_estimators=100, random_state=42)
    evaluation_model.fit(train_features, train_target)
    test_predictions = evaluation_model.predict(test_features)
    metrics = {
        "mae": mean_absolute_error(test_target, test_predictions),
        "r2": r2_score(test_target, test_predictions),
    }

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(features, target)
    return model, metrics


def main():
    st.set_page_config(
        page_title="Student Performance Predictor",
        page_icon="📚",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(112, 72, 232, 0.18), transparent 34%),
                radial-gradient(ellipse at 100% 20%, rgba(43, 112, 240, 0.14), transparent 30%),
                #080e1f;
            color: #edf2ff;
        }
        [data-testid="stHeader"] { background: rgba(8, 14, 31, 0.78); }
        .block-container {
            max-width: 1280px;
            padding: 2rem 2rem 3.5rem;
        }
        h1, h2, h3 { color: #f6f7ff; letter-spacing: -0.025em; }
        h2, h3 { margin-top: 1.35rem; }
        p, label, [data-testid="stCaptionContainer"] {
            color: #b7c2d9;
        }
        .hero-panel {
            background: linear-gradient(118deg, #6538c8 0%, #405bd2 48%, #197ac1 100%);
            border: 1px solid rgba(202, 190, 255, 0.25);
            border-radius: 22px;
            box-shadow: 0 20px 55px rgba(32, 47, 111, 0.42);
            color: #fff;
            margin-bottom: 1.5rem;
            overflow: hidden;
            padding: 2rem 2.2rem;
            position: relative;
        }
        .hero-panel::after {
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 50%;
            box-shadow: 0 0 0 24px rgba(255, 255, 255, 0.035),
                        0 0 0 50px rgba(255, 255, 255, 0.025);
            content: "";
            height: 230px;
            position: absolute;
            right: 7%;
            top: -145px;
            width: 230px;
            pointer-events: none;
        }
        .hero-panel h1 {
            color: #fff;
            font-size: clamp(1.8rem, 3vw, 2.55rem);
            margin: 0.25rem 0 0.55rem;
        }
        .hero-panel p { color: #e6e9ff; margin-bottom: 0; }
        .hero-panel p:first-child {
            color: #ddd5ff;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.14em;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(20, 30, 56, 0.94), rgba(14, 23, 44, 0.96));
            border: 1px solid rgba(139, 158, 197, 0.19);
            border-radius: 18px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.2);
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(153, 126, 255, 0.38);
            box-shadow: 0 15px 38px rgba(13, 19, 43, 0.42);
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"]) {
            background: linear-gradient(118deg, rgba(75, 47, 145, 0.56), rgba(25, 55, 112, 0.66));
            border-color: rgba(165, 139, 255, 0.38);
            box-shadow: 0 16px 38px rgba(47, 34, 112, 0.28);
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(26, 38, 68, 0.96), rgba(17, 28, 52, 0.98));
            border: 1px solid rgba(143, 162, 202, 0.2);
            border-radius: 15px;
            box-shadow: 0 9px 24px rgba(0, 0, 0, 0.16);
            padding: 1rem 1.15rem;
        }
        [data-testid="stMetricLabel"] p {
            color: #acbad5;
            font-size: 0.86rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #f5f6ff;
            font-weight: 700;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"])
        [data-testid="stMetric"] {
            background: transparent;
            border: 0;
            box-shadow: none;
            padding-left: 0.25rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stMetric"])
        [data-testid="stMetricValue"] {
            color: #fff;
            font-size: clamp(2.2rem, 4vw, 3.2rem);
        }
        [data-testid="stNumberInput"] input {
            background: #0c152a;
            border: 1px solid #344365;
            border-radius: 10px;
            color: #f4f6ff;
            min-height: 2.7rem;
            transition: border-color 160ms ease, box-shadow 160ms ease;
        }
        [data-testid="stNumberInput"] input:focus {
            border-color: #9a7bff;
            box-shadow: 0 0 0 2px rgba(154, 123, 255, 0.2);
        }
        [data-testid="stNumberInput"] button {
            background: #182440;
            color: #c9bbff;
        }
        div[data-testid="stElementContainer"]:has([data-testid="stVegaLiteChart"]) {
            background: rgba(17, 27, 51, 0.72);
            border: 1px solid rgba(139, 158, 197, 0.16);
            border-radius: 16px;
            padding: 0.7rem;
        }
        div[data-testid="stFormSubmitButton"] button {
            background: linear-gradient(100deg, #7951e8, #3978ed);
            border: 1px solid rgba(213, 203, 255, 0.26);
            border-radius: 11px;
            box-shadow: 0 8px 22px rgba(71, 73, 190, 0.3);
            color: #fff;
            font-size: 1rem;
            font-weight: 700;
            min-height: 2.9rem;
            transition: filter 160ms ease, transform 160ms ease, box-shadow 160ms ease;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            box-shadow: 0 11px 28px rgba(91, 83, 218, 0.42);
            filter: brightness(1.09);
            transform: translateY(-1px);
        }
        div[data-testid="stAlert"] {
            background: rgba(27, 39, 67, 0.82);
            border: 1px solid rgba(123, 151, 204, 0.22);
            border-radius: 13px;
            color: #dce5f8;
        }
        div[data-testid="stExpander"] {
            background: rgba(17, 27, 51, 0.78);
            border: 1px solid rgba(139, 158, 197, 0.19);
            border-radius: 14px;
        }
        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #8b5cf6, #3985f6);
        }
        @media (max-width: 720px) {
            .block-container { padding: 1.25rem 1rem 2.5rem; }
            .hero-panel { border-radius: 17px; padding: 1.5rem; }
            .hero-panel::after { right: -25%; }
            h2, h3 { margin-top: 1rem; }
        }
        </style>
        <div class="hero-panel">
            <p>STUDENT SUCCESS · PERFORMANCE INSIGHTS</p>
            <h1>Student Performance Predictor</h1>
            <p>Explore how study habits and previous results relate to an exam score estimate.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Learning demo using a small synthetic sample dataset. Predictions are "
        "not validated for real students and must not be used for grading or other decisions."
    )

    try:
        model, metrics = train_model()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load or train the model: {error}")
        st.stop()

    st.subheader("Student profile")
    st.caption("Enter the student's details, then submit to update the prediction and charts.")
    with st.container(border=True):
        with st.form("student_profile"):
            first_row = st.columns(3)
            study_hours = first_row[0].number_input(
                "Study hours per day",
                min_value=0.0,
                max_value=16.0,
                value=2.0,
                step=0.5,
            )
            attendance = first_row[1].number_input(
                "Attendance (%)", min_value=0, max_value=100, value=80
            )
            previous_score = first_row[2].number_input(
                "Previous marks (%)", min_value=0, max_value=100, value=70
            )

            second_row = st.columns(2)
            assignment_completion = second_row[0].number_input(
                "Assignment score (%)", min_value=0, max_value=100, value=80
            )
            sleep_hours = second_row[1].number_input(
                "Sleep hours per night",
                min_value=0.0,
                max_value=12.0,
                value=7.0,
                step=0.5,
            )
            submitted = st.form_submit_button(
                "Predict exam score", type="primary", use_container_width=True
            )

    if submitted:
        student_inputs = {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_score": previous_score,
            "assignment_completion": assignment_completion,
            "sleep_hours": sleep_hours,
        }
        student = pd.DataFrame([student_inputs], columns=FEATURE_COLUMNS)
        predicted_score = float(model.predict(student)[0])
        st.session_state["prediction_score"] = min(100.0, max(0.0, predicted_score))
        st.session_state["prediction_inputs"] = student_inputs

    st.subheader("Prediction")
    predicted_score = st.session_state.get("prediction_score")
    if predicted_score is None:
        with st.container(border=True):
            st.write("Your estimated exam score will appear here.")
            st.caption("Submit the student profile to generate a prediction.")
        displayed_inputs = {
            "study_hours": 2.0,
            "attendance": 80,
            "previous_score": 70,
            "assignment_completion": 80,
            "sleep_hours": 7.0,
        }
    else:
        displayed_inputs = st.session_state["prediction_inputs"]
        with st.container(border=True):
            score_column, note_column = st.columns([1, 2])
            score_column.metric("Estimated exam score", f"{predicted_score:.1f} / 100")
            with note_column:
                st.write("Prediction ready")
                st.caption("An estimate based on the submitted student profile.")
                st.progress(int(round(predicted_score)), text="Score estimate")

    st.subheader("Student input details")
    academic_column, hours_column = st.columns(2)
    with academic_column:
        st.caption("Academic results and participation · percentage scale")
        academic_inputs = pd.DataFrame(
            {"Score (%)": [
                displayed_inputs["attendance"],
                displayed_inputs["previous_score"],
                displayed_inputs["assignment_completion"],
            ]},
            index=["Attendance", "Previous marks", "Assignment score"],
        )
        st.bar_chart(academic_inputs, height=280)
    with hours_column:
        st.caption("Daily habits · hours")
        habit_inputs = pd.DataFrame(
            {"Hours": [
                displayed_inputs["study_hours"],
                displayed_inputs["sleep_hours"],
            ]},
            index=["Study", "Sleep"],
        )
        st.bar_chart(habit_inputs, height=280)

    st.subheader("How the model performed")
    metric_column, r2_column = st.columns(2)
    metric_column.metric("Mean absolute error", f"{metrics['mae']:.1f} points")
    r2_column.metric("R² score", f"{metrics['r2']:.2f}")
    st.caption(
        "These metrics are measured on a held-out part of the demo dataset. "
        "A lower mean absolute error is better; R² can be negative on small datasets."
    )
    with st.expander("How does the prediction work?"):
        st.write(
            "The app uses Pandas to read the sample student records. A "
            "Scikit-learn Random Forest learns patterns between study hours, "
            "attendance, previous marks, assignment score, sleep hours, and "
            "exam scores. The trained model estimates an exam score from the "
            "profile you submit. A held-out portion of the sample data is used "
            "to calculate the performance metrics above."
        )


if __name__ == "__main__":
    main()
