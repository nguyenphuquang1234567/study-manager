from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from analysis import GradePredictor, PredictionResult
from data_processing import StudyTracker
from models import DataFileError, GradeRecord, InvalidEntryError, StudySession
from visualization import (
    plot_grade_history,
    plot_hours_by_course,
    plot_prediction,
    plot_weekly_hours,
)

ALL_COURSES = "All courses"
MODEL_LABELS = {
    "course": "This course",
    "personal": "All courses",
    "baseline": "Kaggle baseline",
}

st.set_page_config(page_title="Study Manager", page_icon="📚", layout="wide")


# --- Helpers ---

@st.cache_resource
def load_predictor() -> GradePredictor:
    """Fit the Kaggle baseline once per server run (a failed load is not cached)."""
    return GradePredictor.from_csv()


def flash(kind: str, message: str) -> None:
    """Remember a message so it survives the rerun that follows a save."""
    st.session_state["flash"] = (kind, message)


def show_flash() -> None:
    """Show and clear the remembered message."""
    kind, message = st.session_state.pop("flash", (None, None))
    if kind == "success":
        st.success(message)
    elif kind == "error":
        st.error(message)


def fmt(value: float | None, digits: int = 1) -> str:
    """Format a number for st.metric; None becomes a dash."""
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def fmt_p(p_value: float) -> str:
    """Format a p-value."""
    if pd.isna(p_value):
        return "n/a"
    return "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"


def form_key(name: str) -> str:
    """Key prefix for a form's fields; it changes after each save, which empties the form."""
    return f"{name}_{st.session_state.get(name + '_saves', 0)}"


def reset_form(name: str) -> None:
    """Empty a form on the next rerun (only after a successful save)."""
    st.session_state[name + "_saves"] = st.session_state.get(name + "_saves", 0) + 1


def course_input(courses: list[str], key: str) -> str:
    """Pick an existing course or type a new one (a typed name wins)."""
    chosen = st.selectbox("Course", options=[""] + courses, key=f"{key}_existing",
                          format_func=lambda c: c or "Pick an existing course…")
    typed = st.text_input("Or type a new course", key=f"{key}_new")
    return typed.strip() or chosen


def display_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Newest first, with dates shown as plain dates."""
    shown = df.sort_values("date", ascending=False, kind="stable").copy()
    shown["date"] = shown["date"].dt.date
    return shown.reset_index(drop=True)


def course_filter(df: pd.DataFrame, courses: list[str], key: str) -> pd.DataFrame:
    """Let the user filter a table by course."""
    selected = st.selectbox("Filter by course", [ALL_COURSES] + courses, key=key)
    return df if selected == ALL_COURSES else df[df["course"] == selected]


# --- Startup ---

try:
    tracker = StudyTracker()
except DataFileError as exc:
    st.error(f"{exc}\n\nFix or delete that file in the data/ folder, then reload the page.")
    st.stop()

predictor: GradePredictor | None = None
predictor_error = ""
try:
    predictor = load_predictor()
except DataFileError as exc:
    predictor_error = str(exc)

st.title("📚 Study Manager")
st.caption("Log your study time and grades, see your statistics, and predict your next score.")


# --- Sidebar ---

def load_sample() -> None:
    """Button callback: replace the user's files with the sample data."""
    st.session_state["confirm_sample"] = False
    try:
        tracker.load_sample_data()
        flash("success", "Sample data loaded.")
    except DataFileError as exc:
        flash("error", str(exc))


with st.sidebar:
    st.header("Data")
    st.write("Loading the sample data **replaces** your current sessions and grades.")
    confirmed = st.checkbox("I understand, replace my data", key="confirm_sample")
    st.button("Load sample data", disabled=not confirmed, on_click=load_sample)
    if tracker.skipped_rows:
        st.warning(
            f"{tracker.skipped_rows} malformed row(s) in your files were ignored. "
            "They are removed from the file the next time you save."
        )

# A fixed slot for the message; without it, showing one resets the selected tab.
with st.container():
    show_flash()

tab_study, tab_grade, tab_stats, tab_predict = st.tabs(
    ["Log Study", "Log Grade", "Statistics", "Prediction"]
)


# --- Log Study ---

with tab_study:
    st.subheader("Log a study session")
    study_key = form_key("study")
    with st.form(f"{study_key}_form"):
        session_date = st.date_input(
            "Date", value=dt.date.today(), max_value=dt.date.today(), key=f"{study_key}_date"
        )
        session_course = course_input(tracker.courses(), study_key)
        session_hours = st.number_input(
            "Hours", min_value=0.25, max_value=24.0, value=1.0, step=0.25, key=f"{study_key}_hours"
        )
        session_note = st.text_input("Note (optional)", key=f"{study_key}_note")
        submitted = st.form_submit_button("Save session")

    if submitted:
        try:
            tracker.add_session(StudySession(session_date, session_course, session_hours, session_note))
        except InvalidEntryError as exc:
            st.warning(str(exc))
        except DataFileError as exc:
            st.error(str(exc))
        else:
            flash("success", f"Saved {session_hours:g} h of {session_course.strip()}.")
            reset_form("study")
            st.rerun()

    st.subheader("Your sessions")
    if tracker.sessions.empty:
        st.info("No sessions yet. Log one above, or load the sample data from the sidebar.")
    else:
        rows = course_filter(tracker.sessions, tracker.courses(), "study_filter")
        st.dataframe(display_dates(rows), hide_index=True)


# --- Log Grade ---

with tab_grade:
    st.subheader("Log a grade")
    grade_key = form_key("grade")
    with st.form(f"{grade_key}_form"):
        grade_date = st.date_input(
            "Date", value=dt.date.today(), max_value=dt.date.today(), key=f"{grade_key}_date"
        )
        grade_course = course_input(tracker.courses(), grade_key)
        grade_type = st.selectbox("Type", ["quiz", "exam"], key=f"{grade_key}_type")
        grade_name = st.text_input("Assessment name", key=f"{grade_key}_name")
        grade_score = st.number_input(
            "Score (0-100)", min_value=0.0, max_value=100.0, value=80.0, step=0.5, key=f"{grade_key}_score"
        )
        grade_submitted = st.form_submit_button("Save grade")

    if grade_submitted:
        try:
            tracker.add_grade(GradeRecord(grade_date, grade_course, grade_type, grade_name, grade_score))
        except InvalidEntryError as exc:
            st.warning(str(exc))
        except DataFileError as exc:
            st.error(str(exc))
        else:
            flash("success", f"Saved {grade_name.strip()} ({grade_score:g}).")
            reset_form("grade")
            st.rerun()

    st.subheader("Your grades")
    if tracker.grades.empty:
        st.info("No grades yet. Log one above, or load the sample data from the sidebar.")
    else:
        rows = course_filter(tracker.grades, tracker.courses(), "grade_filter")
        st.dataframe(display_dates(rows), hide_index=True)


# --- Statistics ---

with tab_stats:
    stats = tracker.summary_stats()
    columns = st.columns(4)
    columns[0].metric("Total hours", fmt(stats["total_hours"]))
    columns[1].metric("Sessions", stats["session_count"])
    columns[2].metric("Avg session (h)", fmt(stats["avg_session_hours"], 2))
    columns[3].metric("Avg score", fmt(stats["avg_score"]))

    if stats["hours_score_correlation"] is not None:
        st.caption(f"Correlation between study hours and score: {stats['hours_score_correlation']:.2f}")

    st.subheader("By course")
    summary = tracker.course_summary()
    if summary.empty:
        st.info("Nothing to summarize yet.")
    else:
        st.dataframe(
            summary.rename(columns={
                "course": "Course", "total_hours": "Total hours", "sessions": "Sessions",
                "avg_session_hours": "Avg session (h)", "assessments": "Assessments",
                "avg_score": "Avg score",
            }),
            hide_index=True,
            column_config={
                "Total hours": st.column_config.NumberColumn(format="%.1f"),
                "Avg session (h)": st.column_config.NumberColumn(format="%.2f"),
                "Avg score": st.column_config.NumberColumn(format="%.1f"),
            },
        )

    st.pyplot(plot_hours_by_course(tracker.hours_by_course()))

    weekly_course = st.selectbox("Weekly hours for", [ALL_COURSES] + tracker.courses(), key="weekly_course")
    weekly_filter = None if weekly_course == ALL_COURSES else weekly_course
    st.pyplot(plot_weekly_hours(tracker.weekly_hours(weekly_filter), weekly_filter))
    st.pyplot(plot_grade_history(tracker.grades))


# --- Prediction ---

def show_prediction(result: PredictionResult, course: str | None) -> None:
    """Metric, model details, explanation, warnings and chart for one prediction."""
    top = st.columns(2)
    top[0].metric("Predicted score", fmt(result.predicted_score))
    top[1].metric("Model used", MODEL_LABELS.get(result.model_used, result.model_used))

    st.table(pd.DataFrame(
        {
            "Value": [
                f"{result.slope:+.2f} points per hour",
                f"{result.intercept:.1f}",
                f"{result.r_squared:.3f}",
                fmt_p(result.p_value),
                str(result.n_points),
            ]
        },
        index=["Slope", "Intercept", "R squared", "p-value", "Data points"],
    ))
    st.write(result.explanation())
    for note in result.notes:
        st.info(note)
    for warning in result.warnings:
        st.warning(warning)

    assert predictor is not None
    st.pyplot(
        plot_prediction(predictor, tracker.hours_per_assessment(), result, course),
    )


with tab_predict:
    st.subheader("Predict a score")
    if predictor is None:
        st.error(predictor_error)
    else:
        courses = tracker.courses()
        if courses:
            chosen_course: str | None = st.selectbox("Course", courses, key="predict_course")
            default_hours = tracker.hours_since_last_assessment(chosen_course)
        else:
            chosen_course, default_hours = None, 0.0
            st.info("No courses yet, so the prediction uses the Kaggle baseline.")

        # The key includes the default so the field refreshes when a new session is logged.
        hours = st.number_input(
            "Study hours before the assessment",
            min_value=0.0,
            value=float(default_hours),
            step=0.25,
            key=f"predict_hours_{chosen_course}_{default_hours:.2f}",
            help="Pre-filled with the hours logged since your last assessment in this course.",
        )
        try:
            prediction = predictor.predict(
                hours, course=chosen_course, personal_data=tracker.hours_per_assessment()
            )
            show_prediction(prediction, chosen_course)
        except InvalidEntryError as exc:
            st.warning(str(exc))
