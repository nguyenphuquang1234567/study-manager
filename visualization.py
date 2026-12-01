from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from analysis import GradePredictor, PredictionResult

# Figures are built with Figure() instead of pyplot, so Streamlit reruns do not leak memory.
FIGSIZE: tuple[float, float] = (8, 4.5)
BASELINE_COLOR = "#7f8c8d"
USER_COLOR = "#e67e22"
MODEL_COLOR = "#2980b9"
PREDICTION_COLOR = "#c0392b"


def _empty_figure(title: str, message: str) -> Figure:
    """A figure that shows a message instead of an empty chart."""
    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, color="#555555")
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


def plot_prediction(
    predictor: GradePredictor,
    personal_data: pd.DataFrame,
    result: PredictionResult | None = None,
    course: str | None = None,
) -> Figure:
    """Study hours vs score: Kaggle baseline, the user's own points and the prediction.

    personal_data is StudyTracker.hours_per_assessment() (columns course, hours, score).
    When the course model was used and course is given, that course's points stand out.
    """
    title = "Study hours vs score"
    baseline = predictor.baseline_data
    if baseline.empty:
        return _empty_figure(title, "No baseline data available.")

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)

    # Wide enough to show the user's points and the predicted point.
    x_max = float(predictor.baseline.hours_range[1])
    if not personal_data.empty:
        x_max = max(x_max, float(personal_data["hours"].max()))
    if result is not None:
        x_max = max(x_max, result.hours)

    ax.scatter(
        baseline["study_hours"], baseline["grade"],
        s=8, color=BASELINE_COLOR, alpha=0.15, label=f"Kaggle students (n={len(baseline):,})",
    )
    line_x, line_y = GradePredictor.regression_line(predictor.baseline, hours_range=(0, x_max))
    ax.plot(line_x, line_y, color=BASELINE_COLOR, linestyle="--", linewidth=2, label="Baseline line")

    if not personal_data.empty:
        highlight_course = result is not None and result.model_used == "course" and course is not None
        if highlight_course:
            is_course = personal_data["course"] == course
            ax.scatter(
                personal_data.loc[~is_course, "hours"], personal_data.loc[~is_course, "score"],
                s=45, color=USER_COLOR, alpha=0.35, edgecolor="none", label="Your other courses",
            )
            own = personal_data[is_course]
            own_label = f"Your assessments ({course})"
        else:
            own, own_label = personal_data, "Your assessments"
        ax.scatter(
            own["hours"], own["score"],
            s=60, color=USER_COLOR, edgecolor="black", linewidth=0.8, zorder=3, label=own_label,
        )

    if result is not None:
        if result.model_used != "baseline":
            personal_x, personal_y = GradePredictor.regression_line(result.model, hours_range=(0, x_max))
            line_label = f"{course} line" if result.model_used == "course" and course else "Your line"
            ax.plot(personal_x, personal_y, color=MODEL_COLOR, linewidth=2.5, label=line_label)
        ax.scatter(
            [result.hours], [result.predicted_score],
            marker="*", s=300, color=PREDICTION_COLOR, edgecolor="black", zorder=4,
            label=f"Prediction: {result.predicted_score:.1f}",
        )

    ax.set_title(title)
    ax.set_xlabel("Study hours before the assessment")
    ax.set_ylabel("Score")
    ax.set_xlim(-0.04 * x_max, x_max * 1.05)
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_hours_by_course(hours_by_course: pd.DataFrame) -> Figure:
    """Bar chart of total study hours per course (StudyTracker.hours_by_course())."""
    title = "Total study hours by course"
    if hours_by_course.empty:
        return _empty_figure(title, "No study sessions logged yet.")

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    bars = ax.bar(hours_by_course["course"], hours_by_course["total_hours"], color=MODEL_COLOR, label="Total hours")
    ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set_title(title)
    ax.set_xlabel("Course")
    ax.set_ylabel("Hours")
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_weekly_hours(weekly: pd.DataFrame, course: str | None = None) -> Figure:
    """Bar chart of study hours per week (StudyTracker.weekly_hours())."""
    title = "Study hours per week" + (f" ({course})" if course else "")
    if weekly.empty:
        return _empty_figure(title, "No study sessions logged yet.")

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.bar(weekly["week_ending"], weekly["hours"], width=5, color=MODEL_COLOR, label="Hours")
    ax.set_title(title)
    ax.set_xlabel("Week ending (Sunday)")
    ax.set_ylabel("Hours")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_grade_history(grades: pd.DataFrame) -> Figure:
    """Scores over time, one line per course (StudyTracker.grades)."""
    title = "Grade history"
    if grades.empty:
        return _empty_figure(title, "No grades logged yet.")

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    for course, rows in grades.groupby("course"):
        rows = rows.sort_values("date")
        ax.plot(rows["date"], rows["score"], marker="o", label=course)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig