import pytest

from data_processing import StudyTracker
from models import DataFileError, GradeRecord, StudySession

SESSION_HEADER = "date,course,hours,note\n"
GRADE_HEADER = "date,course,assessment_type,assessment_name,score\n"


def make_tracker(tmp_path):
    return StudyTracker(tmp_path / "s.csv", tmp_path / "g.csv")


def test_missing_required_field(tmp_path):
    (tmp_path / "g.csv").write_text("date,course,assessment_type,assessment_name\n2025-09-01,Calc,quiz,Q1\n")
    with pytest.raises(DataFileError, match="score"):
        make_tracker(tmp_path)


def test_missing_files(tmp_path):
    tracker = make_tracker(tmp_path)
    assert tracker.sessions.empty
    assert tracker.grades.empty
    assert (tmp_path / "s.csv").read_text().strip() == SESSION_HEADER.strip()
    assert (tmp_path / "g.csv").read_text().strip() == GRADE_HEADER.strip()


def test_hours_by_course_totals(tmp_path):
    tracker = make_tracker(tmp_path)
    tracker.add_session(StudySession("2025-09-01", "Calculus", 2))
    tracker.add_session(StudySession("2025-09-02", "Calculus", 1))
    tracker.add_session(StudySession("2025-09-03", "Chemistry", 4))

    result = tracker.hours_by_course().set_index("course")
    assert result.loc["Calculus", "total_hours"] == 3
    assert result.loc["Calculus", "sessions"] == 2
    assert result.loc["Calculus", "avg_session_hours"] == 1.5
    assert result.loc["Chemistry", "total_hours"] == 4
    assert list(tracker.hours_by_course()["course"]) == ["Chemistry", "Calculus"]


def test_hours_counts_toward_next_exam_only(tmp_path):
    tracker = make_tracker(tmp_path)
    for day, hours in (("2025-09-01", 2), ("2025-09-10", 1), ("2025-09-12", 4)):
        tracker.add_session(StudySession(day, "Calculus", hours))
    tracker.add_session(StudySession("2025-09-05", "Chemistry", 9))
    tracker.add_grade(GradeRecord("2025-09-10", "Calculus", "exam", "Midterm", 70))
    tracker.add_grade(GradeRecord("2025-09-20", "Calculus", "exam", "Final", 85))

    result = tracker.hours_per_assessment().set_index("assessment_name")
    assert result.loc["Midterm", "hours"] == 3
    assert result.loc["Final", "hours"] == 4


def test_malformed_rows_are_dropped_and_counted(tmp_path):
    (tmp_path / "s.csv").write_text(
        SESSION_HEADER
        + "2025-09-01,Calculus,2,good row\n"
        + "not-a-date,Calculus,2,bad date\n"
        + "2025-09-02,Calculus,abc,bad hours\n"
        + "2025-09-03,,2,blank course\n"
        + "2025-09-04,Calculus,25,over 24 hours\n"
    )
    tracker = make_tracker(tmp_path)
    assert len(tracker.sessions) == 1
    assert tracker.sessions.loc[0, "note"] == "good row"
    assert tracker.skipped_rows == 4
