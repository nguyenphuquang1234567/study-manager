import datetime as dt

import pytest

from models import GradeRecord, InvalidEntryError, StudySession


def test_negative_hours_raises():
    with pytest.raises(InvalidEntryError):
        StudySession(dt.date.today(), "Chemistry", -2)


def test_above_100_grade():
    with pytest.raises(InvalidEntryError):
        GradeRecord(dt.date.today(), "Chemistry", "exam", "midterm", 200)


def test_negative_grade():
    with pytest.raises(InvalidEntryError):
        GradeRecord(dt.date.today(), "Chemistry", "exam", "midterm", -200)


def test_100_0_grades():
    A = GradeRecord(dt.date.today(), "Chemistry", "exam", "midterm", 100)
    F = GradeRecord(dt.date.today(), "Chemistry", "exam", "midterm", 0)
    assert A.score == 100
    assert F.score == 0
