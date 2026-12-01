import pandas as pd
import pytest

from analysis import GradePredictor
from models import InsufficientDataError

hours = [float(h) for h in range(11)]
BASELINE = pd.DataFrame({"study_hours": hours, "grade": [40 + 5 * h for h in hours]})


def personal(rows):
    return pd.DataFrame(rows, columns=["course", "hours", "score"])


def test_fit_line():
    model = GradePredictor.fit(hours, [40 + 5 * h for h in hours])
    assert model.slope == pytest.approx(5)
    assert model.intercept == pytest.approx(40)
    assert model.r_squared == pytest.approx(1)


def test_identical_hours_raises():
    with pytest.raises(InsufficientDataError):
        GradePredictor.fit([3, 3, 3, 3, 3], [60, 65, 70, 75, 80])


def test_too_many_hours():
    result = GradePredictor(BASELINE).predict(30)
    assert result.predicted_score == 100
    assert any("outside" in w for w in result.warnings)
    assert any("limited" in w for w in result.warnings)


def test_predict_personal_or_baseline():
    predictor = GradePredictor(BASELINE)
    calculus = [("Calculus", h, 50 + 6 * h + (h % 2)) for h in (1, 2, 3, 4, 5)]
    chemistry = [("Chemistry", 2, 60), ("Chemistry", 6, 80)]

    both = personal(calculus + chemistry)
    assert predictor.predict(4, course="Calculus", personal_data=both).model_used == "course"
    assert predictor.predict(4, course="Chemistry", personal_data=both).model_used == "personal"
    assert predictor.predict(4, course="Chemistry", personal_data=personal(chemistry)).model_used == "baseline"
    assert predictor.predict(4, course="Chemistry", personal_data=None).model_used == "baseline"
