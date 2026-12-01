# Study Manager

CSDS 237 final project by Quang Nguyen and Ronald Han.

## Project Description

Many students do not know how their study time relates to their grades. Study Manager lets a student log study sessions and quiz or exam scores, see statistics about them, and predict the score of an upcoming quiz or exam from the hours studied.

It is made for students who want to track their study time and see how it relates to their results.

![The Prediction tab with the sample data](docs/screenshot.jpg)

## Features

- **Log Study:** save a study session (date, course, hours, optional note) and filter past sessions by course.
- **Log Grade:** save a quiz or exam score from 0 to 100 and filter past grades by course.
- **Statistics:** total hours, number of sessions, average session length and average score, the correlation between hours and scores, and a summary table per course. Charts show hours per course, hours per week and grade history.
- **Prediction:** predict a score from study hours, with the regression statistics, a plain-language explanation, warnings and a chart.
- **Sample data:** fill the app with example data from the sidebar.
- **Error handling:** invalid input, damaged CSV files, unusable rows, a missing Kaggle file and too little data for a regression all show a message instead of crashing the app.

## Installation

You need Python 3.10 or newer. We tested Python 3.10, 3.13 and 3.14.

Open a terminal in the project folder (the one that contains `app.py`) and create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows, use these two commands instead:

```bat
py -m venv .venv
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## How to Run

With the virtual environment active, run this in the project folder:

```bash
streamlit run app.py
```

The app opens in your browser, usually at http://localhost:8501. If Streamlit asks for an email address the first time, press Enter to skip it. Press Ctrl+C in the terminal to stop the app.

The app starts with no sessions or grades. To try it with example data:

1. In the sidebar, tick **I understand, replace my data**. Loading the sample data overwrites any sessions and grades you have saved.
2. Click **Load sample data**.
3. Open the **Prediction** tab. Calculus has 6 grades, so it uses its own model. Chemistry has only 3, so it uses the model for all courses.

## How to Test

```bash
pytest
```

There are 13 tests. They cover input validation, loading CSV files, skipping unusable rows, study-hour totals, matching study sessions to assessments, the regression, the 0-100 score limit and the choice of model. The file tests use temporary folders, so they never change your data.

## Data

All data is stored in CSV files in the `data/` folder. Nothing has to be downloaded.

| File | Contents | Columns |
|---|---|---|
| `dataset_study.csv` | Kaggle data for the baseline model (5,000 rows) | `student_id`, `study_hours`, `grade` |
| `study_log.csv` | Your study sessions, created on the first run | `date`, `course`, `hours`, `note` |
| `grades.csv` | Your grades, created on the first run | `date`, `course`, `assessment_type`, `assessment_name`, `score` |
| `sample_study_log.csv` | 34 example study sessions | same as `study_log.csv` |
| `sample_grades.csv` | 9 example grades | same as `grades.csv` |

- **The Kaggle data is synthetic.** It comes from the [Study Hours vs Grades Dataset](https://www.kaggle.com/datasets/andreylss/study-hours-vs-grades-dataset) by Andrey Silva (MIT license). Its author generated the grades as 40 + 5 × hours plus random noise, limited to 0-100. The hours in the file range from 0 to 10. If the file is missing, download it from that page and put it in `data/`.
- **The sample data is made up** to demonstrate the app. It does not describe a real student.

## How the Prediction Works

1. **Hours per assessment.** Each study session counts toward the next quiz or exam in the same course, on or after the day of the session. The app uses `pandas.merge_asof` to match them, then adds up the hours for each assessment. Assessments in the same course on the same day share the same hours.
2. **Regression.** `scipy.stats.linregress` fits the line `score = intercept + slope × hours`. The app also shows R squared, the p-value and the number of data points.
3. **Choosing a model.** The app uses the first model that has at least 5 assessments and does not have the same study hours for every assessment:
   1. **This course:** your assessments in the selected course.
   2. **All courses:** all of your assessments.
   3. **Kaggle baseline:** the Kaggle data, used when neither of your own models can be fitted. Its line is about `score = 39.7 + 5.01 × hours` (R squared 0.68).
4. **Limits and warnings.** Predictions are limited to 0-100. The app warns you when that limit changes the result, when the hours are outside the range of the model's data, and when the trend in your own data is not statistically significant (p ≥ 0.05).

Your own models are fitted again for every prediction, so new grades are used right away.

## Project Structure

```
study-manager/
|-- app.py                  Streamlit interface
|-- models.py               StudySession, GradeRecord and custom exceptions
|-- data_processing.py      CSV loading and saving, StudyTracker, Pandas statistics
|-- analysis.py             SciPy regression: GradePredictor, LinearModel, PredictionResult
|-- visualization.py        Matplotlib charts
|-- data/                   Kaggle data, sample data and your saved data
|-- docs/screenshot.jpg     Screenshot used in this README
|-- tests/
|   |-- test_models.py
|   |-- test_data_processing.py
|   |-- test_analysis.py
|-- pytest.ini              Lets the tests import the modules
|-- requirements.txt        Required packages
```

## Known Limitations

- The model uses only study hours. It ignores difficulty, sleep, prior knowledge and whether the assessment is a quiz or an exam.
- Only hours since the previous assessment in the course count, although earlier studying can also help.
- A model based on only a few grades can change a lot when one grade is added.
- The app switches from one model to the next at 5 assessments instead of combining them, so a prediction can jump at that point.
- The baseline uses synthetic data, so it does not show how real students perform.
- The regression shows a relationship, not proof that more studying causes higher scores.
- The app is designed for one user on one computer.

## Team Contributions

### Quang Nguyen

- Project setup, Kaggle data and sample data
- Data classes, input validation and custom exceptions (`models.py`)
- CSV loading and cleaning, saved data and Pandas statistics (`data_processing.py`)
- SciPy regression and choice of prediction model (`analysis.py`)
- README, package versions and final fixes to the forms, tabs and tests

### Ronald Han

- Streamlit interface with four tabs, sample data loading and error messages (`app.py`)
- Matplotlib charts (`visualization.py`)
- Automated tests for validation, data processing and prediction (`tests/`)
