# Student Performance Prediction (Practice Project)

A beginner-friendly Python machine-learning demo that estimates a final exam score
from study hours, attendance, and previous exam score.

## Important
The CSV dataset included here is **synthetic practice data generated for this demo**.
It is not real student data and must not be described as results from a previous college project.

## Tools
- Python
- pandas
- scikit-learn
- Random Forest Regression

## Files
- `main.py` — loads data, trains and evaluates the model
- `data/student_performance.csv` — synthetic practice dataset
- `requirements.txt` — Python dependencies

## Run
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `python main.py`.

## Workflow
Load data → select features and target → split into train/test sets →
train Random Forest Regressor → evaluate using MAE and R-squared →
make an illustrative prediction.

## Limitations
This is a small synthetic-data learning project, not a validated real-world
student assessment tool. Do not use it to make decisions about actual students.
