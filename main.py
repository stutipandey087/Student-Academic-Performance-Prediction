from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

DATA = Path(__file__).parent / "data" / "student_performance.csv"

def main():
    df = pd.read_csv(DATA)
    features = ["study_hours_per_day", "attendance_percentage", "previous_exam_score"]
    X, y = df[features], df["final_exam_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Student Performance Prediction")
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R-squared: {r2_score(y_test, predictions):.3f}")

    example = pd.DataFrame([{
        "study_hours_per_day": 3.5,
        "attendance_percentage": 85,
        "previous_exam_score": 72
    }])
    print(f"Example estimated score: {model.predict(example)[0]:.1f}/100")

if __name__ == "__main__":
    main()
