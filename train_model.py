import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "student_marks.csv"
MODEL_PATH = "marks_model.pkl"


def create_sample_dataset(path: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 400

    study_hours = np.round(rng.uniform(0.5, 10.0, rows), 1)
    attendance = np.round(rng.uniform(45.0, 100.0, rows), 1)
    previous_marks = np.round(rng.uniform(35.0, 98.0, rows), 1)
    sleep_hours = np.round(rng.uniform(4.0, 9.5, rows), 1)
    assignments_done = np.round(rng.uniform(40.0, 100.0, rows), 1)

    final_marks = (
        0.35 * previous_marks
        + 3.2 * study_hours
        + 0.22 * attendance
        + 0.15 * assignments_done
        + 1.1 * (8.0 - np.abs(sleep_hours - 7.5))
        + rng.normal(0, 3.0, rows)
    )
    final_marks = np.clip(np.round(final_marks, 2), 0, 100)

    df = pd.DataFrame(
        {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "sleep_hours": sleep_hours,
            "assignments_done": assignments_done,
            "final_marks": final_marks,
        }
    )
    df.to_csv(path, index=False)
    return df


def main() -> None:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = create_sample_dataset(DATA_PATH)

    features = [
        "study_hours",
        "attendance",
        "previous_marks",
        "sleep_hours",
        "assignments_done",
    ]
    X = df[features]
    y = df["final_marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"MAE: {mae:.2f} | R2 Score: {r2:.4f}")


if __name__ == "__main__":
    main()
