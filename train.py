from pathlib import Path

from fraud_model import create_submission, load_model, train_model

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "iraq_fraud_train.csv"
TEST_CSV = BASE_DIR / "iraq_fraud_test.csv"
MODEL_PATH = BASE_DIR / "artifacts" / "fraud_model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
SUBMISSION_PATH = BASE_DIR / "submission_track2.csv"


def main() -> None:
    metrics = train_model(TRAIN_CSV, MODEL_PATH, METRICS_PATH)
    bundle = load_model(MODEL_PATH)
    submission = create_submission(TEST_CSV, bundle, SUBMISSION_PATH)
    print(f"Selected model: {metrics['selected_model']}")
    print(f"5-fold metrics: {metrics['cross_validation_metrics'][metrics['selected_model']]}")
    print(f"Holdout metrics: {metrics['validation_metrics'][metrics['selected_model']]}")
    print(f"Submission rows: {len(submission)}")
    print(f"Submission file: {SUBMISSION_PATH}")
    print(f"Model file: {MODEL_PATH}")


if __name__ == "__main__":
    main()
