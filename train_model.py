import argparse
import os
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="Train a gesture recognition model from CSV data.")
    parser.add_argument("--data", "-d", default="gesture_data.csv", help="Path to the gesture dataset CSV file.")
    parser.add_argument("--model", "-m", default="gesture_model.pkl", help="Output path for the trained model file.")
    parser.add_argument("--report", "-r", default="training_report.txt", help="Output path for the evaluation report.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Share of data reserved for test set.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees in the RandomForest classifier.")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")

    data = pd.read_csv(args.data)
    if data.shape[1] < 2:
        raise ValueError("Dataset must contain at least one label column and one feature column.")

    X = data.iloc[:, 1:]
    y = data.iloc[:, 0]

    stratify = y if len(y.unique()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    confusion = confusion_matrix(y_test, y_pred, labels=model.classes_)

    os.makedirs(os.path.dirname(args.model) or ".", exist_ok=True)
    with open(args.model, "wb") as f:
        pickle.dump(model, f)

    report_lines = [
        "MODEL EVALUATION",
        "==============================",
        f"Data: {args.data}",
        f"Model: {args.model}",
        f"Report: {args.report}",
        f"Test size: {args.test_size}",
        f"Random state: {args.random_state}",
        f"Number of classes: {len(y.unique())}",
        f"Accuracy: {accuracy * 100:.2f}%",
        "",
        "Classification Report:",
        report,
        "Confusion Matrix:",
        ",".join(map(str, model.classes_)),
    ]
    report_lines.extend([",".join(map(str, row)) for row in confusion])

    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n==============================")
    print("MODEL EVALUATION")
    print("==============================")
    print(f"Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print(report)
    print(f"Saved model to: {args.model}")
    print(f"Saved report to: {args.report}")


if __name__ == "__main__":
    main()