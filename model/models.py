import numpy as np
import os
import json
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from xgboost import XGBClassifier


def load_dataset(path):
    """
    Loads extracted features (X) and labels (y) from a compressed .npz archive.
    """
    data = np.load(path)
    return data["X"], data["y"]


def evaluate_model(model, X, y):
    """
    Performs model prediction on the given data and calculates basic metrics.
    Given the imbalanced dataset, a 'macro' average is used, which calculates 
    the score independently for each class and then averages them.
    """
    y_pred = model.predict(X)

    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average='macro', zero_division=0)),
        "recall": float(recall_score(y, y_pred, average='macro', zero_division=0)),
        "f1": float(f1_score(y, y_pred, average='macro', zero_division=0))
    }

    return metrics, y_pred


def print_metrics(name, metrics):
    """Helper function for formatted output of the resulting metrics to the console."""
    print(f"\n{name}")
    print("-" * len(name))
    print(f"accuracy : {metrics['accuracy']:.4f}")
    print(f"precision: {metrics['precision']:.4f}")
    print(f"recall   : {metrics['recall']:.4f}")
    print(f"f1       : {metrics['f1']:.4f}")


def main():
    """
    Main script for training models. 
    Loads data, defines a set of classifiers, trains them, evaluates them on 
    the test set, and saves the best model (based on F1-score) to disk.
    """
    print("Loading datasets...")

    X_train, y_train = load_dataset("train_features.npz")
    X_test, y_test = load_dataset("test_features.npz")

    print("Train:", X_train.shape)
    print("Test :", X_test.shape)

    # Calculate weight for the minority class (handling the heavily imbalanced dataset)
    pos_weight = (len(y_train) - np.sum(y_train)) / (np.sum(y_train) + 1e-9)

    # Definition of tested classifiers and their hyperparameters
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),  # Logistic regression requires data standardization
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=42
        ),

        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42
        ),

        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss"
        )
    }

    results = {}

    best_model = None
    best_score = -1
    best_name = None
    best_y_pred = None

    # Training and evaluation loop across all defined models
    for name, model in models.items():

        print("\n==============================")
        print("Training model:", name)

        # Train the model on the training set
        model.fit(X_train, y_train)

        test_metrics, y_pred = evaluate_model(model, X_test, y_test)

        print_metrics(f"{name} (test)", test_metrics)

        results[name] = {
            "test": test_metrics
        }

        # Save information about the currently best model (based on macro F1-score)
        if test_metrics["f1"] > best_score:
            best_score = test_metrics["f1"]
            best_model = model
            best_name = name
            best_y_pred = y_pred

    print("\n==============================")
    print("Best model:", best_name)

    # Detailed results output for the winning model (including True/False Positives)
    print("\nDetailed report:\n")
    print(classification_report(y_test, best_y_pred))

    res_dir = "results"
    os.makedirs(res_dir, exist_ok=True)

    # Serialize and save the winning model
    joblib.dump(best_model, os.path.join(res_dir, "best_model.pkl"))

    # Save the resulting metrics of all models for further analysis in the bachelor's thesis
    with open(os.path.join(res_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print("\nBest model saved to:", os.path.join(res_dir, "best_model.pkl"))
    print("Results saved to:", os.path.join(res_dir, "results.json"))


if __name__ == "__main__":
    main()