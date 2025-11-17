import argparse
import csv
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

TARGET_COLUMN = "Heart_Disease"
NUMERIC_COLUMNS = [
    "Age",
    "Weight",
    "Height",
    "BMI",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart_Rate",
    "Blood_Sugar_Fasting",
    "Cholesterol_Total",
]
CATEGORICAL_COLUMNS = [
    "Gender",
    "Smoking",
    "Alcohol_Intake",
    "Physical_Activity",
    "Diet",
    "Stress_Level",
]
BINARY_COLUMNS = [
    "Hypertension",
    "Diabetes",
    "Hyperlipidemia",
    "Family_History",
    "Previous_Heart_Attack",
]


def load_rows(dataset_path: Path) -> List[Dict[str, str]]:
    with dataset_path.open("r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


class FeatureTransformer:
    def __init__(self):
        self.category_levels: Dict[str, List[str]] = {}
        self.feature_names: List[str] = []
        self.means: List[float] = []
        self.stds: List[float] = []
        self.fitted = False

    def fit(self, rows: Sequence[Dict[str, str]]):
        for column in CATEGORICAL_COLUMNS:
            levels = sorted({row[column] for row in rows})
            self.category_levels[column] = levels

        raw_matrix = [self._vectorize(row) for row in rows]
        if not raw_matrix:
            raise ValueError("No rows provided for fitting the transformer")

        self.feature_names = self._build_feature_names()
        n_features = len(raw_matrix[0])
        n_samples = len(raw_matrix)
        self.means = [0.0] * n_features
        for features in raw_matrix:
            for idx, value in enumerate(features):
                self.means[idx] += value
        self.means = [value / n_samples for value in self.means]

        self.stds = [0.0] * n_features
        for features in raw_matrix:
            for idx, value in enumerate(features):
                diff = value - self.means[idx]
                self.stds[idx] += diff * diff
        self.stds = [math.sqrt(value / n_samples) for value in self.stds]
        self.fitted = True

    def transform_rows(self, rows: Sequence[Dict[str, str]]) -> List[List[float]]:
        if not self.fitted:
            raise RuntimeError("FeatureTransformer must be fitted before calling transform")

        transformed: List[List[float]] = []
        for row in rows:
            raw_features = self._vectorize(row)
            scaled = []
            for idx, value in enumerate(raw_features):
                std = self.stds[idx] if self.stds[idx] > 1e-8 else 1.0
                scaled.append((value - self.means[idx]) / std)
            transformed.append(scaled)
        return transformed

    def _build_feature_names(self) -> List[str]:
        names: List[str] = []
        names.extend(NUMERIC_COLUMNS)
        names.extend(BINARY_COLUMNS)
        for column in CATEGORICAL_COLUMNS:
            for level in self.category_levels[column]:
                names.append(f"{column}={level}")
        return names

    def _vectorize(self, row: Dict[str, str]) -> List[float]:
        features: List[float] = []
        for column in NUMERIC_COLUMNS:
            features.append(float(row[column]))
        for column in BINARY_COLUMNS:
            features.append(float(row[column]))
        for column in CATEGORICAL_COLUMNS:
            levels = self.category_levels.get(column, [])
            value = row[column]
            for level in levels:
                features.append(1.0 if value == level else 0.0)
        return features


class LogisticRegressionGD:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 300, l2: float = 0.0, verbose: bool = False):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.verbose = verbose
        self.weights: List[float] = []
        self.bias: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]):
        n_samples = len(X)
        if n_samples == 0:
            raise ValueError("Training data is empty")
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for epoch in range(1, self.epochs + 1):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            loss = 0.0
            for features, label in zip(X, y):
                linear_output = self._linear_combination(features)
                prediction = self._sigmoid(linear_output)
                error = prediction - label
                grad_b += error
                for idx, value in enumerate(features):
                    grad_w[idx] += error * value
                loss += self._log_loss(label, prediction)
            for idx in range(n_features):
                grad = grad_w[idx] / n_samples + self.l2 * self.weights[idx]
                self.weights[idx] -= self.learning_rate * grad
            self.bias -= self.learning_rate * (grad_b / n_samples)

            if self.verbose and epoch % 50 == 0:
                avg_loss = loss / n_samples
                print(f"Epoch {epoch:04d} - loss: {avg_loss:.4f}")

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self._sigmoid(self._linear_combination(features)) for features in X]

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> List[int]:
        return [1 if prob >= threshold else 0 for prob in self.predict_proba(X)]

    def _linear_combination(self, features: Sequence[float]) -> float:
        return sum(weight * value for weight, value in zip(self.weights, features)) + self.bias

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _log_loss(y_true: int, y_pred: float) -> float:
        epsilon = 1e-12
        y_pred = min(max(y_pred, epsilon), 1 - epsilon)
        return -(y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))


def train_test_split(rows: Sequence[Dict[str, str]], test_size: float = 0.2, seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    indices = list(range(len(rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_index = int(len(rows) * (1 - test_size))
    train_rows = [rows[idx] for idx in indices[:split_index]]
    test_rows = [rows[idx] for idx in indices[split_index:]]
    return train_rows, test_rows


def extract_targets(rows: Sequence[Dict[str, str]]) -> List[int]:
    return [int(row[TARGET_COLUMN]) for row in rows]


def binary_classification_report(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * precision * recall / (precision + recall)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
    }


def run_pipeline(dataset_path: Path, learning_rate: float, epochs: int, test_size: float):
    print(f"Loading dataset from {dataset_path}")
    rows = load_rows(dataset_path)
    print(f"Loaded {len(rows):,} rows")

    train_rows, test_rows = train_test_split(rows, test_size=test_size)
    transformer = FeatureTransformer()
    transformer.fit(train_rows)
    X_train = transformer.transform_rows(train_rows)
    y_train = extract_targets(train_rows)
    X_test = transformer.transform_rows(test_rows)
    y_test = extract_targets(test_rows)

    print("Training logistic regression model...")
    model = LogisticRegressionGD(learning_rate=learning_rate, epochs=epochs, l2=0.001, verbose=True)
    model.fit(X_train, y_train)

    print("Evaluating on the test set...")
    probabilities = model.predict_proba(X_test)
    predictions = [1 if prob >= 0.5 else 0 for prob in probabilities]
    report = binary_classification_report(y_test, predictions)
    for metric, value in report.items():
        print(f"{metric.title()}: {value:.4f}")

    print("\nSample predictions (probability of heart disease):")
    for idx in range(min(5, len(X_test))):
        print(f"Example {idx+1}: prob={probabilities[idx]:.3f} -> predicted={predictions[idx]} (actual={y_test[idx]})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple logistic regression model for heart disease prediction.")
    parser.add_argument("--data", type=Path, default=Path("synthetic_heart_disease_dataset.csv"), help="Path to the dataset CSV file")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="Learning rate for gradient descent")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data to reserve for testing")
    return parser.parse_args()


def main():
    args = parse_args()
    run_pipeline(args.data, args.learning_rate, args.epochs, args.test_size)


if __name__ == "__main__":
    main()
