# Synthetic Heart Disease Prediction

This project contains a lightweight, dependency-free machine learning pipeline that trains a logistic regression model (implemented from scratch) on the provided **Synthetic Heart Disease Prediction Dataset**.

## Dataset

* File: `synthetic_heart_disease_dataset.csv`
* Records: 50,000
* Features: 20 + binary target (`Heart_Disease`)

## How it works

1. The dataset is loaded with Python's built-in `csv` module (no external dependencies).
2. Numeric, binary, and categorical features are standardized. Categorical values are one-hot encoded.
3. A logistic regression classifier is trained with batch gradient descent.
4. The script evaluates the model on a hold-out test set and prints classification metrics as well as a few prediction examples.

## Usage

```bash
python main.py --epochs 50 --learning-rate 0.05 --test-size 0.2 --data synthetic_heart_disease_dataset.csv
```

**Arguments**

| Flag | Description | Default |
| --- | --- | --- |
| `--data` | Path to the CSV dataset | `synthetic_heart_disease_dataset.csv` |
| `--learning-rate` | Learning rate for gradient descent | `0.1` |
| `--epochs` | Number of training epochs | `300` |
| `--test-size` | Fraction of rows used for testing | `0.2` |

The script prints running loss (every 50 epochs), overall accuracy, precision, recall, F1-score, and a handful of example predictions with probabilities.

## Example Output

```
Loading dataset from synthetic_heart_disease_dataset.csv
Loaded 50,000 rows
Training logistic regression model...
Epoch 0050 - loss: 0.4663
Evaluating on the test set...
Accuracy: 0.9213
Precision: 0.9285
Recall: 0.8985
F1: 0.9133
```

Feel free to tweak the hyperparameters or extend the script with additional models and visualizations.
