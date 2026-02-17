# Sleep-Diet Predictor

Predicts the probability of overeating based on sleep duration using logistic regression.

## Hypothesis

There is a [scientific correlation](https://pubmed.ncbi.nlm.nih.gov/27804960/) between insufficient sleep and increased caloric intake. This project uses personal biometric data to build a predictive model for overeating behavior.

## Data sources

- **AutoSleep** (iOS sleep tracking app) — exported as `AutoSleep-data.csv`
- **MacroFactor** (nutrition tracking app) — exported as `MacroFactor-data.xlsx`

## How it works

1. Loads and merges sleep + diet data by date
2. Creates a binary target: did calories exceed the daily target by 500+ kcal?
3. Trains a logistic regression model on hours slept and calorie target
4. Evaluates with stratified train/test split and 5-fold cross-validation
5. Predicts overeating probability for new inputs

## Setup

```bash
pip install -r requirements.txt
```

Place your data files (`AutoSleep-data.csv`, `MacroFactor-data.xlsx`) in the project root, then open and run `main.ipynb`.

## Limitations

- **Small dataset** (~30 records): results may not generalize and are subject to high variance.
- **Only 2 features**: sleep hours and calorie target. Factors like exercise, stress, and meal timing are not captured.
- **Personal data**: the model is trained on one individual's data and is not intended for general use.
- **Binary threshold**: the 500 kcal overeating threshold is arbitrary and configurable via `OVEREAT_THRESHOLD`.
