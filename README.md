# Startup Profit Prediction with Multiple Linear Regression

Estimate profit for 50 startups using spending on R&D, administration and marketing, plus the startup’s state.<br>
Compare the full model’s predictions with a separate statistical summary for R&D spending alone.

## Prerequisites

- Python 3 with NumPy, pandas, Matplotlib, scikit-learn and statsmodels.
- Use the included [50_Startups.csv](./50_Startups.csv) in the same directory as the [Python script](./multiple_linear_regression%28Dataset%29.py).

```bash
python -m pip install numpy pandas matplotlib scikit-learn statsmodels
```

## How it works

pandas reads the first four columns as inputs and `Profit` as the target. scikit-learn’s `LabelEncoder` assigns each state a code. `ColumnTransformer` and `OneHotEncoder` turn the codes into indicator columns. Dropping the first indicator leaves one state as the reference category.

The script then fits two models with different purposes.

| | Multiple linear regression | Ordinary least squares summary |
| --- | --- | --- |
| Library | scikit-learn | statsmodels |
| Inputs | Three spending fields and two state indicators | Intercept and R&D spend |
| Rows | 40 for training, 10 for testing | All 50 |
| Output | Test predictions stored in `y_pred` | Coefficients, standard errors and fit statistics printed in the terminal |

The second fit adds a column of ones with NumPy and selects columns `[0, 3]` from the transformed matrix. With this dataset those columns represent the intercept and R&D spend. The selection is fixed in the script, so the summary describes only that reduced model.

## Run the example

From the repository root, run the script with its filename in quotes.

```bash
python "multiple_linear_regression(Dataset).py"
```

To inspect the first model’s test predictions, add this line immediately after `y_pred` is calculated.

```python
print(pd.DataFrame({"Actual": y_test, "Predicted": y_pred}).round(2))
```

For a dataset with a different row count, change `np.ones((50,1))` to `np.ones((len(X), 1))`. Check the feature positions again if the set of states changes.
