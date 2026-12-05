# California Housing Price Prediction

A machine learning project that predicts median California house values using **Multiple Linear Regression**.

## Project Overview

This notebook trains and evaluates a linear regression model on the scikit-learn California Housing dataset. The workflow covers exploratory data analysis, a reproducible train-test split, feature standardization, model training, performance evaluation, residual analysis, and model serialization.

## Dataset

The dataset is loaded with `sklearn.datasets.fetch_california_housing` and contains:

- **20,640** district-level observations
- **8** numeric feature columns
- Target: `MedHouseVal`, stored in the notebook as `Price`
- Target units: **hundreds of thousands of dollars** (`$100,000` units)
- Target values are effectively capped at **5.0** (`$500,000`)

### Features

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group |
| `HouseAge` | Median house age in the block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

## Workflow

1. Load and inspect the California Housing dataset.
2. Convert the data to a pandas DataFrame and add the target as `Price`.
3. Perform exploratory data analysis, including summaries and correlation analysis.
4. Separate features (`X`) from the target (`y`).
5. Split the data with `train_test_split(test_size=0.33, random_state=10)`: 13,828 training and 6,812 test observations.
6. Fit `StandardScaler` on the training features only, then transform both training and test features.
7. Fit `LinearRegression` on the standardized training data.
8. Evaluate test predictions and inspect residual assumptions.
9. Serialize the fitted model and scaler with `pickle` for deployment.

## Performance Metrics

Metrics below come from the notebook's saved execution output:

| Metric | Value |
|---|---:|
| Mean Absolute Error (MAE) | 0.5371056943007961 |
| Mean Squared Error (MSE) | 0.552233239936362 |
| Root Mean Squared Error (RMSE) | 0.743123973463622 |
| R² | 0.5935958526436639 |
| Adjusted R² | 0.5931 |

In dollar terms, RMSE is approximately **$74,312** because the target is measured in $100,000 units.

## Project Structure

```text
california-housing-price-prediction/
├── california_housing_prediction.ipynb
├── regressor.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd california-housing-price-prediction
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the notebook

```bash
python -m ipykernel install --user --name cal-housing --display-name "California Housing"
jupyter notebook california_housing_prediction.ipynb
```

Select the **California Housing** kernel in Jupyter, then run the notebook cells in order.

## Deployment Notes

Deployment must load both serialized objects and apply the scaler before prediction:

```python
import pickle

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

with open("regressor.pkl", "rb") as file:
    model = pickle.load(file)

scaled_features = scaler.transform(raw_features)
predictions = model.predict(scaled_features)
```

Only load pickle files that you created and trust. Pickle deserialization can execute arbitrary code if a file is tampered with.
