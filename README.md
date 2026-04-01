 # Multivariable Regression – House Price Prediction
A machine learning project that applies **multivariable linear regression** to predict house prices using the Boston Housing dataset.
## Overview
This notebook explores how multiple features of a neighborhood influence the median house value (`MEDV`). The workflow covers exploratory data analysis, feature selection, outlier removal, model training, and evaluation.
## Dataset
The file `houses.csv` contains 506 records with the following features:
| Column   | Description |
|----------|-------------|
| `CRIM`   | Per capita crime rate by town |
| `ZN`     | Proportion of residential land zoned for large lots |
| `INDUS`  | Proportion of non-retail business acres per town |
| `CHAS`   | Charles River dummy variable (1 if tract bounds river, 0 otherwise) |
| `NX`     | Nitric oxide concentration (parts per 10 million) |
| `RM`     | Average number of rooms per dwelling |
| `AGE`    | Proportion of owner-occupied units built before 1940 |
| `DIS`    | Weighted distances to five Boston employment centres |
| `RAD`    | Index of accessibility to radial highways |
| `TAX`    | Full-value property tax rate per $10,000 |
| `PTRATIO`| Pupil-teacher ratio by town |
| `B`      | `1000(Bk - 0.63)²` where `Bk` is the proportion of Black residents |
| `LSTAT`  | Percentage of lower-status population |
| `MEDV`   | **Target** – Median value of owner-occupied homes (in $1,000s) |
## Project Structure
```
Regresion-multivariable/
├── Regresion Multivariable.ipynb   # Main notebook
├── houses.csv                      # Dataset
└── README.md                       # This file
```
## Workflow
1. **Exploratory Data Analysis** – Load data, inspect types/stats, and visualise a correlation heatmap.
2. **Baseline Model** – Train a linear regression model on all features.
3. **Feature Selection** – Retrain with a curated subset of the most relevant features: `CRIM`, `ZN`, `INDUS`, `RM`, `NX`, `AGE`, `RAD`, `PTRATIO`, `LSTAT`.
4. **Outlier Removal** – Identify and remove outliers in `MEDV` using the IQR method.
5. **Final Model** – Retrain on the cleaned dataset and compare performance.
6. **Feature Importance** – Rank variables by the magnitude of their standardised coefficients.
## Evaluation Metrics
| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error |
| RMSE   | Root Mean Squared Error |
| R²     | Coefficient of Determination |
## Requirements
- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- jupyter
Install all dependencies with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```
## Running the Notebook
```bash
jupyter notebook "Regresion Multivariable.ipynb"
```
## Results
After removing outliers, the model achieves noticeably lower error rates, demonstrating the importance of data cleaning in regression tasks. Feature importance analysis shows that `LSTAT` (lower-status population) and `RM` (number of rooms) are the strongest predictors of house price.
