# Predicting Ship Fuel Consumption

A regression model that predicts fuel consumption (in litres) for a given voyage, using 1,440 ship voyage records in the Nigerian waterways.

Individual assignment for INSY 674 (Enterprise Data Science), McGill MMA, Fall 2026.

This project adapts the steps of the end-to-end machine learning project from Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd edition) to a new dataset and use case: predicting ship fuel consumption. The goal was to practice each step of the data science lifecycle on a regression problem.

## Why it matters

Being able to predict fuel consumption ahead of a voyage is very important in the shipping industry. It supports voyage planning, cost estimation, and performance monitoring for chartering operations.

As an Operations Analyst in vessel performance monitoring, I would often provide our charterer clients bunker estimates for their vessels, using distance to go, a sea margin for expected weather, and their average daily fuel consumption (or their charter party agreed daily fuel consumption). Our voyages were much longer than these short voyages in the Nigerian waterways, so our consumption estimates were metric tons, not litres.

## Data

The dataset's 10 columns are: ship_id, ship_type, route_id, month, distance, fuel_type, fuel_consumption, CO2_emissions, weather_conditions, and engine_efficiency.

- **Predictors used:** distance, ship type, route, month, fuel type, and weather conditions
- **Excluded:** ship_id (made up numbers, not real IMO numbers), CO2_emissions (too strongly correlated with fuel_consumption, r ≈ 0.997) and engine_efficiency (almost no correlation to fuel_consumption, r ≈ -0.039)

This data is definitely synthetic. The distances do not match up based on the itinerary (e.g. Apapa is a port inside Lagos, so Lagos-Apapa should be a very short voyage, but the data gives it distances of about 134), and the data is far too clean.

![Distance vs fuel consumption](images/distance_vs_fuel_consumption.png)

## Approach

- **Split:** 80/20 train/test split, stratified on distance categories, with a fixed random seed
- **Data cleaning:** no missing values or duplicate rows. Isolation Forest flagged 401 of 1,152 training rows as potential outliers, but they were kept since that seemed like a lot to exclude from a dataset that is already not huge
- **Preprocessing pipeline:** median imputer and standard scaling for distance; most-frequent imputer and one-hot encoding for the categorical columns (26 features total)
- **Model:** Random Forest Regressor, evaluated with 10-fold cross-validation
- **Fine-tuning:** grid search over `max_features` (4, 12, 20, 26) with 3-fold cross-validation; 12 produced the lowest RMSE

## Results

| | RMSE (litres) |
|---|---|
| Training set | 392 |
| Cross-validation (mean of 10 folds) | 1,037 |
| Test set (final model) | 1,038 (95% CI: 880–1,254) |

- The training error is much lower than the cross-validated error (392.2 vs 1036.80), which usually means that the model has overfit the training set.
- The test RMSE (1037.56) is very close to the 1037 from the cross validation, which shows the final model performs pretty consistently.
- The test RMSE is about a fifth of the spread in fuel consumption across test voyages (standard deviation ≈ 4,820 L), which gives an R² of about 0.95 (calculated from the test RMSE and the test set). The model explains about 95% of the variation in fuel consumption, but an error of about 1,000 L is large for the shortest voyages.
- Distance and ship types are relied on the most when predicting fuel consumption (feature importance of 0.68 for distance and 0.22 for Tanker Ship).

## How to run

1. The dataset (`ship_fuel_efficiency.csv`) is included in this repo, in the same folder as `ship_fuel_consumption_regression.ipynb`.
2. Install the packages: `pip install -r requirements.txt`
3. Run the notebook from top to bottom.

## Acknowledgements

This notebook is adapted from the end-to-end machine learning project notebook ([02_end_to_end_machine_learning_project.ipynb](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb)) from Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd edition, O'Reilly), as assigned in INSY 674.

Dataset: [Ship Fuel Consumption & CO2 Emissions Analysis](https://www.kaggle.com/datasets/jeleeladekunlefijabi/ship-fuel-consumption-and-co2-emissions-analysis) by Fijabi J. Adekunle on Kaggle, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The copy of the dataset in this repo is shared under the same licence.
