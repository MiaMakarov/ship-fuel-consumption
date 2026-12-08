# Predicting Ship Fuel Consumption

This repo has two notebooks:

1. **Class assignment (simulated data):** a regression model that predicts fuel consumption (in litres) for a given voyage, using 1,440 ship voyage records in the Nigerian waterways.
2. **Real-world extension (EU MRV data):** the same pipeline applied to real fuel data reported by about 13,000 ships calling at EU ports in 2024.

| Notebook | Data | Best model | Test R² |
|---|---|---|---|
| `ship_fuel_consumption_regression.ipynb` | Simulated voyages (Nigeria) | Random forest | ≈0.95 |
| `mrv_real_world_fuel_consumption.ipynb` | Real ships (EU MRV 2024) | Random forest | 0.889 |

## Why it matters

Being able to predict fuel consumption ahead of a voyage is very important in the shipping industry. It supports voyage planning, cost estimation, and performance monitoring for chartering operations.

As an Operations Analyst in vessel performance monitoring, I would often provide our charterer clients bunker estimates for their vessels, using distance to go, a sea margin for expected weather, and their average daily fuel consumption (or their charter party agreed daily fuel consumption). Our voyages were much longer than these short voyages in the Nigerian waterways, so our consumption estimates were metric tons, not litres.

---

# Part 1: Class Assignment (Simulated Data)

Individual assignment for INSY 674 (Enterprise Data Science), McGill MMA, Fall 2026.

This project adapts the steps of the end-to-end machine learning project from Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd edition) to a new dataset and use case: predicting ship fuel consumption. The goal was to practice each step of the data science lifecycle on a regression problem.

## Data

The dataset's 10 columns are: ship_id, ship_type, route_id, month, distance, fuel_type, fuel_consumption, CO2_emissions, weather_conditions, and engine_efficiency.

- **Predictors used:** distance, ship type, route, month, fuel type, and weather conditions
- **Excluded:** ship_id (made up numbers, not real IMO numbers), CO2_emissions (too strongly correlated with fuel_consumption, r ≈ 0.997) and engine_efficiency (almost no correlation to fuel_consumption, r ≈ -0.039)

This data is definitely synthetic. The distances do not match up based on the itinerary (e.g. Apapa is a port inside Lagos, so Lagos-Apapa should be a very short voyage, but the data gives it distances of about 134), and the data is far too clean.

## Approach

- **Split:** 80/20 train/test split, stratified on distance categories, with a fixed random seed
- **Data cleaning:** no missing values or duplicate rows. Isolation Forest flagged 401 of 1,152 training rows as potential outliers, but they were kept since that seemed like a lot to exclude from a dataset that is already not huge
- **Preprocessing pipeline:** median imputer and standard scaling for distance; most-frequent imputer and one-hot encoding for the categorical columns (26 features total)
- **Model:** Random Forest Regressor, evaluated with 10-fold cross-validation
- **Fine-tuning:** grid search over max_features (4, 12, 20, 26) with 3-fold cross-validation; 12 produced the lowest RMSE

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

---

# Part 2: Real-World Extension (EU MRV Data)

Since the class assignment data was synthetic, I applied the same approach to real data. Under the EU MRV regulation, every ship over 5,000 gross tonnes that calls at an EU port must report its yearly fuel use and emissions. The reports are checked by an accredited verifier and published by the European Maritime Safety Agency (EMSA) on THETIS-MRV. Each row is one ship's full year in 2024.

## Data

- **Target:** total fuel consumption for the year (metric tonnes)
- **Predictors used:** time spent at sea, ship type, technical efficiency and ice class
- **Excluded:** CO₂ and other emissions (calculated from fuel, r ≈ 0.998) and the fuel per distance columns (calculated from the target, so using them would be data leakage)

Time at sea is used instead of distance because the file has no total distance. Technical efficiency is the ship's design efficiency rating (EEDI, EEXI or EIV). The file does not include ship size, so technical efficiency is used as a way to estimate it since bigger ships usually have lower values.

**Important:** the fuel figure is the total of all fuel types burned (such as heavy fuel oil, very low sulphur fuel oil, marine gas oil and LNG). The public file does not break this down by fuel type, so ships using different fuels are not fully comparable.

## Approach

- **Data cleaning:** removed 1,249 of 14,188 ships (ships with 0 fuel or 0 hours at sea, less than one day at sea, or more than 15 tonnes of fuel per hour). Technical efficiency was stored as text, so the number was pulled out and impossible values (0 or above 100) were set to missing
- **Split:** 80/20 train/test split, stratified on time at sea categories, with a fixed random seed
- **Preprocessing pipeline:** median imputer and standard scaling for the numerical columns; most-frequent imputer and one-hot encoding for the categorical columns
- **Models compared (10-fold cross-validation):** linear regression, linear regression with a time at sea × ship type interaction, random forest and gradient boosting
- **Fine-tuning:** grid search with 3-fold cross-validation for both the random forest and gradient boosting since their results were close

## Results

| Model | CV RMSE (tonnes) | CV R² |
|---|---|---|
| Linear regression | 2,888 | 0.655 |
| Linear + time at sea × ship type | 2,612 | 0.717 |
| Random forest (tuned) | 1,750 | 0.873 |
| Gradient boosting (tuned) | 1,779 | 0.869 |

- The tuned random forest was chosen as the final model. On the test set it has an RMSE of 1,662 tonnes (95% CI: 1,527–1,828) and an R² of 0.889.
- The tree models did much better than linear regression. Real fuel use does not follow a straight line. For example, the effect of technical efficiency depends on the ship type.
- Time at sea (0.423) and technical efficiency (0.215) are relied on the most when predicting fuel consumption.
- The model's predictions were also used as a benchmark to find ships that burned much more fuel than expected. Most of these were ferries and cruise ships, which likely reflects the missing size and speed information rather than inefficient ships.

## Limitations

- No ship size or speed in the MRV file
- All fuel types are combined into one total
- Only 2024 data was used

---

# How to run

Install the packages: `pip install -r requirements.txt`

- **Part 1:** the dataset (`ship_fuel_efficiency.csv`) is included in this repo, in the same folder as `ship_fuel_consumption_regression.ipynb`. Run the notebook from top to bottom.
- **Part 2:** download the **2024** file from the table at the bottom of the [THETIS-MRV public page](https://mrv.emsa.europa.eu/#public/emission-report) and save it in the same folder as `mrv_real_world_fuel_consumption.ipynb`. If the file name is different, update `DATA_FILE` in the first code cell. Run the notebook from top to bottom.

# Acknowledgements

The class assignment notebook is adapted from the end-to-end machine learning project notebook (02_end_to_end_machine_learning_project.ipynb) from Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd edition, O'Reilly), as assigned in INSY 674.

Datasets:
- **Part 1:** Ship Fuel Consumption & CO2 Emissions Analysis by Fijabi J. Adekunle on Kaggle, licensed under CC BY-NC-SA 4.0. The copy of the dataset in this repo is shared under the same licence.
- **Part 2:** EU MRV public emission reports published by EMSA on [THETIS-MRV](https://mrv.emsa.europa.eu/#public/emission-report). The data is not included in this repo and must be downloaded from the site.
