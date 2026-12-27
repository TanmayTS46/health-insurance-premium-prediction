# Health Insurance Premium Prediction

## Setup
Install Python, then run `pip install -r requirements.txt`. Keep the CSV in this folder. Run `python train_model.py` and then `python app.py`.

## API
POST JSON to `http://127.0.0.1:5000/predict` with age, weight_kg, bmi, insurance_cover_lakh and policy_term_years. Example: `{"age":35,"weight_kg":68.5,"bmi":24.2,"insurance_cover_lakh":10,"policy_term_years":10}`.

## Data decisions
The supplied data has 10000 rows, no missing values and no exact duplicate rows. `customer_name` is excluded because it is an identifier, not a meaningful predictor. `age_group` is added as an engineered categorical feature while retaining numeric age. Numeric preprocessing includes median imputation and scaling; age group uses most-frequent imputation and one-hot encoding. Boxplots are provided for outlier investigation; no observations are automatically removed or capped because extreme values need domain justification.

## Evaluation
Four regressors are compared. GridSearchCV uses 3-fold cross-validation and negative MAE for tuning. Test metrics are MAE, MSE, RMSE and R². See `model_comparison.csv`. The winning model by lowest test RMSE in this run is **Random Forest**.

This is synthetic educational data only; model performance does not validate real-world insurance pricing.
