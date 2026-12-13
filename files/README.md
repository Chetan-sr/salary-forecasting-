# Data-Driven Employee Salary Forecasting

## Problem
Estimate an employee's annual salary (INR lakhs) from profile data, to support consistent
pay decisions, budgeting and offer benchmarking. This is a supervised regression problem.

## Run it (Python 3.10+)
    pip install -r requirements.txt
    python generate_data.py   # synthetic data (skip if using your own)
    python eda.py             # data summary and charts
    python train.py           # compare, tune, evaluate, save model
    python predict.py         # sample prediction (or: python predict.py file.csv)
    streamlit run app.py      # web app

## Workflow
1. Data: age, experience, education, department, job level, city tier, rating, certifications.
2. Cleaning: duplicates removed, missing values imputed, salary entry errors filtered.
3. EDA: distributions, group comparisons, correlations.
4. Features: career start age, certifications per year, ordinal and one-hot encoding.
5. Modelling: mean baseline, Ridge, Random Forest, Gradient Boosting (5-fold CV).
6. Tuning: randomized search on the best model; log-transformed target.
7. Evaluation: untouched test set, prediction range, permutation importance.
8. Deployment: saved pipeline, command line tool and Streamlit app.

## Results (synthetic data)
| Model | CV MAE (lakh) | CV R² |
|---|---|---|
| Gradient Boosting | 1.027 | 0.936 |
| Ridge | 1.029 | 0.928 |
| Random Forest | 1.212 | 0.911 |
| Baseline | 4.304 | -0.045 |

Tuned Gradient Boosting on test data: MAE 0.93 lakh, RMSE 1.32, R² 0.951, MAPE 8.4%.
The 80% range contained 80.8% of actual test salaries.

## Using your own data
Replace `data/employees.csv` with a file using the same column names, with `salary_lpa`
as the target. Update the category lists in `common.py`, then rerun eda.py and train.py.

## Limitations and ethics
- The data is synthetic, so these scores do not show real-world accuracy.
- Historical pay can contain bias. Gender, religion and caste are not model inputs, but
  other columns can act as proxies, so audit errors across groups before real use.
- Use predictions as decision support, not as the sole basis for anyone's pay.
- The app's "what if" chart is a scenario, not a time-series forecast.

## Future work
Real HR data, fairness audit, SHAP explanations, market and inflation indices, monitoring.
