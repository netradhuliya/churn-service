# Customer Churn Prediction Service

A machine learning service that predicts whether a telecom customer is likely to churn, served through a validated REST API, tested with pytest, containerised with Docker, with a simple data-drift check.

## Problem
Telecom companies lose revenue when customers leave. This service scores a customer's churn risk so a retention team can act early.

## Dataset
Telco Customer Churn (IBM sample dataset): about 7,000 customers, 21 columns, roughly 26% churn (imbalanced). `TotalCharges` has blank values for brand-new customers, which are converted to missing values and imputed.

## Approach
- scikit-learn `Pipeline` + `ColumnTransformer`: median imputation and scaling for numeric columns, one-hot encoding for categorical columns
- Stratified 80/20 train/test split
- Compared Logistic Regression and Random Forest, both with `class_weight="balanced"` to handle imbalance
- Best model chosen by ROC-AUC and saved with joblib

## Results
| Model | ROC-AUC | Churn precision | Churn recall | Churn F1 |
|---|---|---|---|---|
| Logistic Regression | 0.841 | 0.50 | 0.78 | 0.61 |
| Random Forest | 0.822 | 0.55 | 0.62 | 0.59 |

Selected model: Logistic Regression, because it had the higher ROC-AUC and caught more churners (78% recall vs 62%), and it is simpler, faster and more interpretable.

## API
- `GET /health` returns service status
- `POST /predict` takes customer details and returns `churn_probability`, `prediction` and `risk_level`
- Inputs are validated with Pydantic; invalid requests get a 422 response
- Interactive docs at `/docs`

## How to run
```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt pytest httpx
python train.py                  # trains and saves the model
uvicorn app:app --reload         # serve locally at http://127.0.0.1:8000/docs
python -m pytest -v              # run tests
```

### Docker
```bash
docker build -t churn-service .
docker run --rm -p 8000:8000 churn-service
```

## Drift monitoring
`drift.py` compares a reference sample of training data with incoming data using a two-sample Kolmogorov-Smirnov test on numeric columns, and raises an alert when p < 0.05. It includes a no-drift scenario and a simulated-drift scenario.

## Limitations and future work
- No hyperparameter tuning or cross-validation yet
- The final model was chosen using test-set ROC-AUC, so the reported score may be slightly optimistic; a separate validation set or cross-validation would be better
- Drift check covers numeric columns only; PSI or Evidently could be added
- Decision threshold fixed at 0.5; could be tuned to the cost of missed churners
- No cloud deployment or CI yet (GitHub Actions would be the next step)

## Responsible AI notes
`customerID` is dropped. Features such as gender and SeniorCitizen could introduce bias, so model performance should be checked across groups before real use.