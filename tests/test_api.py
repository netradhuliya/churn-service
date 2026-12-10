from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

VALID = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5, "TotalCharges": 477.5,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_valid_input():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction"] in ("Churn", "No churn")
    assert body["risk_level"] in ("low", "medium", "high")


def test_missing_field_rejected():
    bad = {k: v for k, v in VALID.items() if k != "tenure"}
    assert client.post("/predict", json=bad).status_code == 422


def test_wrong_type_rejected():
    bad = {**VALID, "tenure": "five"}
    assert client.post("/predict", json=bad).status_code == 422


def test_invalid_category_rejected():
    bad = {**VALID, "Contract": "Lifetime"}
    assert client.post("/predict", json=bad).status_code == 422