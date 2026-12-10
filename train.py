import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load and clean
df = pd.read_csv("data/telco_churn.csv")
# TotalCharges has blank strings for new customers -> convert to NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# 2. Split (stratify keeps the churn ratio the same in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessing: impute + scale numbers, one-hot encode categories
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 4. Candidate models
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    ),
}

best_name, best_auc, best_pipe = None, 0, None
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"\n=== {name} | ROC-AUC: {auc:.3f} ===")
    print(classification_report(y_test, pipe.predict(X_test)))
    if auc > best_auc:
        best_name, best_auc, best_pipe = name, auc, pipe

# 5. Save the best pipeline + a reference sample for drift checks later
joblib.dump(best_pipe, "model/churn_model.joblib")
X_train.to_csv("data/reference.csv", index=False)
print(f"\nSaved best model: {best_name} (ROC-AUC {best_auc:.3f})")