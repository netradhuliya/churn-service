import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
ALPHA = 0.05  # p-value below this -> distributions differ -> drift alert


def check_drift(reference, new, cols=NUMERIC_COLS, alpha=ALPHA):
    """Two-sample Kolmogorov-Smirnov test on each numeric column."""
    report = {}
    for col in cols:
        stat, p = ks_2samp(reference[col].dropna(), new[col].dropna())
        report[col] = {"ks_stat": round(stat, 3), "p_value": round(p, 4), "drift": p < alpha}
    return report


def print_report(title, report):
    print(f"\n--- {title} ---")
    for col, r in report.items():
        flag = "DRIFT ALERT" if r["drift"] else "ok"
        print(f"{col:15s} KS={r['ks_stat']:.3f}  p={r['p_value']:.4f}  {flag}")


if __name__ == "__main__":
    data = pd.read_csv("data/reference.csv").sample(frac=1, random_state=7)
    half = len(data) // 2
    reference, incoming = data.iloc[:half], data.iloc[half:].copy()

    # Scenario 1: incoming data comes from the same distribution
    print_report("Scenario 1: no drift", check_drift(reference, incoming))

    # Scenario 2: simulate drift (prices rise, customers are newer)
    drifted = incoming.copy()
    drifted["MonthlyCharges"] = drifted["MonthlyCharges"] * 1.3 + 10
    drifted["tenure"] = (drifted["tenure"] * 0.5).astype(int)
    print_report("Scenario 2: simulated drift", check_drift(reference, drifted))