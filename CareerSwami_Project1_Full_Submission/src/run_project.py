"""Run EDA, validation comparisons, failure analysis, final test once, and artifacts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bike_demand.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA)

required = {"day","weekday","temp","rain","demand"}
if not required.issubset(df.columns) or len(df) != 180:
    raise ValueError("Expected 180 rows and columns: " + str(sorted(required)))
if df.isna().any().any():
    raise ValueError("Missing values found; investigate before modelling.")
if not df["day"].tolist() == list(range(1,181)):
    raise ValueError("Days must be sequential from 1 to 180.")

train = df[df.day.between(1,120)].copy()
valid = df[df.day.between(121,150)].copy()
test = df[df.day.between(151,180)].copy()

# Prediction-time features: day and weekday are known before the day starts.
# Same-day temperature/rain are deliberately excluded to avoid leakage.
FEATURES = ["day","weekday"]
X_train, y_train = train[FEATURES], train["demand"]
X_valid, y_valid = valid[FEATURES], valid["demand"]

# Checkpoint 2: EDA
for filename, series, title, xlabel in [
    ("demand_distribution.png", df.demand, "Demand distribution", "Demand"),
]:
    plt.figure()
    plt.hist(series, bins=15, edgecolor="black")
    plt.title(title); plt.xlabel(xlabel); plt.ylabel("Days")
    plt.tight_layout(); plt.savefig(OUT/filename); plt.close()

for col, filename, title in [
    ("weekday","weekday_demand.png","Demand by weekday code"),
    ("rain","rain_demand.png","Demand by rain (post-day descriptive slice)"),
]:
    plt.figure()
    df.groupby(col).demand.mean().plot(kind="bar")
    plt.title(title); plt.ylabel("Mean demand"); plt.tight_layout()
    plt.savefig(OUT/filename); plt.close()

# Baselines
baseline_mean = np.repeat(y_train.mean(), len(valid))
baseline_lag = df.loc[df.day.between(120,149),"demand"].to_numpy()
scores = [
    ("Training mean baseline", mean_absolute_error(y_valid, baseline_mean)),
    ("Previous-day baseline", mean_absolute_error(y_valid, baseline_lag)),
]

# Checkpoint 3: fit only on training, compare on same validation window.
models = {
    "Linear regression": LinearRegression(),
    "Decision tree (depth 3)": DecisionTreeRegressor(max_depth=3, random_state=42),
}
fitted = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_valid)
    mae = mean_absolute_error(y_valid, pred)
    scores.append((name, mae))
    fitted[name] = model

score_df = pd.DataFrame(scores, columns=["model","validation_MAE"])
score_df.to_csv(OUT/"validation_model_comparison.csv",index=False)
best_name = score_df.sort_values("validation_MAE").iloc[0]["model"]
if best_name in fitted:
    selected = fitted[best_name]
else:
    selected = None

# Checkpoint 4: error analysis; descriptive slices only, not features.
if selected is not None:
    valid = valid.copy()
    valid["prediction"] = selected.predict(X_valid)
    valid["absolute_error"] = (valid.demand-valid.prediction).abs()
    slices = []
    for label, group in valid.groupby("weekday"):
        slices.append({"slice":f"weekday={label}","count":len(group),
                       "MAE":mean_absolute_error(group.demand,group.prediction)})
    # Actual rain is only used after the day for error diagnosis, not prediction.
    valid_with_actual = valid.merge(df[["day","rain"]],on="day",suffixes=("","_actual"))
    for label, group in valid_with_actual.groupby("rain"):
        slices.append({"slice":f"actual_rain={label} (diagnostic only)",
                       "count":len(group),"MAE":mean_absolute_error(group.demand,group.prediction)})
    pd.DataFrame(slices).to_csv(OUT/"error_slices.csv",index=False)

# Simple invalid-input / robustness checks for prediction interface.
def validate_prediction_input(day, weekday):
    if not isinstance(day, (int, np.integer)) or not 1 <= day <= 180:
        raise ValueError("day must be an integer from 1 to 180")
    if not isinstance(weekday, (int, np.integer)) or not 0 <= weekday <= 6:
        raise ValueError("weekday must be an integer from 0 to 6")
    return True

checks=[]
for d,w in [(1,1),(180,5)]:
    checks.append(f"Valid ({d},{w}): {validate_prediction_input(d,w)}")
for d,w in [(0,1),(181,2),(5,7),("day",2)]:
    try:
        validate_prediction_input(d,w)
        checks.append(f"Unexpectedly accepted ({d},{w})")
    except (ValueError, TypeError) as e:
        checks.append(f"Rejected ({d},{w}): {e}")
(OUT/"robustness_checks.txt").write_text("\\n".join(checks),encoding="utf-8")

# Checkpoint 5: select using validation only, then evaluate test exactly once.
# Retrain selected model on train + validation, preserving the selected model type.
if best_name == "Training mean baseline":
    final_model = None
    test_pred = np.repeat(pd.concat([train.demand,valid.demand]).mean(),len(test))
elif best_name == "Previous-day baseline":
    final_model = None
    test_pred = df.loc[df.day.between(150,179),"demand"].to_numpy()
else:
    final_model = (LinearRegression() if best_name == "Linear regression"
                   else DecisionTreeRegressor(max_depth=3,random_state=42))
    trainval = df[df.day.between(1,150)]
    final_model.fit(trainval[FEATURES],trainval.demand)
    test_pred = final_model.predict(test[FEATURES])

test_mae = mean_absolute_error(test.demand,test_pred)
pd.DataFrame([{"selected_by_validation":best_name,
               "validation_MAE":float(score_df.loc[score_df.model==best_name,"validation_MAE"].iloc[0]),
               "final_test_MAE_once":test_mae}]).to_csv(OUT/"final_metrics.csv",index=False)
if final_model is not None:
    joblib.dump(final_model,OUT/"selected_model.joblib")

# Prediction example from selected model / selected baseline
example_day, example_weekday = 181, 181 % 7
if final_model is not None:
    example_pred = float(final_model.predict(pd.DataFrame({"day":[example_day],"weekday":[example_weekday]}))[0])
else:
    example_pred = float(pd.concat([train.demand,valid.demand]).mean())
(OUT/"prediction_example.txt").write_text(
    f"Illustrative next-day input: day={example_day}, weekday={example_weekday}\\n"
    f"Prediction (rounded): {round(example_pred)} rentals\\n"
    "This is an illustration on synthetic data, not a real-world forecast.\\n",
    encoding="utf-8")
print(score_df.to_string(index=False))
print("\\nSelected on validation:",best_name)
print("Final test MAE (evaluated once):",round(test_mae,4))
