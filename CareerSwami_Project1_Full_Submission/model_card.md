# Model Card — Synthetic Bike-Rental Demand

- **Purpose:** educational demonstration of chronological forecasting evaluation.
- **Dataset:** 180 rows of synthetic data generated from a known rule.
- **Target:** `demand`.
- **Prediction moment:** before the day starts.
- **Allowed model inputs:** `day`, `weekday`.
- **Excluded inputs:** same-day `temp` and `rain`, because they are unavailable at prediction time.
- **Split:** train 1–120; validation 121–150; test 151–180.
- **Baselines:** training mean and previous-day demand.
- **Candidate models:** linear regression and decision tree (maximum depth 3).
- **Selection:** lowest validation MAE; test set evaluated once after selection.
- **Metrics:** see `outputs/validation_model_comparison.csv` and `outputs/final_metrics.csv` after running the code.
- **Limitations:** synthetic data only; the exercise does not establish real-world accuracy, fairness, operational reliability or deployment readiness.
- **Known failure conditions:** out-of-range day/weekday inputs are rejected; unseen patterns and random noise cannot be predicted reliably.
