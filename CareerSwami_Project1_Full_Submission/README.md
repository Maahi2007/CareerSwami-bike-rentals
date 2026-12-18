# CareerSwami Project 1 — Predict Synthetic Bike-Rental Demand Honestly

## Six portal checkpoints
1. **Day 2 — Frame and generate:** project brief, prediction-time decision, generator and data dictionary.
2. **Day 4 — Explore without leakage:** EDA, chronological split, naive baselines.
3. **Day 6 — Train a small model:** linear regression and shallow decision tree; compare on the same validation window.
4. **Day 8 — Understand failures:** weekday/rain error slices and invalid-input robustness checks.
5. **Day 11 — Improve with discipline:** select one approach using validation only; evaluate held-out test once.
6. **Day 14 — Deliver reproducible science:** source code, requirements, model card, prediction example and five-slide handover.

## Run
Install Python 3.10+ and dependencies:
```bash
pip install -r requirements.txt
python src/run_project.py
```
The dataset is in `data/bike_demand.csv`. The generator is `src/generate_data.py`.

## Time windows
- Training: days 1–120
- Validation: days 121–150
- Test: days 151–180; reserved until the final checkpoint

No random shuffling is used. Transformations/models are fitted on training data only for model comparison. After selecting using validation, the chosen model is refitted on train+validation and the test set is evaluated once.

## Important official-starter-kit check
This working package uses the generator implementation and CSV previously prepared in this chat (NumPy `default_rng(42)`). The portal screenshots say the official starter kit includes its own `bike_demand.csv`, `generate_data.py`, `starter-brief.txt`, `evidence-log.csv`, `file-index.csv`, and workbook worksheets. **Before submission, compare/replace this working data and generator with the exact official starter-kit files if they differ.** The workbook checkpoint templates here are helper templates, not a substitute for any official workbook.

## Synthetic-data limitation
All rows are synthetic. Do not claim real-world forecasting performance, customer validation, deployment readiness, or employment outcomes. Disclose any AI assistance and personally verify the work.
