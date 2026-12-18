"""Reproducible generator used for this working project.
IMPORTANT: Replace this file and data/bike_demand.csv with the official
CareerSwami Starter Kit versions if they differ. Do not silently mix datasets.
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED, N_DAYS = 42, 180

def generate_data():
    rng = np.random.default_rng(SEED)
    records = []
    for day in range(1, N_DAYS + 1):
        weekday = day % 7
        temp = 15 + 10 * np.sin(day / 28) + rng.uniform(-2, 2)
        rain = int(rng.random() < 0.25)
        noise = rng.uniform(-8, 8)
        demand = max(0, round(40 + 2 * temp - 18 * rain
                              + 10 * (weekday < 5) + noise))
        records.append({"day": day, "weekday": weekday,
                        "temp": round(float(temp), 4),
                        "rain": rain, "demand": int(demand)})
    return pd.DataFrame(records)

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "bike_demand.csv"
    generate_data().to_csv(out, index=False)
    print(f"Generated {out}")
