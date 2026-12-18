# Data dictionary and prediction-time availability

| Feature | Definition | Available before day starts? | Generation order | Leakage risk |
|---|---|---:|---|---|
| day | Sequential index, 1–180 | Yes | First / deterministic | Low |
| weekday | `day % 7` as specified by brief | Yes | Derived from day | Low |
| temp | Seasonal temperature plus random noise | No | Temperature noise draw | High if used for same-day forecast |
| rain | 1 if random draw is below 0.25, else 0 | No | Rain draw | High if used for same-day forecast |
| demand | Generated rental demand target | No; observed after day | Demand noise draw, then formula | Target; never use as same-day feature |

Prediction decision: this project forecasts before the day starts. Therefore only `day` and `weekday` are used as model inputs. Temperature and rain may be used for descriptive EDA and post-hoc error slicing, but not as prediction features.
