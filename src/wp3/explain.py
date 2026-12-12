import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))  # shared feature code
from features import load_crashes

# same data and same settings as evaluate_test.py
COUNTS = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "nbr_crashes_3y", "nbr_ksi_3y"]
t = pd.read_csv(root / "data" / "processed" / "zone_year.csv")
X = pd.get_dummies(t.drop(columns=["zx", "zy", "year", "split", "target_ksi_next"]), columns=["district"], dtype=float)
X[COUNTS] = np.log1p(X[COUNTS])
X["trend"] = np.sign(X["trend"]) * np.log1p(X["trend"].abs())
y = t["target_ksi_next"]

train = t["year"] < 2024
test = t["year"] == 2024

model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=2000))
model.fit(X[train], y[train])

scaler = model.named_steps["standardscaler"]
poisson = model.named_steps["poissonregressor"]
columns = list(X.columns)
test_rows = t[test]


# 1) Rate ratios: typical zone (median) compared to a zone in the top 10%
print("RATE RATIOS (typical zone vs top 10% zone)")
print("feature, median, top 10%, rate ratio")

for col in columns:
    if col.startswith("district_") or col == "trend":
        continue
    median = test_rows[col].quantile(0.5)
    high = test_rows[col].quantile(0.9)
    if col in COUNTS:
        a = np.log1p(median)
        b = np.log1p(high)
    else:
        a = median
        b = high
    i = columns.index(col)
    ratio = np.exp(poisson.coef_[i] * (b - a) / scaler.scale_[i])
    print(col, ",", round(median, 2), ",", round(high, 2), ",", round(ratio, 2))


# 2) Zones that are different between the model's top 100 and today's top 100
pred = model.predict(X[test])
today = test_rows["crashes_1y"].values

model_order = list(np.argsort(-pred, kind="stable"))
today_order = list(np.argsort(-today, kind="stable"))
model_top = model_order[:100]
today_top = today_order[:100]

only_model = []
for i in model_top:
    if i not in today_top:
        only_model.append(i)

only_today = []
for i in today_top:
    if i not in model_top:
        only_today.append(i)

ksi_2025 = test_rows["target_ksi_next"].values
print()
print("Zones only in the model's list:", len(only_model))
print("KSI crashes in 2025 in these zones:", ksi_2025[only_model].sum())
print("Zones only in today's list:", len(only_today))
print("KSI crashes in 2025 in these zones:", ksi_2025[only_today].sum())

# street name of each zone = most common location of its crashes in 2022-2024
crashes = load_crashes()
crashes = crashes[(crashes["year"] >= 2022) & (crashes["year"] <= 2024)]
names = crashes.groupby(["zx", "zy"])["place"].agg(lambda s: s.mode().iloc[0])


def print_zones(zone_list):
    print("model rank, today rank, street, district, crashes 3y, KSI 3y, motorbike share, KSI in 2025")
    for i in zone_list:
        row = test_rows.iloc[i]
        street = names.get((row["zx"], row["zy"]), "?")
        model_rank = model_order.index(i) + 1
        today_rank = today_order.index(i) + 1
        print(model_rank, ",", today_rank, ",", street, ",", row["district"], ",",
              row["crashes_3y"], ",", row["ksi_3y"], ",", round(row["motorbike_share"], 2), ",", row["target_ksi_next"])


print()
print("ZONES THE MODEL ADDS")
print_zones(only_model)
print()
print("ZONES THE MODEL DROPS")
print_zones(only_today)
