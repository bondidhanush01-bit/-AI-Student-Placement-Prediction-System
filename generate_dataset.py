# ==========================================================
# Generates a synthetic placement.csv that matches the schema
# used by this project (same columns as the Kaggle "Campus
# Placement" dataset). Swap this file out for the real
# Kaggle CSV any time -- no other code needs to change.
# ==========================================================

import numpy as np
import pandas as pd

np.random.seed(42)

N = 500

gender = np.random.choice(["Male", "Female"], size=N, p=[0.55, 0.45])
workex = np.random.choice(["Yes", "No"], size=N, p=[0.35, 0.65])
specialisation = np.random.choice(["Mkt&HR", "Mkt&Fin"], size=N, p=[0.45, 0.55])

ssc_p = np.clip(np.random.normal(68, 10, N), 40, 98).round(2)
hsc_p = np.clip(ssc_p + np.random.normal(0, 8, N), 40, 98).round(2)
degree_p = np.clip(hsc_p + np.random.normal(0, 7, N), 40, 98).round(2)
mba_p = np.clip(degree_p + np.random.normal(0, 6, N), 40, 98).round(2)

# Build a placement "score" so status correlates realistically
# with academics + workex + specialisation, then add noise.
score = (
    0.25 * ssc_p
    + 0.20 * hsc_p
    + 0.25 * degree_p
    + 0.15 * mba_p
    + (workex == "Yes") * 8
    + (specialisation == "Mkt&Fin") * 4
    + np.random.normal(0, 6, N)
)

threshold = np.percentile(score, 35)  # ~65% placed, similar to real dataset
status = np.where(score > threshold, "Placed", "Not Placed")

salary = np.where(
    status == "Placed",
    np.round(np.random.normal(300000, 70000, N) / 1000) * 1000,
    np.nan,
)

df = pd.DataFrame(
    {
        "gender": gender,
        "ssc_p": ssc_p,
        "hsc_p": hsc_p,
        "degree_p": degree_p,
        "workex": workex,
        "specialisation": specialisation,
        "mba_p": mba_p,
        "status": status,
        "salary": salary,
    }
)

df.to_csv("placement.csv", index=False)

print("Synthetic placement.csv generated")
print(df["status"].value_counts())
print(df.head())
