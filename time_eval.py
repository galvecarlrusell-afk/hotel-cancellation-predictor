"""Extra evaluation requested in the proposal feedback.

1. Time-based split: train on the earliest 80% of arrivals, test on the latest 20%.
   (A random split mixes old and new bookings, which can look better than real use.)
2. Availability check: repeat without special requests and parking, which a guest can add
   or change AFTER booking, to see how much the model depends on them.

Run:  python time_eval.py     (needs data/hotel_reservations.csv)
Writes results/time_based_results.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
Path("results").mkdir(exist_ok=True)

# Same cleaning as train.py, plus a real arrival date (needed to order bookings in time)
df = pd.read_csv("data/hotel_reservations.csv").drop_duplicates()   # BEFORE dropping Booking_ID
df["arrival"] = pd.to_datetime(dict(year=df.arrival_year, month=df.arrival_month,
                                    day=df.arrival_date), errors="coerce")
bad_dates = int(df["arrival"].isna().sum())            # e.g. 29 Feb 2018 does not exist
df = df.dropna(subset=["arrival"])
df = df[df["no_of_adults"] >= 1]
df = df[(df["no_of_weekend_nights"] + df["no_of_week_nights"]) >= 1]
df = df.sort_values("arrival").reset_index(drop=True)
y = (df["booking_status"] == "Canceled").astype(int)
print(f"Rows: {len(df)} (dropped {bad_dates} impossible arrival dates) | "
      f"{df['arrival'].min().date()} to {df['arrival'].max().date()}")
print("Cancel rate by arrival year:",
      y.groupby(df["arrival_year"]).mean().round(3).to_dict())

ALL = ["no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
       "type_of_meal_plan", "required_car_parking_space", "room_type_reserved", "lead_time",
       "arrival_month", "market_segment_type", "repeated_guest", "no_of_previous_cancellations",
       "no_of_previous_bookings_not_canceled", "avg_price_per_room", "no_of_special_requests"]
STRICT = [c for c in ALL if c not in ("no_of_special_requests", "required_car_parking_space")]

models = {
    "Baseline (always Not Canceled)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "KNN": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
}


def evaluate(features, split):
    X = df[features]
    num = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in features if c not in num]
    if split == "Time-based":
        k = int(len(df) * 0.8)
        Xtr, Xte, ytr, yte = X.iloc[:k], X.iloc[k:], y.iloc[:k], y.iloc[k:]
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []
    for name, clf in models.items():
        prep = ColumnTransformer([("n", StandardScaler(), num),
                                  ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
        m = Pipeline([("prep", prep), ("clf", clone(clf))]).fit(Xtr, ytr)
        pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        rows.append({"Evaluation": split, "Features": "All 15" if features is ALL else "Without special requests and parking",
                     "Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Precision": precision_score(yte, pred, zero_division=0),
                     "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
                     "ROC-AUC": roc_auc_score(yte, proba)})
    return rows


out = []
for feats, split in [(ALL, "Random"), (ALL, "Time-based"), (STRICT, "Random"), (STRICT, "Time-based")]:
    out += evaluate(feats, split)
table = pd.DataFrame(out).round(4)
table.to_csv("results/time_based_results.csv", index=False)
print(table.to_string(index=False))
