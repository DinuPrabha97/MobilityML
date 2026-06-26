"""
ml/engine.py
All ML logic: data generation, feature engineering, model training,
PCA, Monte Carlo simulation. Called once at app startup and cached.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings("ignore")

FARE_RATES   = {"tuk-tuk": 3.5, "bike": 4.0, "car": 8.5, "van": 14.0}
VEHICLE_LIST = ["bike", "car", "tuk-tuk", "van"]   # alphabetical (sklearn order)


# ── 1. Dataset ─────────────────────────────────────────────
def generate_dataset(n=15_000, seed=42):
    np.random.seed(seed)
    hours   = np.random.randint(0, 24, n)
    days    = np.random.randint(0, 7, n)
    zones   = np.random.randint(1, 21, n)
    weather = np.random.choice(["sunny", "cloudy", "rainy"], n, p=[0.55, 0.30, 0.15])
    poi     = np.random.uniform(0.1, 1.0, n)
    road    = np.random.uniform(0.3, 1.0, n)
    pop     = np.random.uniform(0.2, 1.0, n)

    rush    = ((hours >= 7) & (hours <= 9)) | ((hours >= 17) & (hours <= 19))
    weekend = days >= 5
    rain    = weather == "rainy"

    demand = (
        20 + 30*rush.astype(int) - 10*weekend.astype(int)
        - 8*rain.astype(int) + 25*poi + 15*pop
        + np.random.normal(0, 5, n)
    ).clip(1, 100)

    fare     = (demand * 0.8 + np.random.normal(0, 3, n)).clip(1)
    distance = np.random.uniform(0.5, 20, n)

    def vtype(f, d, r):
        if f < 8  and d < 3:  return "tuk-tuk"
        if f < 15 and d < 8:  return "bike"
        if f < 30 and r > 0.5: return "car"
        return "van"

    vt = [vtype(fare[i], distance[i], road[i]) for i in range(n)]

    df = pd.DataFrame({
        "hour": hours, "day_of_week": days, "zone": zones,
        "weather": weather, "poi_density": poi,
        "road_quality": road, "population": pop,
        "rush_hour": rush.astype(int), "weekend": weekend.astype(int),
        "rain": rain.astype(int), "trip_distance": distance,
        "avg_fare": fare, "ride_demand": demand, "vehicle_type": vt,
    })
    return df


# ── 2. Feature engineering ──────────────────────────────────
REG_FEATURES = [
    "hour","day_of_week","zone","poi_density","road_quality",
    "population","rush_hour","weekend","rain","weather_rainy","weather_sunny",
]
CLS_FEATURES = REG_FEATURES + ["trip_distance","avg_fare"]
PCA_FEATURES = [
    "poi_density","road_quality","population",
    "rush_hour","weekend","rain","weather_rainy","weather_sunny",
]

def engineer(df):
    return pd.get_dummies(df, columns=["weather"], drop_first=True)


# ── 3. Full training pipeline ───────────────────────────────
def train_all():
    df     = generate_dataset()
    df_enc = engineer(df)

    # ── Regression ──────────────────────────────────────────
    X_reg = df_enc[REG_FEATURES].values
    y_reg = df_enc["ride_demand"].values
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    lr_reg = LinearRegression().fit(Xr_tr, yr_tr)
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=12,
                                   min_samples_leaf=5, random_state=42, n_jobs=-1).fit(Xr_tr, yr_tr)

    yp_lr  = lr_reg.predict(Xr_te)
    yp_rf  = rf_reg.predict(Xr_te)

    reg_results = {
        "lr": {
            "rmse": float(np.sqrt(mean_squared_error(yr_te, yp_lr))),
            "mae":  float(mean_absolute_error(yr_te, yp_lr)),
            "r2":   float(r2_score(yr_te, yp_lr)),
            "cv_r2":float(cross_val_score(lr_reg, X_reg, y_reg, cv=5, scoring="r2").mean()),
        },
        "rf": {
            "rmse": float(np.sqrt(mean_squared_error(yr_te, yp_rf))),
            "mae":  float(mean_absolute_error(yr_te, yp_rf)),
            "r2":   float(r2_score(yr_te, yp_rf)),
            "cv_r2":float(cross_val_score(rf_reg, X_reg, y_reg, cv=5, scoring="r2").mean()),
            "feature_importance": dict(zip(REG_FEATURES, rf_reg.feature_importances_.tolist())),
        },
        "y_test":  yr_te[:400].tolist(),
        "yp_lr":   yp_lr[:400].tolist(),
        "yp_rf":   yp_rf[:400].tolist(),
        "residuals": (yr_te - yp_rf).tolist(),
    }

    # ── Classification ───────────────────────────────────────
    le     = LabelEncoder()
    X_cls  = df_enc[CLS_FEATURES].values
    y_cls  = le.fit_transform(df_enc["vehicle_type"])
    classes = le.classes_.tolist()

    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_cls, y_cls, test_size=0.2,
                                                     random_state=42, stratify=y_cls)
    scaler = StandardScaler()
    Xc_tr_s = scaler.fit_transform(Xc_tr)
    Xc_te_s = scaler.transform(Xc_te)

    log_cls = LogisticRegression(max_iter=1000, random_state=42).fit(Xc_tr_s, yc_tr)
    rf_cls  = RandomForestClassifier(n_estimators=150, max_depth=15,
                                      min_samples_leaf=3, random_state=42, n_jobs=-1).fit(Xc_tr, yc_tr)

    yp_log = log_cls.predict(Xc_te_s)
    yp_rfc = rf_cls.predict(Xc_te)

    # ROC (one-vs-rest)
    y_bin   = label_binarize(yc_te, classes=range(len(classes)))
    y_score = rf_cls.predict_proba(Xc_te)
    roc_data = {}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_data[cls] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                          "auc": float(auc(fpr, tpr))}

    cm = confusion_matrix(yc_te, yp_rfc).tolist()
    rpt = classification_report(yc_te, yp_rfc, target_names=classes, output_dict=True)

    cls_results = {
        "classes": classes,
        "acc_log": float((yp_log == yc_te).mean()),
        "acc_rf":  float((yp_rfc == yc_te).mean()),
        "confusion_matrix": cm,
        "roc": roc_data,
        "report": rpt,
        "vehicle_probs": rf_cls.predict_proba(Xc_te).mean(axis=0).tolist(),
    }

    # ── PCA ─────────────────────────────────────────────────
    scaler_pca = StandardScaler()
    X_pca = scaler_pca.fit_transform(df_enc[PCA_FEATURES])
    pca_full = PCA(n_components=len(PCA_FEATURES)).fit(X_pca)
    pca_2d   = PCA(n_components=2).fit_transform(X_pca)

    pca_results = {
        "explained_variance": pca_full.explained_variance_ratio_.tolist(),
        "cumulative":         np.cumsum(pca_full.explained_variance_ratio_).tolist(),
        "scatter_x":          pca_2d[:1500, 0].tolist(),
        "scatter_y":          pca_2d[:1500, 1].tolist(),
        "scatter_labels":     df["vehicle_type"].iloc[:1500].tolist(),
        "n_components_90":    int(np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.90) + 1),
        "pc1_var":            float(pca_full.explained_variance_ratio_[0] * 100),
        "pc2_var":            float(pca_full.explained_variance_ratio_[1] * 100),
    }

    # ── Monte Carlo ──────────────────────────────────────────
    N_SIM = 10_000
    vprobs = np.array(cls_results["vehicle_probs"])
    vprobs = vprobs / vprobs.sum()

    earnings = []
    for _ in range(N_SIM):
        demand = max(1, int(np.random.normal(45, 12)))
        veh    = np.random.choice(classes, size=demand, p=vprobs)
        earnings.append(sum(FARE_RATES[v] for v in veh))
    earnings = np.array(earnings)

    mc_results = {
        "mean":     float(earnings.mean()),
        "std":      float(earnings.std()),
        "ci_low":   float(np.percentile(earnings, 2.5)),
        "ci_high":  float(np.percentile(earnings, 97.5)),
        "histogram":earnings.tolist(),
        "running_mean": (np.cumsum(earnings) / np.arange(1, N_SIM+1)).tolist(),
        "n_sim":    N_SIM,
    }

    # ── EDA summaries ────────────────────────────────────────
    hourly  = df.groupby("hour")["ride_demand"].mean().reset_index()
    daily   = df.groupby("day_of_week")["ride_demand"].mean().reset_index()
    weather_d = df.groupby("weather")["ride_demand"].mean().reset_index()
    zone_d  = df.groupby("zone")["ride_demand"].mean().sort_values(ascending=False).reset_index()
    vcount  = df["vehicle_type"].value_counts().reset_index()
    vcount.columns = ["vehicle_type", "count"]

    pivot = df.pivot_table(values="ride_demand", index="hour",
                           columns="day_of_week", aggfunc="mean")
    pivot.columns = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    eda = {
        "hourly_demand":  hourly.to_dict(orient="list"),
        "daily_demand":   daily.to_dict(orient="list"),
        "weather_demand": weather_d.to_dict(orient="list"),
        "zone_demand":    zone_d.head(10).to_dict(orient="list"),
        "vehicle_counts": vcount.to_dict(orient="list"),
        "heatmap_hours":  list(range(24)),
        "heatmap_days":   ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],
        "heatmap_z":      pivot.values.tolist(),
        "total_trips":    len(df),
        "avg_demand":     float(df["ride_demand"].mean()),
        "peak_hour":      int(hourly.loc[hourly["ride_demand"].idxmax(), "hour"]),
        "top_zone":       int(zone_d.index[0]),
    }

    return {
        "df":          df,
        "regression":  reg_results,
        "classification": cls_results,
        "pca":         pca_results,
        "montecarlo":  mc_results,
        "eda":         eda,
    }
