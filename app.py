"""
app.py  —  Flask application
All Plotly charts are built server-side and sent as JSON to the frontend.
"""

from flask import Flask, render_template, jsonify, request
import plotly.graph_objects as go
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder
import json
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from ml.engine import train_all, CLS_FEATURES, FARE_RATES, generate_dataset, engineer

app = Flask(__name__)

# ── Train once at startup ────────────────────────────────────
print("⏳  Training models… (this takes ~10 seconds)")
DATA = train_all()
print("✅  Models ready. Starting Flask server…")

# ── Cache classifier objects for live prediction ─────────────
_df     = generate_dataset()
_df_enc = engineer(_df)
_le     = LabelEncoder()
_X_cls  = _df_enc[CLS_FEATURES].values
_y_cls  = _le.fit_transform(_df_enc["vehicle_type"])
_scaler_cls = StandardScaler()
from sklearn.model_selection import train_test_split as _tts
_Xc_tr, _, _yc_tr, _ = _tts(_X_cls, _y_cls, test_size=0.2, random_state=42, stratify=_y_cls)
_RF_CLS = RandomForestClassifier(n_estimators=150, max_depth=15,
                                  min_samples_leaf=3, random_state=42, n_jobs=-1).fit(_Xc_tr, _yc_tr)

VEHICLE_COLORS = {
    "tuk-tuk": "#3B82F6",
    "bike":    "#10B981",
    "car":     "#F59E0B",
    "van":     "#EF4444",
}
LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", size=12, color="#94A3B8"),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    xaxis=dict(gridcolor="#1E293B", linecolor="#334155", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#1E293B", linecolor="#334155", zerolinecolor="#334155"),
)

def fig_json(fig):
    fig.update_layout(**LAYOUT_BASE)
    return json.loads(json.dumps(fig.to_dict(), cls=PlotlyJSONEncoder))


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    e = DATA["eda"]
    m = DATA["montecarlo"]
    r = DATA["regression"]
    c = DATA["classification"]
    kpis = {
        "total_trips":   f"{e['total_trips']:,}",
        "avg_demand":    f"{e['avg_demand']:.1f}",
        "peak_hour":     f"{e['peak_hour']:02d}:00",
        "rf_accuracy":   f"{c['acc_rf']*100:.1f}%",
        "mean_earnings": f"${m['mean']:,.0f}",
        "r2_score":      f"{r['rf']['r2']:.3f}",
    }
    return render_template("index.html", kpis=kpis)


@app.route("/eda")
def eda():
    return render_template("eda.html")


@app.route("/models")
def models():
    return render_template("models.html")


@app.route("/montecarlo")
def montecarlo():
    return render_template("montecarlo.html")


@app.route("/pca")
def pca():
    return render_template("pca.html")


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


# ─────────────────────────────────────────────────────────────
# PREDICTION API
# ─────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Accept trip parameters as JSON, return vehicle type prediction + probabilities.
    Expected fields: hour, day_of_week, zone, weather, poi_density, road_quality,
                     population, trip_distance, avg_fare
    """
    try:
        body = request.get_json(force=True)

        hour     = int(body.get("hour", 8))
        day      = int(body.get("day_of_week", 0))
        zone     = int(body.get("zone", 10))
        weather  = str(body.get("weather", "sunny"))
        poi      = float(body.get("poi_density", 0.5))
        road     = float(body.get("road_quality", 0.65))
        pop      = float(body.get("population", 0.6))
        distance = float(body.get("trip_distance", 5.0))
        fare     = float(body.get("avg_fare", 20.0))

        rush_hour = 1 if ((7 <= hour <= 9) or (17 <= hour <= 19)) else 0
        weekend   = 1 if day >= 5 else 0
        rain      = 1 if weather == "rainy" else 0
        w_rainy   = 1 if weather == "rainy" else 0
        w_sunny   = 1 if weather == "sunny" else 0

        features = np.array([[
            hour, day, zone, poi, road, pop,
            rush_hour, weekend, rain, w_rainy, w_sunny,
            distance, fare
        ]])

        proba     = _RF_CLS.predict_proba(features)[0]
        classes   = _le.classes_
        pred_idx  = int(np.argmax(proba))
        predicted = classes[pred_idx]
        prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

        return jsonify({
            "predicted_vehicle": predicted,
            "confidence": round(float(proba[pred_idx]), 4),
            "probabilities": prob_dict,
            "derived": {
                "rush_hour": bool(rush_hour),
                "weekend":   bool(weekend),
                "rain":      bool(rain),
            },
            "fare_rate_usd": FARE_RATES.get(predicted, 0),
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ─────────────────────────────────────────────────────────────
# CHART API  —  /api/chart/<name>
# ─────────────────────────────────────────────────────────────

@app.route("/api/chart/hourly_demand")
def chart_hourly():
    e = DATA["eda"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=e["hourly_demand"]["hour"],
        y=e["hourly_demand"]["ride_demand"],
        mode="lines+markers",
        line=dict(color="#3B82F6", width=2.5),
        marker=dict(size=5, color="#3B82F6"),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
        name="Avg rides",
    ))
    fig.update_layout(title="Average ride demand by hour",
                      xaxis_title="Hour of day", yaxis_title="Avg rides")
    return jsonify(fig_json(fig))


@app.route("/api/chart/vehicle_dist")
def chart_vehicle():
    e = DATA["eda"]
    fig = go.Figure(go.Bar(
        x=e["vehicle_counts"]["vehicle_type"],
        y=e["vehicle_counts"]["count"],
        marker_color=[VEHICLE_COLORS.get(v, "#64748B")
                      for v in e["vehicle_counts"]["vehicle_type"]],
        text=e["vehicle_counts"]["count"],
        textposition="outside",
    ))
    fig.update_layout(title="Vehicle type distribution", yaxis_title="Trips")
    return jsonify(fig_json(fig))


@app.route("/api/chart/weather_demand")
def chart_weather():
    e = DATA["eda"]
    w_order = ["sunny", "cloudy", "rainy"]
    w_colors = {"sunny": "#F59E0B", "cloudy": "#94A3B8", "rainy": "#3B82F6"}
    w = dict(zip(e["weather_demand"]["weather"], e["weather_demand"]["ride_demand"]))
    fig = go.Figure(go.Bar(
        x=[wt for wt in w_order if wt in w],
        y=[w[wt] for wt in w_order if wt in w],
        marker_color=[w_colors[wt] for wt in w_order if wt in w],
        text=[f"{w[wt]:.1f}" for wt in w_order if wt in w],
        textposition="outside",
    ))
    fig.update_layout(title="Avg demand by weather", yaxis_title="Avg rides")
    return jsonify(fig_json(fig))


@app.route("/api/chart/heatmap")
def chart_heatmap():
    e = DATA["eda"]
    fig = go.Figure(go.Heatmap(
        z=e["heatmap_z"],
        x=e["heatmap_days"],
        y=e["heatmap_hours"],
        colorscale="YlOrRd",
        colorbar=dict(title="Rides"),
    ))
    fig.update_layout(title="Demand heatmap: hour × day of week",
                      xaxis_title="Day", yaxis_title="Hour",
                      yaxis=dict(autorange="reversed"))
    return jsonify(fig_json(fig))


@app.route("/api/chart/zone_demand")
def chart_zone():
    e = DATA["eda"]
    zones = [f"Zone {z}" for z in e["zone_demand"]["zone"]]
    fig = go.Figure(go.Bar(
        x=e["zone_demand"]["ride_demand"],
        y=zones,
        orientation="h",
        marker=dict(
            color=e["zone_demand"]["ride_demand"],
            colorscale="Blues",
            showscale=False,
        ),
    ))
    fig.update_layout(title="Top 10 zones by avg demand",
                      xaxis_title="Avg rides", yaxis=dict(autorange="reversed"))
    return jsonify(fig_json(fig))


@app.route("/api/chart/actual_vs_pred")
def chart_avp():
    r = DATA["regression"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=r["y_test"], y=r["yp_rf"],
        mode="markers", name="Random Forest",
        marker=dict(color="#3B82F6", size=4, opacity=0.5),
    ))
    fig.add_trace(go.Scatter(
        x=r["y_test"], y=r["yp_lr"],
        mode="markers", name="Linear Regression",
        marker=dict(color="#EF4444", size=4, opacity=0.3),
    ))
    mn, mx = min(r["y_test"]), max(r["y_test"])
    fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
                             name="Perfect", line=dict(color="#64748B", dash="dash", width=1)))
    fig.update_layout(title="Actual vs Predicted demand",
                      xaxis_title="Actual", yaxis_title="Predicted")
    return jsonify(fig_json(fig))


@app.route("/api/chart/residuals")
def chart_residuals():
    r = DATA["regression"]
    fig = go.Figure(go.Histogram(
        x=r["residuals"], nbinsx=60,
        marker_color="#10B981", opacity=0.8,
    ))
    fig.add_vline(x=0, line_color="#EF4444", line_dash="dash", line_width=1.5)
    fig.update_layout(title="Residuals — Random Forest",
                      xaxis_title="Residual (actual − predicted)", yaxis_title="Count")
    return jsonify(fig_json(fig))


@app.route("/api/chart/feature_importance")
def chart_fi():
    r = DATA["regression"]
    fi = dict(sorted(r["rf"]["feature_importance"].items(), key=lambda x: x[1]))
    fig = go.Figure(go.Bar(
        x=list(fi.values()), y=list(fi.keys()),
        orientation="h",
        marker=dict(color=list(fi.values()), colorscale="Blues", showscale=False),
    ))
    fig.update_layout(title="Feature importances (Random Forest)",
                      xaxis_title="Importance")
    return jsonify(fig_json(fig))


@app.route("/api/chart/model_comparison")
def chart_model_cmp():
    r = DATA["regression"]
    metrics = ["RMSE","MAE","R²","CV R²"]
    lr_vals = [r["lr"]["rmse"], r["lr"]["mae"], r["lr"]["r2"], r["lr"]["cv_r2"]]
    rf_vals = [r["rf"]["rmse"], r["rf"]["mae"], r["rf"]["r2"], r["rf"]["cv_r2"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Linear Regression", x=metrics, y=lr_vals,
                         marker_color="#94A3B8"))
    fig.add_trace(go.Bar(name="Random Forest",     x=metrics, y=rf_vals,
                         marker_color="#3B82F6"))
    fig.update_layout(title="Regression model comparison", barmode="group",
                      yaxis_title="Score")
    return jsonify(fig_json(fig))


@app.route("/api/chart/confusion_matrix")
def chart_cm():
    c = DATA["classification"]
    classes = c["classes"]
    cm = c["confusion_matrix"]
    fig = go.Figure(go.Heatmap(
        z=cm, x=classes, y=classes,
        colorscale="Blues",
        text=[[str(v) for v in row] for row in cm],
        texttemplate="%{text}",
        colorbar=dict(title="Count"),
    ))
    fig.update_layout(title=f"Confusion matrix (RF acc={c['acc_rf']:.3f})",
                      xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis=dict(autorange="reversed"))
    return jsonify(fig_json(fig))


@app.route("/api/chart/roc")
def chart_roc():
    c = DATA["classification"]
    fig = go.Figure()
    colors = ["#3B82F6","#10B981","#F59E0B","#EF4444"]
    for (cls, data), color in zip(c["roc"].items(), colors):
        fig.add_trace(go.Scatter(
            x=data["fpr"], y=data["tpr"], mode="lines",
            name=f"{cls} (AUC={data['auc']:.3f})",
            line=dict(color=color, width=2),
        ))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                             line=dict(color="#475569", dash="dash", width=1),
                             showlegend=False))
    fig.update_layout(title="ROC curves — one vs rest",
                      xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    return jsonify(fig_json(fig))


@app.route("/api/chart/cls_comparison")
def chart_cls_cmp():
    c = DATA["classification"]
    fig = go.Figure(go.Bar(
        x=["Logistic Regression","Random Forest"],
        y=[c["acc_log"]*100, c["acc_rf"]*100],
        marker_color=["#94A3B8","#3B82F6"],
        text=[f"{c['acc_log']*100:.1f}%", f"{c['acc_rf']*100:.1f}%"],
        textposition="outside",
        width=0.4,
    ))
    fig.update_layout(title="Classifier accuracy comparison",
                      yaxis=dict(range=[0,110], title="Accuracy (%)"))
    return jsonify(fig_json(fig))


@app.route("/api/chart/mc_histogram")
def chart_mc_hist():
    m = DATA["montecarlo"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=m["histogram"], nbinsx=80,
        marker_color="#3B82F6", opacity=0.8, name="Earnings",
    ))
    fig.add_vline(x=m["mean"],    line_color="#EF4444", line_width=2,
                  annotation_text=f"Mean ${m['mean']:,.0f}", annotation_position="top right")
    fig.add_vline(x=m["ci_low"],  line_color="#F59E0B", line_dash="dash", line_width=1.5)
    fig.add_vline(x=m["ci_high"], line_color="#F59E0B", line_dash="dash", line_width=1.5,
                  annotation_text="95% CI", annotation_position="top left")
    fig.update_layout(title="Distribution of daily driver earnings (10,000 simulations)",
                      xaxis_title="Daily earnings (USD)", yaxis_title="Count")
    return jsonify(fig_json(fig))


@app.route("/api/chart/mc_running_mean")
def chart_mc_running():
    m = DATA["montecarlo"]
    x = list(range(1, m["n_sim"]+1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=m["running_mean"],
        mode="lines", line=dict(color="#3B82F6", width=1.2),
        name="Running mean",
    ))
    fig.add_hline(y=m["mean"], line_color="#EF4444", line_dash="dash",
                  annotation_text=f"True mean ${m['mean']:,.0f}")
    fig.update_layout(title="Law of Large Numbers — running mean convergence",
                      xaxis_title="Simulations (log scale)", yaxis_title="Running mean (USD)",
                      xaxis_type="log")
    return jsonify(fig_json(fig))


@app.route("/api/chart/mc_vehicle_earnings")
def chart_mc_vehicle():
    m = DATA["montecarlo"]
    c = DATA["classification"]
    classes = c["classes"]
    probs   = np.array(c["vehicle_probs"])
    probs   = probs / probs.sum()
    from ml.engine import FARE_RATES
    contrib = {v: FARE_RATES[v] * probs[i] for i, v in enumerate(classes)}
    fig = go.Figure(go.Bar(
        x=list(contrib.keys()),
        y=list(contrib.values()),
        marker_color=[VEHICLE_COLORS.get(v,"#64748B") for v in contrib],
        text=[f"${v:.2f}" for v in contrib.values()],
        textposition="outside",
    ))
    fig.update_layout(title="Expected earnings contribution per vehicle type",
                      yaxis_title="Weighted avg fare (USD)")
    return jsonify(fig_json(fig))


@app.route("/api/chart/pca_variance")
def chart_pca_var():
    p = DATA["pca"]
    x = list(range(1, len(p["explained_variance"])+1))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x, y=[v*100 for v in p["explained_variance"]],
        name="Individual", marker_color="#3B82F6", opacity=0.8,
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[v*100 for v in p["cumulative"]],
        mode="lines+markers", name="Cumulative",
        line=dict(color="#EF4444", width=2),
    ))
    fig.add_hline(y=90, line_color="#10B981", line_dash="dash",
                  annotation_text="90% threshold")
    fig.update_layout(title="Explained variance by principal component",
                      xaxis_title="Principal component", yaxis_title="Variance (%)")
    return jsonify(fig_json(fig))


@app.route("/api/chart/pca_scatter")
def chart_pca_scatter():
    p = DATA["pca"]
    fig = go.Figure()
    for vt, color in VEHICLE_COLORS.items():
        idx = [i for i,l in enumerate(p["scatter_labels"]) if l == vt]
        fig.add_trace(go.Scatter(
            x=[p["scatter_x"][i] for i in idx],
            y=[p["scatter_y"][i] for i in idx],
            mode="markers", name=vt,
            marker=dict(color=color, size=4, opacity=0.4),
        ))
    fig.update_layout(
        title=f"PCA 2D projection — vehicle clusters<br>"
              f"<sup>PC1={p['pc1_var']:.1f}%  PC2={p['pc2_var']:.1f}%</sup>",
        xaxis_title=f"PC1 ({p['pc1_var']:.1f}%)",
        yaxis_title=f"PC2 ({p['pc2_var']:.1f}%)",
    )
    return jsonify(fig_json(fig))


@app.route("/api/stats")
def api_stats():
    e = DATA["eda"]
    m = DATA["montecarlo"]
    r = DATA["regression"]
    c = DATA["classification"]
    return jsonify({
        "kpis": {
            "total_trips":   e["total_trips"],
            "avg_demand":    round(e["avg_demand"], 1),
            "peak_hour":     e["peak_hour"],
            "rf_accuracy":   round(c["acc_rf"]*100, 1),
            "mean_earnings": round(m["mean"], 2),
            "r2":            round(r["rf"]["r2"], 3),
        },
        "regression": {
            "lr_rmse": round(r["lr"]["rmse"],2), "lr_r2": round(r["lr"]["r2"],3),
            "rf_rmse": round(r["rf"]["rmse"],2), "rf_r2": round(r["rf"]["r2"],3),
        },
        "montecarlo": {
            "mean": round(m["mean"],2), "std": round(m["std"],2),
            "ci_low": round(m["ci_low"],2), "ci_high": round(m["ci_high"],2),
        },
        "classification": {
            "acc_log": round(c["acc_log"]*100,1),
            "acc_rf":  round(c["acc_rf"]*100,1),
        },
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=3000)


# ── Extra charts needed by EDA page ─────────────────────────
@app.route("/api/chart/daily_demand")
def chart_daily():
    e = DATA["eda"]
    day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    fig = go.Figure(go.Bar(
        x=[day_names[d] for d in e["daily_demand"]["day_of_week"]],
        y=e["daily_demand"]["ride_demand"],
        marker=dict(color=e["daily_demand"]["ride_demand"],
                    colorscale="Blues", showscale=False),
        text=[f"{v:.1f}" for v in e["daily_demand"]["ride_demand"]],
        textposition="outside",
    ))
    fig.update_layout(title="Average demand by day of week", yaxis_title="Avg rides")
    return jsonify(fig_json(fig))


@app.route("/api/chart/demand_hist")
def chart_demand_hist():
    df = DATA["df"]
    fig = go.Figure(go.Histogram(
        x=df["ride_demand"].tolist(), nbinsx=50,
        marker_color="#3B82F6", opacity=0.8,
    ))
    fig.update_layout(title="Ride demand distribution",
                      xaxis_title="Rides per zone/hour", yaxis_title="Count")
    return jsonify(fig_json(fig))