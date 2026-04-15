import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(page_title="BMW Sales Predictor", page_icon="🚗", layout="wide")


def _load_artifact():
    """Load the deployment artifact with safe fallback."""
    bundle_path = "model_bundle.pkl"
    model_path = "best_model.pkl"

    if os.path.exists(bundle_path):
        artifact = joblib.load(bundle_path)
        if isinstance(artifact, dict) and "model" in artifact:
            return artifact

    if os.path.exists(model_path):
        # Fallback for old export that only has model
        model = joblib.load(model_path)
        return {
            "model": model,
            "scaler": None,
            "feature_names": [],
            "target_name": "Target",
            "problem_type": "regression",
            "best_metric_name": "Score",
            "best_metric_value": None,
            "feature_summary": {},
        }

    return None


artifact = _load_artifact()
if artifact is None:
    st.error(
        "Model file not found. Please run your notebook first so it creates "
        "`model_bundle.pkl` (or `best_model.pkl`)."
    )
    st.stop()


model = artifact["model"]
scaler = artifact.get("scaler")
feature_names = artifact.get("feature_names", [])
target_name = artifact.get("target_name", "Target")
problem_type = artifact.get("problem_type", "regression")
best_metric_name = artifact.get("best_metric_name", "Score")
best_metric_value = artifact.get("best_metric_value")
feature_summary = artifact.get("feature_summary", {})


st.title("🚗 BMW Smart Prediction Dashboard")
st.caption("Professional ML app for interactive predictions and live input analytics.")

col_a, col_b, col_c = st.columns(3)
col_a.metric("Problem Type", problem_type.capitalize())
col_b.metric("Target", target_name)
if best_metric_value is not None:
    col_c.metric(f"Best {best_metric_name}", f"{best_metric_value:.4f}")
else:
    col_c.metric("Best Metric", "N/A")

st.divider()


def _default_from_summary(name, fallback=0.0):
    if name in feature_summary and "mean" in feature_summary[name]:
        return float(feature_summary[name]["mean"])
    return float(fallback)


def _range_from_summary(name, default_val):
    if name in feature_summary:
        mn = feature_summary[name].get("min", default_val - 10.0)
        mx = feature_summary[name].get("max", default_val + 10.0)
        if mn == mx:
            mn, mx = mn - 1.0, mx + 1.0
        return float(mn), float(mx)
    return float(default_val - 10.0), float(default_val + 10.0)


st.sidebar.header("Input Features")
inputs = {}

if not feature_names:
    st.warning(
        "Feature metadata is missing (old model format). "
        "Run notebook again to generate `model_bundle.pkl` for dynamic inputs."
    )
    manual_cols = st.sidebar.number_input("Number of input features", 1, 100, 5)
    feature_names = [f"feature_{i+1}" for i in range(manual_cols)]

for feature in feature_names:
    default_val = _default_from_summary(feature, 0.0)
    min_v, max_v = _range_from_summary(feature, default_val)
    inputs[feature] = st.sidebar.slider(
        label=feature,
        min_value=min_v,
        max_value=max_v,
        value=float(np.clip(default_val, min_v, max_v)),
        step=float((max_v - min_v) / 200) if max_v > min_v else 0.1,
    )

input_df = pd.DataFrame([inputs], columns=feature_names)
model_input = scaler.transform(input_df) if scaler is not None else input_df.values


left, right = st.columns([1, 1])

with left:
    st.subheader("Prediction")
    pred = model.predict(model_input)[0]

    if problem_type == "classification":
        st.success(f"Predicted Class: {pred}")
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(model_input)[0]
            class_labels = [str(c) for c in model.classes_]
            prob_df = pd.DataFrame({"Class": class_labels, "Probability": probs})
            fig_prob = px.bar(
                prob_df,
                x="Class",
                y="Probability",
                title="Class Probability Distribution",
                color="Probability",
                color_continuous_scale="Blues",
            )
            fig_prob.update_layout(height=380)
            st.plotly_chart(fig_prob, use_container_width=True)
    else:
        st.success(f"Predicted {target_name}: {float(pred):,.4f}")

with right:
    st.subheader("Live Input Profile")
    profile_df = pd.DataFrame({"Feature": feature_names, "Value": [inputs[f] for f in feature_names]})
    fig_input = px.bar(
        profile_df,
        x="Feature",
        y="Value",
        title="Current Input Values",
        color="Value",
        color_continuous_scale="Viridis",
    )
    fig_input.update_layout(height=380, xaxis_tickangle=-35)
    st.plotly_chart(fig_input, use_container_width=True)


st.subheader("Input vs Training Mean")
mean_vals = [feature_summary.get(f, {}).get("mean", np.nan) for f in feature_names]
compare_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Input": [inputs[f] for f in feature_names],
        "Training Mean": mean_vals,
    }
)
compare_long = compare_df.melt(id_vars="Feature", var_name="Series", value_name="Value")

fig_compare = px.line(
    compare_long,
    x="Feature",
    y="Value",
    color="Series",
    markers=True,
    title="Input Trend vs Training Mean",
)
fig_compare.update_layout(height=420, xaxis_tickangle=-35)
st.plotly_chart(fig_compare, use_container_width=True)


st.subheader("Feature Radar View")
if len(feature_names) >= 3:
    radar_df = compare_df.dropna()
    fig_radar = go.Figure()
    fig_radar.add_trace(
        go.Scatterpolar(
            r=radar_df["Input"],
            theta=radar_df["Feature"],
            fill="toself",
            name="Input",
        )
    )
    if not radar_df["Training Mean"].isna().all():
        fig_radar.add_trace(
            go.Scatterpolar(
                r=radar_df["Training Mean"],
                theta=radar_df["Feature"],
                fill="toself",
                name="Training Mean",
            )
        )
    fig_radar.update_layout(
        title="Radar Comparison",
        polar=dict(radialaxis=dict(visible=True)),
        height=460,
    )
    st.plotly_chart(fig_radar, use_container_width=True)
else:
    st.info("Radar chart appears when you have at least 3 features.")


st.caption("Tip: Re-run your notebook whenever you retrain so app uses latest model artifacts.")
