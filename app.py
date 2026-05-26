from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as npx
import warnings
import os

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# ── Load model and data ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ivdd_best_model.pkl")
DISC_CSV   = os.path.join(BASE_DIR, "disc_scored.csv")
TEST_XLSX  = os.path.join(BASE_DIR, "ivdd_app_test_inputs.xlsx")

model = joblib.load(MODEL_PATH)
disc_df = pd.read_csv(DISC_CSV)
test_df = pd.read_excel(TEST_XLSX)

FEATURE_COLS = [
    "disc_height_index",
    "t2_signal_score",
    "texture_entropy",
    "bulge_prob",
    "endplate_proxy",
    "genetic_risk_score",
    "mechanism_risk_score",
    "imaging_risk_score",
    "CDDY_FGF4_CFA12_copies",
    "breed_genetic_prior",
    "age_months",
    "weight_kg",
]

CLASS_LABELS = {0: "Low", 1: "Medium", 2: "High"}
RISK_COLORS  = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}


def _make_prediction(row: dict) -> dict:
    """Run model on a single feature dict and return enriched result."""
    X = pd.DataFrame([{c: row[c] for c in FEATURE_COLS}])
    pred_idx  = int(model.predict(X)[0])
    proba     = model.predict_proba(X)[0].tolist()
    label     = CLASS_LABELS[pred_idx]
    return {
        "predicted_class": pred_idx,
        "risk_tier": label,
        "risk_color": RISK_COLORS[label],
        "probabilities": {CLASS_LABELS[i]: round(p, 4) for i, p in enumerate(proba)},
    }


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": str(type(model).__name__)})


@app.route("/feature-info", methods=["GET"])
def feature_info():
    """Return feature names, ranges, and importances for the UI."""
    importances = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))
    stats = disc_df[
        ["disc_height_index", "t2_signal_score", "texture_entropy", "bulge_prob",
         "endplate_proxy", "overall_risk"]
    ].describe().to_dict()
    return jsonify({
        "features": FEATURE_COLS,
        "importances": importances,
        "stats": stats,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict risk tier for a single disc observation.
    Body: JSON with all FEATURE_COLS keys plus optional metadata
          (dog_id, disc_level, breed, sex).
    """
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Empty request body"}), 400

    missing = [c for c in FEATURE_COLS if c not in data]
    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    try:
        result = _make_prediction(data)
        result["input"] = {c: data[c] for c in FEATURE_COLS}
        result["metadata"] = {
            k: data.get(k) for k in ("dog_id", "disc_level", "breed", "sex")
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    """
    Batch predict from a list of records.
    Body: {"records": [ {...}, ... ]}
    """
    data = request.get_json(force=True)
    if not data or "records" not in data:
        return jsonify({"error": "Body must contain 'records' list"}), 400

    results = []
    for i, rec in enumerate(data["records"]):
        missing = [c for c in FEATURE_COLS if c not in rec]
        if missing:
            results.append({"index": i, "error": f"Missing: {missing}"})
            continue
        try:
            r = _make_prediction(rec)
            r["index"] = i
            r["metadata"] = {k: rec.get(k) for k in ("dog_id", "disc_level", "breed", "sex", "test_case")}
            results.append(r)
        except Exception as e:
            results.append({"index": i, "error": str(e)})

    return jsonify({"results": results, "count": len(results)})


@app.route("/test-cases", methods=["GET"])
def test_cases():
    """Return all rows from the test inputs XLSX as JSON."""
    records = test_df.to_dict(orient="records")
    return jsonify({"test_cases": records, "count": len(records)})


@app.route("/disc-data", methods=["GET"])
def disc_data():
    """
    Return the full disc_scored dataset with optional filters.
    Query params: dog_id, risk_tier, disc_level
    """
    df = disc_df.copy()
    for param in ("dog_id", "risk_tier", "disc_level"):
        val = request.args.get(param)
        if val:
            df = df[df[param] == val]

    summary = {
        "total_records": len(df),
        "risk_distribution": df["risk_tier"].value_counts().to_dict(),
        "avg_overall_risk": round(float(df["overall_risk"].mean()), 4),
    }
    return jsonify({
        "summary": summary,
        "records": df.to_dict(orient="records"),
    })


@app.route("/dogs", methods=["GET"])
def dogs():
    """Return list of unique dog IDs."""
    dog_ids = sorted(disc_df["dog_id"].unique().tolist())
    dog_summary = []
    for dog_id in dog_ids:
        sub = disc_df[disc_df["dog_id"] == dog_id]
        dog_summary.append({
            "dog_id": dog_id,
            "breed": sub["breed"].iloc[0],
            "sex": sub["sex"].iloc[0],
            "age_months": int(sub["age_months"].iloc[0]),
            "weight_kg": float(sub["weight_kg"].iloc[0]),
            "disc_count": len(sub),
            "highest_risk_tier": sub.loc[sub["overall_risk"].idxmax(), "risk_tier"],
            "max_overall_risk": round(float(sub["overall_risk"].max()), 4),
        })
    return jsonify({"dogs": dog_summary, "count": len(dog_summary)})


@app.route("/dogs/<dog_id>", methods=["GET"])
def dog_detail(dog_id):
    """Return all disc records for a specific dog."""
    sub = disc_df[disc_df["dog_id"] == dog_id]
    if sub.empty:
        return jsonify({"error": f"Dog '{dog_id}' not found"}), 404

    meta = {
        "dog_id": dog_id,
        "breed": sub["breed"].iloc[0],
        "sex": sub["sex"].iloc[0],
        "age_months": int(sub["age_months"].iloc[0]),
        "weight_kg": float(sub["weight_kg"].iloc[0]),
        "CDDY_FGF4_CFA12_copies": int(sub["CDDY_FGF4_CFA12_copies"].iloc[0]),
    }
    discs = sub[["disc_level", "overall_risk", "risk_tier",
                 "imaging_risk_score", "genetic_risk_score", "mechanism_risk_score"]].to_dict(orient="records")

    return jsonify({"dog": meta, "discs": discs, "disc_count": len(discs)})


@app.route("/stats", methods=["GET"])
def stats():
    """Global summary statistics for the dashboard."""
    total_dogs = disc_df["dog_id"].nunique()
    total_discs = len(disc_df)
    tier_counts = disc_df["risk_tier"].value_counts().to_dict()
    breed_risk = (
        disc_df.groupby("breed")["overall_risk"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .round(4)
        .to_dict()
    )
    top_risk_discs = (
        disc_df.nlargest(5, "overall_risk")[
            ["dog_id", "disc_level", "breed", "risk_tier", "overall_risk"]
        ].to_dict(orient="records")
    )

    return jsonify({
        "total_dogs": total_dogs,
        "total_discs": total_discs,
        "risk_distribution": tier_counts,
        "avg_overall_risk": round(float(disc_df["overall_risk"].mean()), 4),
        "breed_avg_risk": breed_risk,
        "top_risk_discs": top_risk_discs,
    })


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting IVDD Flask backend on http://localhost:5000")
    app.run(host="0.0.0.0", port=6000, debug=True)
