from pathlib import Path
import pandas as pd
from flask import Flask, jsonify, render_template, request
from generate_dataset import create_benchmark_dataset
from ml_engine import evaluate_dataset_and_models

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "disaster_relief_dataset.csv"

app = Flask(__name__)

def load_df() -> pd.DataFrame:
    if not CSV_PATH.exists():
        return create_benchmark_dataset(str(CSV_PATH), n_samples=600, seed=42)
    return pd.read_csv(CSV_PATH)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/evaluate", methods=["GET"])
def evaluate():
    med = int(request.args.get("medical", 1200))
    food = int(request.args.get("food", 1800))
    rescue = int(request.args.get("rescue", 1000))

    df = load_df()
    results = evaluate_dataset_and_models(
        df,
        {
            "Medical": med,
            "Food & Water": food,
            "Rescue & Shelter": rescue,
        },
    )
    return jsonify(results)

@app.route("/api/upload_csv", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    df = pd.read_csv(file)
    required = {
        "disaster_type",
        "threat_level",
        "affected_norm",
        "vulnerability_index",
        "urgency_norm",
        "domain_priority_score",
        "required_resource",
        "required_qty",
        "ground_truth_severity",
    }
    if not required.issubset(set(df.columns)):
        return jsonify({"error": f"CSV missing columns: {sorted(required - set(df.columns))}"}), 400
    df.to_csv(CSV_PATH, index=False)
    return jsonify({"status": "uploaded", "rows": len(df)})

@app.route("/api/regenerate", methods=["POST"])
def regenerate():
    data = request.get_json(silent=True) or {}
    samples = int(data.get("samples", 600))
    seed = int(data.get("seed", 42))
    df = create_benchmark_dataset(str(CSV_PATH), n_samples=samples, seed=seed)
    return jsonify({"status": "regenerated", "rows": len(df)})

if __name__ == "__main__":
    load_df()
    app.run(debug=True, port=5000)