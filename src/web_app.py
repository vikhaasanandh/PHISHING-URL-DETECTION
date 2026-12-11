"""Flask web application for Phishing URL Detection & Analytics Dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from flask import Flask, jsonify, render_template, request, send_from_directory

from src.feature_extractor import extract_url_features
from src.predict import load_bundle, predict_url


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _parse_markdown_tables(md_text: str) -> list[list[dict[str, str]]]:
    """Parse GitHub-flavored markdown tables into lists of row dicts."""
    tables: list[list[dict[str, str]]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-|:]+\|$", lines[i + 1].strip()):
            headers = [h.strip() for h in line.strip("|").split("|")]
            i += 2
            rows: list[dict[str, str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                vals = [v.strip() for v in lines[i].strip().strip("|").split("|")]
                if len(vals) == len(headers):
                    rows.append(dict(zip(headers, vals)))
                i += 1
            tables.append(rows)
            continue
        i += 1
    return tables


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(TEMPLATES_DIR))
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    bundles = {
        "robust": load_bundle("robust"),
        "benchmark": load_bundle("benchmark"),
    }

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/figures/<path:filename>")
    def serve_figure(filename: str):
        return send_from_directory(str(FIGURES_DIR), filename)

    @app.get("/api/summary")
    def api_summary():
        feat_md = (REPORTS_DIR / "feature_analysis_report.md").read_text(encoding="utf-8")
        acc_md = (REPORTS_DIR / "accuracy_report.md").read_text(encoding="utf-8")
        feat_tables = _parse_markdown_tables(feat_md)
        acc_tables = _parse_markdown_tables(acc_md)

        return jsonify({
            "dataset": {
                "name": "UCI PhiUSIIL Phishing URL Dataset",
                "total_urls": 235795,
                "phishing_urls": 100945,
                "safe_urls": 134850,
                "train_urls": 188636,
                "test_urls": 47159,
                "num_features": 44,
            },
            "feature_comparison": feat_tables[0] if len(feat_tables) > 0 else [],
            "domain_age_summary": feat_tables[1] if len(feat_tables) > 1 else [],
            "benchmark_models": acc_tables[0] if len(acc_tables) > 0 else [],
            "robust_models": acc_tables[1] if len(acc_tables) > 1 else [],
            "real_world_probe": acc_tables[2] if len(acc_tables) > 2 else [],
            "figures": [
                "feature_comparison.png",
                "domain_age_comparison.png",
                "model_evaluation.png",
                "feature_importance.png",
            ],
        })

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url", "")).strip()
        if not url:
            return jsonify({"error": "Please provide a non-empty URL."}), 400

        mode = payload.get("mode", "robust")
        if mode not in {"robust", "benchmark"}:
            return jsonify({"error": "Invalid mode; expected 'robust' or 'benchmark'."}), 400

        check_whois = bool(payload.get("check_whois", True))
        result = predict_url(url, mode=mode, check_whois=check_whois, bundle=bundles[mode])
        all_features = extract_url_features(url).to_dict()

        resp = result.to_dict()
        resp["all_features"] = all_features
        return jsonify(resp)

    @app.post("/api/predict-batch")
    def api_predict_batch():
        payload = request.get_json(silent=True) or {}
        raw_urls = payload.get("urls", [])
        if not isinstance(raw_urls, list):
            return jsonify({"error": "'urls' must be a list of strings."}), 400

        urls = [str(u).strip() for u in raw_urls if str(u).strip()][:50]
        if not urls:
            return jsonify({"error": "Please provide at least one URL."}), 400

        mode = payload.get("mode", "robust")
        if mode not in {"robust", "benchmark"}:
            return jsonify({"error": "Invalid mode; expected 'robust' or 'benchmark'."}), 400

        check_whois = bool(payload.get("check_whois", False))
        results = [
            predict_url(u, mode=mode, check_whois=check_whois, bundle=bundles[mode]).to_dict()
            for u in urls
        ]
        return jsonify({"count": len(results), "results": results})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phishing URL Detection web application.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app()
    print(f"Phishing URL Detector Web App running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
