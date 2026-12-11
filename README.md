# Phishing URL Detection

End-to-end implementation of **Phishing URL Detection** combining **DSA `O(n)` string algorithms**, **cyber-security lexical & live WHOIS domain-age analysis**, and **supervised machine learning** on the **UCI PhiUSIIL Phishing URL Dataset** (`235,795` URLs), served via both a **Flask Web Dashboard** and a **CLI Predictor**.

> Pre-trained models (`models/*.joblib`) and evaluation reports (`reports/`) are included in this repository, so you can launch the web application or run predictions right after installing `requirements.txt`.

## Features

- **DSA String Feature Extractor (`44` features)**: Single-pass `O(n)` character scanning, URL/domain Shannon entropy, character continuation rate, IPv4/IPv6/hex/integer IP host detection, punycode (`xn--`), suspicious TLD & URL-shortener detection, percent-encoding obfuscation, `@` / `//` redirect checks, and brand/keyword scanning.
- **Live WHOIS Domain Age Analyzer**: Resolves domain creation dates with thread-safe JSON caching and socket timeouts, calibrating risk for newly registered domains (`< 90` days) vs. long-established clean domains (`>= 5` and `>= 10` years).
- **Dual ML Modes**:
  - **Benchmark Mode (`44` features, `HistGradientBoosting`)**: `99.813%` test accuracy on the UCI PhiUSIIL split.
  - **Robust Generalizable Mode (`17` `www.`-normalized domain & attack-signal features, `Random Forest`)**: Mitigates PhiUSIIL's HTTPS / `www.` / root-homepage collection bias so legitimate deep URLs, subdomains, and portal login paths classify accurately as `SAFE`.
- **Flask Web Dashboard**: Interactive URL scanner with risk meter, batch scanner (up to `50` URLs), dataset feature analysis tab, and model accuracy report tab.

## Project Structure

```text
├── src/
│   ├── fetch_dataset.py       # Download & cache UCI PhiUSIIL dataset (id=967)
│   ├── feature_extractor.py   # Custom O(n) DSA string feature extractor (44 features)
│   ├── domain_age.py          # WHOIS domain age lookup with caching & timeouts
│   ├── analyze_urls.py        # Phishing vs Safe analysis & visualization generator
│   ├── train_classifier.py    # Model training, 5-fold CV & accuracy report generator
│   ├── predict.py             # CLI & programmatic URL classifier
│   └── web_app.py             # Flask web application & JSON API
├── templates/
│   └── index.html             # Single-page web dashboard UI
├── models/
│   ├── phishing_detector.joblib
│   └── phishing_detector_robust.joblib
├── reports/
│   ├── feature_analysis_report.md
│   ├── accuracy_report.md
│   └── figures/
├── data/
│   └── domain_age_sample.csv
├── tests/
│   └── test_phishing_detector.py
├── requirements.txt
└── pyproject.toml
```

## Quick Start

```powershell
# 1. Create & activate virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Launch the Web Application (http://127.0.0.1:5000)
python -m src.web_app

# 3. Or classify URLs via CLI (interactive mode if no URLs passed)
python -m src.predict https://docs.example.org/guide http://192.168.1.10/account/login.php

# 4. Run unit & web API tests
pytest -v
```

### Re-running Data Pipeline & Retraining (Optional)

```powershell
python -m src.fetch_dataset      # Downloads 235,795-URL CSV to data/
python -m src.analyze_urls       # Rebuilds feature analysis report & plots
python -m src.train_classifier   # Retrains models & updates accuracy report
```

## Web API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Web dashboard UI (URL Scanner, Feature Analysis, Accuracy Report) |
| `/api/predict` | `POST` | JSON `{"url": "...", "mode": "robust" \| "benchmark", "check_whois": true}` |
| `/api/predict-batch` | `POST` | JSON `{"urls": ["..."], "mode": "robust", "check_whois": false}` (up to 50 URLs) |
| `/api/summary` | `GET` | Dataset statistics, feature comparisons, and model evaluation metrics |
| `/figures/<filename>` | `GET` | Serves generated evaluation and distribution charts |

## Results & Visualizations

### 1. Benchmark Model Comparison (`47,159` Held-Out Test URLs)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | 5-Fold CV Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| **HistGradientBoosting** | **0.99813** | **0.99975** | **0.99589** | **0.99782** | 0.99869 | `0.99797 +/- 0.00010` |
| Random Forest | 0.99809 | 0.99965 | 0.99589 | 0.99777 | **0.99882** | `0.99792 +/- 0.00011` |
| Logistic Regression | 0.99809 | 0.99980 | 0.99574 | 0.99777 | 0.99876 | `0.99786 +/- 0.00018` |
| Decision Tree | 0.99779 | 0.99945 | 0.99539 | 0.99742 | 0.99789 | `0.99779 +/- 0.00012` |

- **Domain-Generalizable Model (`17` features, `Random Forest`)**: `81.556%` accuracy, `89.704%` precision, `0.84402` ROC-AUC — accurately classifies legitimate deep URLs, subdomains, and login paths (`https://docs.example.org/guide`, `https://portal.example.edu.in/erp/StudentLoginAction.do`) as `SAFE`.
- **WHOIS Domain Age Study (`50` sampled domains, `30` resolved)**: Safe domains had a median age of `7,035` days (`~19.3` years) vs. `2,983` days (`~8.2` years) for resolved Phishing domains (`14/25` sampled phishing domains failed WHOIS creation-date resolution).

### 2. Generated Analysis & Evaluation Plots

![Lexical Feature Comparison](reports/figures/feature_comparison.png)

![WHOIS Domain Age Comparison](reports/figures/domain_age_comparison.png)

![Model Confusion Matrix and ROC Curves](reports/figures/model_evaluation.png)

![Top 15 Feature Importances](reports/figures/feature_importance.png)

## License

Released under the [MIT License](LICENSE).
