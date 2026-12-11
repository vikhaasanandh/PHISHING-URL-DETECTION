# Phishing URL Detection

End-to-end implementation of **Phishing URL Detection** using **DSA string algorithms**, **cyber-security lexical & WHOIS domain-age analysis**, and **supervised machine learning** on the **UCI PhiUSIIL Phishing URL Dataset** (235,795 URLs).

## Project Structure

- `src/fetch_dataset.py` — Downloads and caches the UCI PhiUSIIL Phishing URL Dataset (`id=967`) to `data/phiusiil_phishing_url.csv`.
- `src/feature_extractor.py` — Custom `O(n)` string-processing extractor producing **44 lexical & structural URL features** (length metrics, special character counts & ratios, IPv4/IPv6/hex-IP detection, punycode, suspicious TLDs, URL shorteners, Shannon entropy, character continuation rate, phishing keyword & brand-spoof scanning).
- `src/domain_age.py` — Live WHOIS domain age analyzer with JSON caching (`data/whois_cache.json`) and socket/thread timeout protection.
- `src/analyze_urls.py` — Compares Phishing vs Safe URLs across all 235,795 URLs and a stratified WHOIS domain-age sample; outputs `reports/feature_analysis_report.md` and plots in `reports/figures/`.
- `src/train_classifier.py` — Trains & evaluates Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting classifiers; outputs `reports/accuracy_report.md`, evaluation figures, and saved `.joblib` models in `models/`.
- `src/predict.py` — CLI and interactive URL classifier (`SAFE` / `PHISHING`) with probability score, risk explanation, and optional live WHOIS domain age lookup.
- `src/web_app.py` & `templates/index.html` — Flask web application with interactive URL scanner, batch scanner, feature analysis dashboard, and accuracy report viewer.
- `tests/test_phishing_detector.py` — Unit and end-to-end tests (`pytest`).

## Quick Start

```powershell
# 1. Create & activate virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Fetch dataset (cached in data/phiusiil_phishing_url.csv)
python -m src.fetch_dataset

# 3. Analyze phishing vs safe features + WHOIS domain age sample
python -m src.analyze_urls

# 4. Train classifiers & generate accuracy report
python -m src.train_classifier

# 5. Launch the Web Application (http://127.0.0.1:5000)
python -m src.web_app

# 6. Or classify URLs via CLI
python -m src.predict https://docs.example.org/guide http://192.168.1.10/account/login.php

# 7. Run tests
pytest -v
```

## Key Results Summary

- **Benchmark Classifier (All 44 String Features)**: `HistGradientBoosting` achieves **99.81% test accuracy** (`0.99782` F1, `0.99869` ROC-AUC, 5-fold CV `99.80% +/- 0.01%`) on the held-out 47,159-URL test split.
- **Domain-Generalizable Classifier (17 `www.`-Normalized Domain & Attack Features)**: `Random Forest` achieves **81.56% test accuracy** (`89.70%` precision, `0.844` ROC-AUC) without overfitting to PhiUSIIL's `https://` + `www.` + root-homepage/path collection bias, accurately classifying legitimate deep URLs, subdomains, and portal login paths (e.g., `https://docs.example.org/guide`, `https://portal.example.edu.in/erp/StudentLoginAction.do`) as `SAFE`.
- **WHOIS Domain Age Study**: Resolved Safe domains had a median age of **7,035 days (~19.3 years)** vs **2,983 days (~8.2 years)** for resolved Phishing domains (with 14/25 sampled phishing domains failing WHOIS creation-date resolution).
