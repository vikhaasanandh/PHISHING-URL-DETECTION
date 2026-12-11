"""Train and evaluate ML classifiers for Phishing URL Detection and generate an accuracy report."""

from __future__ import annotations

import os
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.analyze_urls import EXTRACTED_PATH, FIGURES_DIR, REPORTS_DIR, _df_to_markdown, build_or_load_feature_dataset
from src.feature_extractor import FEATURE_NAMES, extract_url_features


MODELS_DIR = PROJECT_ROOT / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "phishing_detector.joblib"
ROBUST_MODEL_BUNDLE_PATH = MODELS_DIR / "phishing_detector_robust.joblib"

# Domain-lexical + explicit phishing-attack signals (independent of www./HTTPS/root-path dataset bias)
ROBUST_FEATURE_NAMES: tuple[str, ...] = (
    "effective_domain_length",
    "has_deep_subdomains",
    "effective_domain_entropy",
    "domain_digits",
    "domain_hyphens",
    "domain_digit_ratio",
    "domain_suspicious_keywords",
    "has_ip_address",
    "has_port",
    "tld_length",
    "is_suspicious_tld",
    "is_punycode",
    "is_shortener",
    "has_at_symbol",
    "has_double_slash_redirect",
    "has_obfuscated_percent",
    "brand_in_subdomain",
)


def _build_models() -> dict[str, object]:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_depth=10,
            random_state=42,
        ),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    run_cv: bool = True,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, np.ndarray]]:
    """Train all candidate models and compute held-out test metrics + optional 5-fold CV."""
    models = _build_models()
    results = []
    trained: dict[str, object] = {}
    probs: dict[str, np.ndarray] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        cv_acc_mean = np.nan
        cv_acc_std = np.nan
        if run_cv:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
            cv_acc_mean = float(cv_scores.mean())
            cv_acc_std = float(cv_scores.std())

        results.append({
            "Model": name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 5),
            "Precision": round(float(precision_score(y_test, y_pred)), 5),
            "Recall": round(float(recall_score(y_test, y_pred)), 5),
            "F1_Score": round(float(f1_score(y_test, y_pred)), 5),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 5),
            "CV_5Fold_Acc": f"{cv_acc_mean:.5f} +/- {cv_acc_std:.5f}" if run_cv else "N/A",
            "Train_Sec": round(train_sec, 2),
        })
        trained[name] = model
        probs[name] = y_prob

    results_df = pd.DataFrame(results).sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).reset_index(drop=True)
    return results_df, trained, probs


def plot_evaluation(
    y_test: pd.Series,
    best_name: str,
    best_model: object,
    X_test: pd.DataFrame,
    probs: dict[str, np.ndarray],
    feature_names: tuple[str, ...],
) -> None:
    """Plot confusion matrix, ROC curves, and top feature importances."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # 1. Confusion matrix for best model
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Safe (0)", "Phishing (1)"],
        yticklabels=["Safe (0)", "Phishing (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix — {best_name}")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    # 2. ROC curves across all models
    for name, y_prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        axes[1].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_title("ROC Curves Across Classifiers")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_evaluation.png", dpi=150)
    plt.close(fig)

    # 3. Feature importance from Random Forest (or tree model)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        imp_df = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        fig2, ax2 = plt.subplots(figsize=(9, 6))
        sns.barplot(data=imp_df, x="importance", y="feature", color="#1f77b4", ax=ax2)
        ax2.set_title(f"Top 15 Most Important URL Features ({best_name})")
        ax2.set_xlabel("Feature Importance")
        ax2.set_ylabel("")
        fig2.tight_layout()
        fig2.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
        plt.close(fig2)


def probe_real_world_urls(full_model: object, robust_model: object) -> pd.DataFrame:
    """Compare full-feature vs path/scheme-robust models on canonical synthetic URLs."""
    test_cases = [
        ("https://www.example.com", "Safe"),
        ("https://www.example.com/search?q=phishing+detection", "Safe"),
        ("https://portal.example.org/app/session?lang=en", "Safe"),
        ("https://docs.example.net/reference/guide", "Safe"),
        ("http://example.com", "Safe"),
        ("http://192.168.1.10/account/login.php", "Phishing"),
        ("https://verify-account.secure-login-update.xyz/auth?cmd=login", "Phishing"),
        ("http://account-verify.support-check.tk/signin", "Phishing"),
        ("http://login-check.site//verify%20account@example.tk", "Phishing"),
    ]
    rows = []
    for url, expected in test_cases:
        feats = extract_url_features(url).to_dict()
        x_full = pd.DataFrame([feats])[list(FEATURE_NAMES)]
        x_rob = pd.DataFrame([feats])[list(ROBUST_FEATURE_NAMES)]
        p_full = float(full_model.predict_proba(x_full)[0, 1])
        p_rob = float(robust_model.predict_proba(x_rob)[0, 1])
        rows.append({
            "URL": url,
            "Expected": expected,
            "Full_Model_Pred": "Phishing" if p_full >= 0.5 else "Safe",
            "Full_Phish_Prob": round(p_full, 4),
            "Robust_Model_Pred": "Phishing" if p_rob >= 0.5 else "Safe",
            "Robust_Phish_Prob": round(p_rob, 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = build_or_load_feature_dataset(force=False) if not EXTRACTED_PATH.exists() else pd.read_csv(EXTRACTED_PATH)
    X_full = df[list(FEATURE_NAMES)]
    y = df["is_phishing"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=0.20, stratify=y, random_state=42
    )

    print(f"Training on {len(X_train):,} URLs, testing on {len(X_test):,} URLs (stratified 80/20 split)...")
    print("\n--- Benchmark Evaluation (All 44 Lexical Features) ---")
    results_df, trained_models, test_probs = evaluate_models(X_train, X_test, y_train, y_test, run_cv=True)
    print(results_df.to_string(index=False))

    best_name = str(results_df.iloc[0]["Model"])
    best_model = trained_models[best_name]
    y_pred_best = best_model.predict(X_test)
    clf_report_text = classification_report(
        y_test,
        y_pred_best,
        target_names=["Safe (0)", "Phishing (1)"],
        digits=5,
    )
    cm_best = confusion_matrix(y_test, y_pred_best)
    print(f"\nBest Benchmark Model: {best_name}")
    print(clf_report_text)
    print("Confusion Matrix [[TN, FP], [FN, TP]]:\n", cm_best)

    # Also train a Random Forest specifically for feature importance if HistGradientBoosting won
    rf_model = trained_models["Random Forest"]
    imp_source_name = best_name if hasattr(best_model, "feature_importances_") else "Random Forest"
    imp_source_model = best_model if hasattr(best_model, "feature_importances_") else rf_model
    plot_evaluation(y_test, imp_source_name, imp_source_model, X_test, test_probs, FEATURE_NAMES)

    # Train Path/Scheme-Robust Model (excluding dataset collection artifacts)
    print("\n--- Domain-Generalizable Model (17 Domain-Lexical + Attack-Signal Features) ---")
    X_train_rob = X_train[list(ROBUST_FEATURE_NAMES)]
    X_test_rob = X_test[list(ROBUST_FEATURE_NAMES)]
    rob_results_df, rob_trained, _ = evaluate_models(
        X_train_rob, X_test_rob, y_train, y_test, run_cv=False
    )
    print(rob_results_df.to_string(index=False))
    best_rob_name = str(rob_results_df.iloc[0]["Model"])
    best_rob_model = rob_trained[best_rob_name]

    # Probe real-world URLs
    probe_df = probe_real_world_urls(best_model, best_rob_model)
    print("\n--- Real-World URL Generalization Check ---")
    print(probe_df.to_string(index=False))

    # Save model bundles
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": FEATURE_NAMES,
            "positive_label": "Phishing (1)",
            "negative_label": "Safe (0)",
        },
        MODEL_BUNDLE_PATH,
    )
    joblib.dump(
        {
            "model": best_rob_model,
            "model_name": best_rob_name,
            "feature_names": ROBUST_FEATURE_NAMES,
            "positive_label": "Phishing (1)",
            "negative_label": "Safe (0)",
        },
        ROBUST_MODEL_BUNDLE_PATH,
    )
    print(f"\nSaved benchmark model bundle to {MODEL_BUNDLE_PATH}")
    print(f"Saved robust model bundle to {ROBUST_MODEL_BUNDLE_PATH}")

    # Write Accuracy Report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tn, fp, fn, tp = cm_best.ravel()
    report_lines = [
        "# Phishing URL Classifier — Accuracy & Evaluation Report",
        "",
        f"- **Dataset**: UCI PhiUSIIL Phishing URL Dataset (`{len(df):,}` URLs; 80/20 stratified split -> `{len(X_train):,}` train / `{len(X_test):,}` test)",
        "- **Label Mapping**: `1 = Phishing`, `0 = Safe`",
        f"- **Best Benchmark Classifier**: `{best_name}`",
        "",
        "## 1. Benchmark Model Comparison (All 44 DSA String Features)",
        "",
        _df_to_markdown(results_df),
        "",
        f"## 2. Detailed Classification Report (`{best_name}`)",
        "",
        "```text",
        clf_report_text.strip(),
        "```",
        "",
        f"- **Confusion Matrix**: True Negatives (Safe) = `{tn:,}`, False Positives = `{fp:,}`, False Negatives = `{fn:,}`, True Positives (Phishing) = `{tp:,}`",
        "",
        "## 3. Dataset Bias Observation & Generalizable Model",
        "",
        "In the UCI PhiUSIIL dataset, 100% of Safe URLs are root homepages over HTTPS (`path_length = 0`, `num_slashes = 2`, `is_https = 1`) and 99.99% include a `www.` prefix. "
        "To avoid false positives on legitimate deep URLs or apex domains (e.g., `https://docs.example.org/guide`), we also trained and evaluated a **17-feature `www.`-normalized Domain-Lexical + Attack-Signal model** excluding those collection artifacts.",
        "",
        _df_to_markdown(rob_results_df),
        "",
        "## 4. Real-World URL Generalization Check",
        "",
        _df_to_markdown(probe_df),
        "",
        "## 5. Generated Visualizations",
        "",
        "- `reports/figures/feature_comparison.png`",
        "- `reports/figures/domain_age_comparison.png`",
        "- `reports/figures/model_evaluation.png`",
        "- `reports/figures/feature_importance.png`",
    ]
    report_path = REPORTS_DIR / "accuracy_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved accuracy report to {report_path}")


if __name__ == "__main__":
    main()
