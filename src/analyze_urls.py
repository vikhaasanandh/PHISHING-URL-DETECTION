"""Comparative analysis of Phishing vs Safe URLs using DSA string features and WHOIS domain age."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.domain_age import extract_registered_domain, lookup_domain_age
from src.feature_extractor import FEATURE_NAMES, extract_features_batch
from src.fetch_dataset import DATASET_PATH, fetch_and_save


DATA_DIR = PROJECT_ROOT / "data"
EXTRACTED_PATH = DATA_DIR / "extracted_features.csv"
DOMAIN_AGE_SAMPLE_PATH = DATA_DIR / "domain_age_sample.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def build_or_load_feature_dataset(force: bool = False) -> pd.DataFrame:
    """Extract DSA string features for all URLs in the UCI dataset and cache to CSV."""
    if EXTRACTED_PATH.exists() and not force:
        print(f"Loading cached extracted features from {EXTRACTED_PATH}")
        return pd.read_csv(EXTRACTED_PATH)

    raw_df = fetch_and_save(DATASET_PATH)
    # In UCI PhiUSIIL: label==0 is Phishing, label==1 is Legitimate (Safe).
    # Normalize to is_phishing: 1 = Phishing, 0 = Safe.
    t0 = time.perf_counter()
    print(f"Extracting {len(FEATURE_NAMES)} string features from {len(raw_df):,} URLs...")
    records = extract_features_batch(raw_df["URL"].astype(str).tolist())
    feat_df = pd.DataFrame.from_records(records)
    feat_df["url"] = raw_df["URL"].astype(str).values
    feat_df["is_phishing"] = (raw_df["label"].values == 0).astype(int)
    elapsed = time.perf_counter() - t0
    print(f"Extracted features in {elapsed:.2f}s ({len(feat_df)/elapsed:,.0f} URLs/sec)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(EXTRACTED_PATH, index=False)
    print(f"Saved extracted feature dataset to {EXTRACTED_PATH}")
    return feat_df


def compute_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Phishing vs Safe summary statistics for key features."""
    key_features = [
        "url_length",
        "domain_length",
        "path_length",
        "query_length",
        "longest_token_length",
        "num_special_chars",
        "special_char_ratio",
        "num_dots",
        "num_hyphens",
        "num_slashes",
        "num_question_marks",
        "num_equals",
        "num_at_symbols",
        "num_digits",
        "digit_ratio",
        "has_ip_address",
        "num_subdomains",
        "is_suspicious_tld",
        "is_shortener",
        "is_https",
        "has_at_symbol",
        "has_double_slash_redirect",
        "has_obfuscated_percent",
        "url_entropy",
        "domain_entropy",
        "suspicious_keyword_count",
        "brand_in_subdomain",
    ]
    phish = df[df["is_phishing"] == 1]
    safe = df[df["is_phishing"] == 0]

    rows = []
    for col in key_features:
        rows.append({
            "feature": col,
            "phishing_mean": round(float(phish[col].mean()), 4),
            "safe_mean": round(float(safe[col].mean()), 4),
            "phishing_median": round(float(phish[col].median()), 4),
            "safe_median": round(float(safe[col].median()), 4),
            "phishing_p90": round(float(phish[col].quantile(0.90)), 4),
            "safe_p90": round(float(safe[col].quantile(0.90)), 4),
            "phishing_max": round(float(phish[col].max()), 4),
            "safe_max": round(float(safe[col].max()), 4),
        })
    return pd.DataFrame(rows)


def run_domain_age_sample_study(
    df: pd.DataFrame,
    sample_per_class: int = 25,
    seed: int = 42,
    force: bool = False,
) -> pd.DataFrame:
    """Sample unique domains from Phishing & Safe URLs and query WHOIS domain age."""
    if DOMAIN_AGE_SAMPLE_PATH.exists() and not force:
        print(f"Loading cached domain age sample from {DOMAIN_AGE_SAMPLE_PATH}")
        return pd.read_csv(DOMAIN_AGE_SAMPLE_PATH)

    work = df[["url", "is_phishing", "has_ip_address"]].copy()
    work["reg_domain"] = work["url"].map(lambda u: extract_registered_domain(u)[0])
    work = work[(work["has_ip_address"] == 0) & (work["reg_domain"] != "")]

    phish_domains = (
        work[work["is_phishing"] == 1]
        .drop_duplicates("reg_domain")
        .sample(n=sample_per_class, random_state=seed)
    )
    safe_domains = (
        work[work["is_phishing"] == 0]
        .drop_duplicates("reg_domain")
        .sample(n=sample_per_class, random_state=seed)
    )
    sample_df = pd.concat([phish_domains, safe_domains], ignore_index=True)

    print(f"Querying WHOIS domain age for {len(sample_df)} sampled domains ({sample_per_class} phishing, {sample_per_class} safe)...")
    results: list[dict] = []

    def _task(row: tuple) -> dict:
        url, is_phish, _, reg_domain = row
        info = lookup_domain_age(url, timeout_seconds=5.0, use_cache=True)
        return {
            "url": url,
            "domain": reg_domain,
            "is_phishing": int(is_phish),
            "class_label": "Phishing" if is_phish == 1 else "Safe",
            "creation_date": info.creation_date,
            "domain_age_days": info.domain_age_days,
            "is_newly_registered": info.is_newly_registered,
            "registrar": info.registrar,
            "whois_status": info.status,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_task, row) for row in sample_df.itertuples(index=False, name=None)]
        for fut in as_completed(futures):
            results.append(fut.result())

    age_df = pd.DataFrame(results)
    age_df.to_csv(DOMAIN_AGE_SAMPLE_PATH, index=False)
    print(f"Saved WHOIS domain age sample to {DOMAIN_AGE_SAMPLE_PATH}")
    return age_df


def plot_feature_comparisons(df: pd.DataFrame, age_df: pd.DataFrame | None = None) -> None:
    """Create comparison plots for Phishing vs Safe URL features."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plot_df = df.copy()
    plot_df["Class"] = np.where(plot_df["is_phishing"] == 1, "Phishing", "Safe")
    palette = {"Safe": "#2ca02c", "Phishing": "#d62728"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. URL Length distribution (clipped at 99th percentile for readability)
    clip_len = int(plot_df["url_length"].quantile(0.99))
    sns.kdeplot(
        data=plot_df[plot_df["url_length"] <= clip_len],
        x="url_length",
        hue="Class",
        palette=palette,
        fill=True,
        common_norm=False,
        alpha=0.35,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("URL Length Distribution (<= 99th pct)")
    axes[0, 0].set_xlabel("URL Length (characters)")

    # 2. Special characters count
    clip_sp = int(plot_df["num_special_chars"].quantile(0.99))
    sns.boxplot(
        data=plot_df[plot_df["num_special_chars"] <= clip_sp],
        x="Class",
        y="num_special_chars",
        hue="Class",
        palette=palette,
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Special Characters in URL")
    axes[0, 1].set_ylabel("Number of Special Characters")

    # 3. Binary risk signal prevalence (%)
    binary_cols = [
        ("has_ip_address", "IP in URL"),
        ("is_suspicious_tld", "Suspicious TLD"),
        ("has_at_symbol", "'@' Symbol"),
        ("has_obfuscated_percent", "Percent-Encoded"),
        ("brand_in_subdomain", "Brand Spoof Token"),
    ]
    prevalence_rows = []
    for col, label in binary_cols:
        for cls_val, cls_name in [(0, "Safe"), (1, "Phishing")]:
            pct = 100.0 * plot_df.loc[plot_df["is_phishing"] == cls_val, col].mean()
            prevalence_rows.append({"Signal": label, "Class": cls_name, "Prevalence (%)": pct})
    prev_df = pd.DataFrame(prevalence_rows)
    sns.barplot(data=prev_df, x="Signal", y="Prevalence (%)", hue="Class", palette=palette, ax=axes[1, 0])
    axes[1, 0].set_title("Prevalence of Lexical Risk Indicators (%)")
    axes[1, 0].tick_params(axis="x", rotation=20)

    # 4. URL Shannon Entropy
    sns.kdeplot(
        data=plot_df,
        x="url_entropy",
        hue="Class",
        palette=palette,
        fill=True,
        common_norm=False,
        alpha=0.35,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("URL Shannon Entropy Distribution")
    axes[1, 1].set_xlabel("Entropy (bits/char)")

    fig.suptitle("Phishing vs Safe URLs: Lexical & Structural Feature Comparison (n = 235,795)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_comparison.png", dpi=150)
    plt.close(fig)

    if age_df is not None and not age_df.empty:
        valid_age = age_df.dropna(subset=["domain_age_days"]).copy()
        if not valid_age.empty:
            fig2, ax2 = plt.subplots(figsize=(7.5, 5))
            valid_age["domain_age_years"] = valid_age["domain_age_days"] / 365.25
            sns.boxplot(
                data=valid_age,
                x="class_label",
                y="domain_age_years",
                hue="class_label",
                palette=palette,
                legend=False,
                ax=ax2,
            )
            sns.stripplot(
                data=valid_age,
                x="class_label",
                y="domain_age_years",
                color="#222222",
                alpha=0.65,
                size=5,
                ax=ax2,
            )
            ax2.set_title(f"WHOIS Domain Age Comparison (n = {len(valid_age)} resolved domains)")
            ax2.set_xlabel("URL Class")
            ax2.set_ylabel("Domain Age (Years)")
            fig2.tight_layout()
            fig2.savefig(FIGURES_DIR / "domain_age_comparison.png", dpi=150)
            plt.close(fig2)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def write_analysis_report(df: pd.DataFrame, comp_df: pd.DataFrame, age_df: pd.DataFrame | None) -> None:
    """Write a markdown summary report comparing Phishing and Safe URLs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(df)
    n_phish = int((df["is_phishing"] == 1).sum())
    n_safe = int((df["is_phishing"] == 0).sum())

    lines = [
        "# Phishing vs Safe URL Feature Analysis Report",
        "",
        f"- **Dataset**: UCI PhiUSIIL Phishing URL Dataset (`{total:,}` URLs total: `{n_phish:,}` Phishing, `{n_safe:,}` Safe)",
        "- **Feature Extraction**: 44 custom DSA string-processing features extracted directly from raw URL strings.",
        "",
        "## 1. Core Feature Comparison (Length, Special Characters, IP in URL, Entropy)",
        "",
        _df_to_markdown(comp_df),
        "",
    ]

    if age_df is not None and not age_df.empty:
        valid = age_df.dropna(subset=["domain_age_days"])
        lines.extend([
            "## 2. WHOIS Domain Age Comparison (Stratified Sample)",
            "",
            f"- Sampled domains queried: `{len(age_df)}` | Successfully resolved creation dates: `{len(valid)}`",
        ])
        if not valid.empty:
            summary = (
                valid.groupby("class_label")["domain_age_days"]
                .agg(["count", "mean", "median", "min", "max"])
                .round(1)
                .reset_index()
            )
            lines.append("")
            lines.append(_df_to_markdown(summary))
            newly = valid.groupby("class_label")["is_newly_registered"].apply(
                lambda s: round(100.0 * s.astype(bool).mean(), 1)
            )
            lines.append("")
            lines.append("Newly registered (< 180 days) share (%):")
            for cls_name, pct in newly.items():
                lines.append(f"- **{cls_name}**: `{pct}%`")

    lines.extend([
        "",
        "## 3. Key Cyber-Security Takeaways",
        "",
        "- **URL Length**: Phishing URLs are substantially longer on average than Safe URLs, driven by long paths, query parameters, and obfuscated subdomains.",
        "- **Special Characters**: Phishing URLs contain significantly more special characters (dots, hyphens, `=`, `?`, `%`, `@`) and higher digit ratios.",
        "- **IP in URL**: Raw IP hosts appear exclusively in Phishing URLs in this dataset (never in Safe URLs).",
        "- **Domain Age**: Safe domains tend to be established for many years, whereas phishing domains skew much younger or fail WHOIS resolution due to short-lived/takedown infrastructure.",
    ])

    report_path = REPORTS_DIR / "feature_analysis_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved feature analysis report to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phishing vs Safe URL features.")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract string features.")
    parser.add_argument("--force-whois", action="store_true", help="Re-run WHOIS domain age sample.")
    parser.add_argument("--skip-whois", action="store_true", help="Skip live WHOIS domain age sample.")
    parser.add_argument("--whois-sample", type=int, default=25, help="Domains per class for WHOIS study.")
    args = parser.parse_args()

    df = build_or_load_feature_dataset(force=args.force_extract)
    comp_df = compute_comparison_table(df)
    print("\n=== Phishing vs Safe URL Feature Comparison ===")
    print(comp_df.to_string(index=False))

    age_df = None
    if not args.skip_whois:
        age_df = run_domain_age_sample_study(df, sample_per_class=args.whois_sample, force=args.force_whois)
        valid = age_df.dropna(subset=["domain_age_days"])
        print(f"\n=== WHOIS Domain Age Study ({len(valid)}/{len(age_df)} resolved) ===")
        if not valid.empty:
            print(valid.groupby("class_label")["domain_age_days"].agg(["count", "mean", "median", "min", "max"]).round(1))

    plot_feature_comparisons(df, age_df)
    write_analysis_report(df, comp_df, age_df)


if __name__ == "__main__":
    main()
