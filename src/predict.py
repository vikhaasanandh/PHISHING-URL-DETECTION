"""CLI and programmatic predictor for Phishing URL Detection."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from src.domain_age import DomainAgeInfo, lookup_domain_age
from src.feature_extractor import extract_url_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ROBUST_MODEL_PATH = MODELS_DIR / "phishing_detector_robust.joblib"
BENCHMARK_MODEL_PATH = MODELS_DIR / "phishing_detector.joblib"


@dataclass
class PredictionResult:
    url: str
    verdict: Literal["SAFE", "PHISHING"]
    phishing_probability: float
    safe_probability: float
    model_mode: str
    model_name: str
    risk_reasons: list[str]
    key_features: dict[str, int | float]
    domain_age: dict | None

    def to_dict(self) -> dict:
        return asdict(self)


def _collect_risk_reasons(features: dict[str, int | float], age_info: DomainAgeInfo | None) -> list[str]:
    reasons: list[str] = []
    if features["has_ip_address"]:
        reasons.append("Raw IP address used instead of a domain name")
    if features["has_at_symbol"]:
        reasons.append("Contains '@' symbol (potential URL credential/redirect obfuscation)")
    if features["has_double_slash_redirect"]:
        reasons.append("Contains '//' after scheme (potential open-redirect pattern)")
    if features["has_obfuscated_percent"]:
        reasons.append("Contains percent-encoded characters (%XX)")
    if features["is_punycode"]:
        reasons.append("Uses punycode ('xn--') internationalized domain")
    if features["is_suspicious_tld"]:
        reasons.append("Uses a high-risk / commonly abused TLD")
    if features["is_shortener"]:
        reasons.append("Uses a URL shortening service hiding destination")
    if features["brand_in_subdomain"]:
        reasons.append("Known brand keyword appears in subdomain/path outside registered domain")
    if features["domain_suspicious_keywords"] > 0:
        reasons.append(f"Hostname contains {int(features['domain_suspicious_keywords'])} phishing-related keyword(s)")
    elif features["suspicious_keyword_count"] >= 2:
        reasons.append(f"URL path/query contains {int(features['suspicious_keyword_count'])} sensitive/auth keyword(s)")
    if features["non_www_subdomains"] >= 2:
        reasons.append(f"Deep subdomain nesting ({int(features['non_www_subdomains'])} non-www subdomains)")
    if features["domain_hyphens"] >= 2:
        reasons.append(f"Multiple hyphens in hostname ({int(features['domain_hyphens'])})")
    if not features["is_https"]:
        reasons.append("Not using HTTPS")

    if age_info is not None:
        if age_info.status == "ok" and age_info.domain_age_days is not None:
            if age_info.domain_age_days < 180:
                reasons.append(f"Newly registered domain ({age_info.domain_age_days} days old)")
        elif age_info.status == "not_found":
            reasons.append("WHOIS creation date unavailable")
    return reasons


def load_bundle(mode: Literal["robust", "benchmark"] = "robust") -> dict:
    path = ROBUST_MODEL_PATH if mode == "robust" else BENCHMARK_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train_classifier` first."
        )
    return joblib.load(path)


def predict_url(
    raw_url: str,
    mode: Literal["robust", "benchmark"] = "robust",
    check_whois: bool = True,
    bundle: dict | None = None,
) -> PredictionResult:
    """Classify a single URL as SAFE or PHISHING with feature & domain-age details."""
    model_bundle = bundle if bundle is not None else load_bundle(mode)
    model = model_bundle["model"]
    feature_names = list(model_bundle["feature_names"])

    feats = extract_url_features(raw_url).to_dict()
    X = pd.DataFrame([feats])[feature_names]
    probs = model.predict_proba(X)[0]
    safe_prob = float(probs[0])
    phish_prob = float(probs[1])

    age_info = lookup_domain_age(raw_url) if check_whois else None

    # Incorporate WHOIS domain age signals in robust mode
    effective_phish_prob = phish_prob
    has_domain_attack_signals = any([
        feats["has_ip_address"],
        feats["has_at_symbol"],
        feats["has_double_slash_redirect"],
        feats["has_obfuscated_percent"],
        feats["is_punycode"],
        feats["is_suspicious_tld"],
        feats["is_shortener"],
        feats["brand_in_subdomain"],
        feats["domain_suspicious_keywords"] > 0,
    ])
    if mode == "robust" and age_info is not None and age_info.status == "ok" and age_info.domain_age_days is not None:
        if age_info.domain_age_days < 90:
            effective_phish_prob = min(0.9999, max(phish_prob, phish_prob + 0.25))
        elif age_info.domain_age_days >= 3650 and not has_domain_attack_signals:
            effective_phish_prob = max(0.0001, phish_prob * 0.25)
        elif age_info.domain_age_days >= 1825 and not has_domain_attack_signals:
            effective_phish_prob = max(0.0001, phish_prob * 0.45)
        safe_prob = round(1.0 - effective_phish_prob, 6)

    verdict: Literal["SAFE", "PHISHING"] = "PHISHING" if effective_phish_prob >= 0.5 else "SAFE"
    reasons = _collect_risk_reasons(feats, age_info)

    key_features = {
        "url_length": feats["url_length"],
        "effective_domain_length": feats["effective_domain_length"],
        "num_special_chars": feats["num_special_chars"],
        "has_ip_address": feats["has_ip_address"],
        "non_www_subdomains": feats["non_www_subdomains"],
        "is_suspicious_tld": feats["is_suspicious_tld"],
        "is_https": feats["is_https"],
        "url_entropy": feats["url_entropy"],
        "suspicious_keyword_count": feats["suspicious_keyword_count"],
    }

    return PredictionResult(
        url=raw_url,
        verdict=verdict,
        phishing_probability=round(effective_phish_prob, 4),
        safe_probability=round(safe_prob, 4),
        model_mode=mode,
        model_name=str(model_bundle["model_name"]),
        risk_reasons=reasons,
        key_features=key_features,
        domain_age=age_info.to_dict() if age_info is not None else None,
    )


def _format_result(res: PredictionResult) -> str:
    lines = [
        f"URL: {res.url}",
        f"  Verdict     : {res.verdict} (Phishing prob: {res.phishing_probability:.2%}, Safe prob: {res.safe_probability:.2%})",
        f"  Classifier  : {res.model_name} [{res.model_mode} mode]",
        f"  Key Signals : length={res.key_features['url_length']}, "
        f"special_chars={res.key_features['num_special_chars']}, "
        f"ip_in_url={bool(res.key_features['has_ip_address'])}, "
        f"entropy={res.key_features['url_entropy']:.2f}, "
        f"keywords={res.key_features['suspicious_keyword_count']}",
    ]
    if res.domain_age is not None:
        da = res.domain_age
        if da["status"] == "ok":
            lines.append(
                f"  Domain Age  : {da['domain_age_days']} days "
                f"(created {da['creation_date']}, domain={da['domain']})"
            )
        else:
            lines.append(f"  Domain Age  : unavailable ({da['status']}, host={da['domain']})")
    if res.risk_reasons:
        lines.append("  Risk Notes  : " + "; ".join(res.risk_reasons))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify URLs as SAFE or PHISHING.")
    parser.add_argument("urls", nargs="*", help="One or more URLs to classify.")
    parser.add_argument(
        "--mode",
        choices=["robust", "benchmark"],
        default="robust",
        help="Model mode: 'robust' (domain-generalizable, default) or 'benchmark' (43-feature UCI model).",
    )
    parser.add_argument("--no-whois", action="store_true", help="Skip live WHOIS domain age lookup.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of formatted text.")
    args = parser.parse_args()

    bundle = load_bundle(args.mode)

    if args.urls:
        results = [
            predict_url(u, mode=args.mode, check_whois=not args.no_whois, bundle=bundle)
            for u in args.urls
        ]
        if args.json:
            print(json.dumps([r.to_dict() for r in results], indent=2))
        else:
            for r in results:
                print(_format_result(r))
                print()
        return

    print("Phishing URL Detector (Interactive Mode). Enter a URL or 'quit' to exit.")
    while True:
        try:
            url = input("\nEnter URL> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not url or url.lower() in {"q", "quit", "exit"}:
            break
        res = predict_url(url, mode=args.mode, check_whois=not args.no_whois, bundle=bundle)
        print(_format_result(res))


if __name__ == "__main__":
    main()
