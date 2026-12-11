"""Unit and integration tests for Phishing URL Detection."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.domain_age import _coerce_datetime, extract_registered_domain
from src.feature_extractor import FEATURE_NAMES, extract_url_features, shannon_entropy
from src.predict import load_bundle, predict_url
from src.web_app import create_app


def test_feature_extractor_safe_url():
    feats = extract_url_features("https://www.google.com")
    assert feats.is_https == 1
    assert feats.has_ip_address == 0
    assert feats.has_at_symbol == 0
    assert feats.non_www_subdomains == 0
    assert feats.effective_domain_length == len("google.com")
    assert feats.domain_digits == 0
    assert feats.suspicious_keyword_count == 0
    assert len(feats.to_dict()) == len(FEATURE_NAMES)


def test_feature_extractor_phishing_signals():
    url = "http://192.168.1.50:8080/paypal//verify@evil.tk/login?id=123%20abc"
    feats = extract_url_features(url)
    assert feats.is_https == 0
    assert feats.has_ip_address == 1
    assert feats.has_port == 1
    assert feats.has_at_symbol == 1
    assert feats.has_double_slash_redirect == 1
    assert feats.has_obfuscated_percent == 1
    assert feats.suspicious_keyword_count >= 2
    assert feats.num_digits >= 10
    assert feats.num_question_marks == 1
    assert feats.num_equals == 1


def test_feature_extractor_ip_variants_and_punycode():
    assert extract_url_features("http://[2001:db8::1]/login").has_ip_address == 1
    assert extract_url_features("http://0x7f.0x0.0x0.0x1/test").has_ip_address == 1
    assert extract_url_features("https://xn--pypal-4ve.com/signin").is_punycode == 1
    assert extract_url_features("https://bit.ly/3abc").is_shortener == 1


def test_brand_in_subdomain_detection():
    spoofed = extract_url_features("https://paypal.account-update.evil.xyz/login")
    legit = extract_url_features("https://www.paypal.com/signin")
    assert spoofed.brand_in_subdomain == 1
    assert spoofed.is_suspicious_tld == 1
    assert legit.brand_in_subdomain == 0


def test_shannon_entropy_bounds():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)


def test_domain_age_helpers():
    reg, is_ip = extract_registered_domain("https://sub.mail.bbc.co.uk/news")
    assert reg == "bbc.co.uk"
    assert is_ip is False

    ip_host, is_ip2 = extract_registered_domain("http://10.0.0.1:8000/admin")
    assert ip_host == "10.0.0.1"
    assert is_ip2 is True

    dt = _coerce_datetime([datetime(2020, 5, 1), datetime(2015, 1, 10, tzinfo=timezone.utc)])
    assert dt == datetime(2015, 1, 10, tzinfo=timezone.utc)


def test_trained_classifier_end_to_end():
    bundle = load_bundle("robust")

    safe_res = predict_url(
        "https://github.com/scikit-learn/scikit-learn",
        mode="robust",
        check_whois=False,
        bundle=bundle,
    )
    assert safe_res.verdict == "SAFE"
    assert safe_res.phishing_probability < 0.5

    subdomain_safe_res = predict_url(
        "https://portal.example.edu.in/erp/StudentLoginAction.do?method=returnHomePage",
        mode="robust",
        check_whois=False,
        bundle=bundle,
    )
    assert subdomain_safe_res.verdict == "SAFE"
    assert subdomain_safe_res.phishing_probability < 0.5

    phish_res = predict_url(
        "https://paypal-verify-account.secure-login-update.xyz/webscr?cmd=login",
        mode="robust",
        check_whois=False,
        bundle=bundle,
    )
    assert phish_res.verdict == "PHISHING"
    assert phish_res.phishing_probability > 0.8
    assert len(phish_res.risk_reasons) >= 2


def test_web_app_endpoints():
    app = create_app()
    client = app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"Phishing URL Detection System" in home.data
    assert b"Vicky" in home.data

    summary = client.get("/api/summary")
    assert summary.status_code == 200
    sdata = summary.get_json()
    assert sdata["dataset"]["total_urls"] == 235795
    assert len(sdata["benchmark_models"]) == 4

    pred_safe = client.post(
        "/api/predict",
        json={
            "url": "https://portal.example.edu.in/erp/StudentLoginAction.do?method=returnHomePage",
            "mode": "robust",
            "check_whois": False,
        },
    )
    assert pred_safe.status_code == 200
    assert pred_safe.get_json()["verdict"] == "SAFE"

    pred_phish = client.post(
        "/api/predict",
        json={
            "url": "http://192.168.1.10/paypal/login.php",
            "mode": "robust",
            "check_whois": False,
        },
    )
    assert pred_phish.status_code == 200
    assert pred_phish.get_json()["verdict"] == "PHISHING"

    batch = client.post(
        "/api/predict-batch",
        json={
            "urls": [
                "https://github.com/scikit-learn/scikit-learn",
                "https://paypal-verify-account.secure-login-update.xyz/webscr?cmd=login",
            ],
            "mode": "robust",
            "check_whois": False,
        },
    )
    assert batch.status_code == 200
    bdata = batch.get_json()
    assert bdata["count"] == 2
    assert bdata["results"][0]["verdict"] == "SAFE"
    assert bdata["results"][1]["verdict"] == "PHISHING"

    fig = client.get("/figures/model_evaluation.png")
    assert fig.status_code == 200
    fig.close()
