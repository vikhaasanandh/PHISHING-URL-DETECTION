"""DSA I (Strings) URL Feature Extractor for Phishing Detection.

Extracts lexical, structural, character-distribution, IP-detection, and
keyword-matching features purely from a raw URL string.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable
from urllib.parse import urlparse


# Common suspicious/free TLDs frequently abused in phishing campaigns
SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online", "site",
    "website", "space", "icu", "vip", "work", "click", "link", "bid",
    "stream", "download", "loan", "win", "racing", "review", "party",
    "trade", "date", "faith", "ru", "su", "pw", "cc", "ws", "buzz",
})

# Known URL shortener domains
SHORTENER_DOMAINS = frozenset({
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "mcaf.ee", "su.pr", "tiny.cc", "rb.gy", "cutt.ly",
    "shorturl.at", "rebrand.ly", "lnkd.in", "soo.gd",
})

# High-signal phishing tokens searched via string scanning
SUSPICIOUS_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "verification", "update",
    "secure", "security", "account", "banking", "bank", "confirm",
    "password", "credential", "wallet", "crypto", "paypal", "appleid",
    "microsoft", "amazon", "netflix", "support", "suspend", "locked",
    "alert", "webscr", "cmd", "auth", "oauth", "recover", "unlock",
)

BRAND_KEYWORDS = (
    "paypal", "google", "microsoft", "apple", "amazon", "netflix",
    "facebook", "instagram", "whatsapp", "chase", "wellsfargo", "citibank",
    "bankofamerica", "binance", "coinbase", "dropbox", "adobe", "linkedin",
)

HEX_IP_RE = re.compile(r"^(?:0x[0-9a-fA-F]{1,2}\.){3}0x[0-9a-fA-F]{1,2}$")
INT_IP_RE = re.compile(r"^\d{8,10}$")
PERCENT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")


@dataclass(frozen=True)
class URLFeatures:
    """Structured representation of lexical features extracted from a URL string."""

    url_length: int
    domain_length: int
    path_length: int
    query_length: int
    longest_token_length: int
    num_dots: int
    num_hyphens: int
    num_underscores: int
    num_slashes: int
    num_question_marks: int
    num_equals: int
    num_ampersands: int
    num_at_symbols: int
    num_percent: int
    num_digits: int
    num_letters: int
    num_special_chars: int
    special_char_ratio: float
    digit_ratio: float
    letter_ratio: float
    has_ip_address: int
    has_port: int
    num_subdomains: int
    tld_length: int
    is_suspicious_tld: int
    is_punycode: int
    is_shortener: int
    is_https: int
    has_at_symbol: int
    has_double_slash_redirect: int
    has_obfuscated_percent: int
    url_entropy: float
    domain_entropy: float
    char_continuation_rate: float
    suspicious_keyword_count: int
    brand_in_subdomain: int
    domain_digits: int
    domain_hyphens: int
    domain_digit_ratio: float
    domain_suspicious_keywords: int
    effective_domain_length: int
    non_www_subdomains: int
    has_deep_subdomains: int
    effective_domain_entropy: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


FEATURE_NAMES: tuple[str, ...] = tuple(URLFeatures.__dataclass_fields__.keys())


def shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy H(X) in bits."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 6)


def max_char_continuation_rate(text: str) -> float:
    """Compute max consecutive run ratio among letters, digits, or symbols."""
    if not text:
        return 0.0
    max_alpha = max_digit = max_sym = 0
    cur_alpha = cur_digit = cur_sym = 0
    for ch in text:
        if ch.isalpha():
            cur_alpha += 1
            cur_digit = cur_sym = 0
            if cur_alpha > max_alpha:
                max_alpha = cur_alpha
        elif ch.isdigit():
            cur_digit += 1
            cur_alpha = cur_sym = 0
            if cur_digit > max_digit:
                max_digit = cur_digit
        else:
            cur_sym += 1
            cur_alpha = cur_digit = 0
            if cur_sym > max_sym:
                max_sym = cur_sym
    return round((max_alpha + max_digit + max_sym) / len(text), 6)


def _normalize_url(raw_url: str) -> str:
    url = str(raw_url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def _is_ip_host(hostname: str) -> bool:
    """Return True if hostname is an IPv4, IPv6, hex-encoded IP, or integer IP."""
    if not hostname:
        return False
    clean = hostname.strip("[]")
    try:
        ipaddress.ip_address(clean)
        return True
    except ValueError:
        pass
    if HEX_IP_RE.match(clean) or INT_IP_RE.match(clean):
        return True
    return False


def _extract_host_parts(hostname: str, is_ip: bool) -> tuple[str, str, int]:
    """Return (registered_domain_guess, tld, num_subdomains)."""
    if not hostname or is_ip:
        return hostname, "", 0
    labels = [lbl for lbl in hostname.lower().split(".") if lbl]
    if len(labels) <= 1:
        return hostname.lower(), "", 0
    tld = labels[-1]
    # Handle common two-level ccTLDs such as .co.uk, .com.au, .org.in
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in {"co", "com", "org", "net", "edu", "gov", "ac"}:
        reg_domain = ".".join(labels[-3:])
        num_subdomains = max(0, len(labels) - 3)
    else:
        reg_domain = ".".join(labels[-2:])
        num_subdomains = max(0, len(labels) - 2)
    return reg_domain, tld, num_subdomains


def extract_url_features(raw_url: str) -> URLFeatures:
    """Extract 36 lexical & structural string features from a single URL."""
    url = _normalize_url(raw_url)
    parsed = urlparse(url)

    scheme = (parsed.scheme or "").lower()
    netloc = parsed.netloc or ""
    # Strip optional userinfo@ and :port when inspecting host
    host_port = netloc.rsplit("@", 1)[-1]
    has_port = 0
    if host_port.startswith("["):
        # IPv6 literal like [::1]:8080
        end_bracket = host_port.find("]")
        hostname = host_port[: end_bracket + 1] if end_bracket != -1 else host_port
        if end_bracket != -1 and ":" in host_port[end_bracket + 1 :]:
            has_port = 1
    elif ":" in host_port:
        hostname, port_str = host_port.rsplit(":", 1)
        if port_str.isdigit():
            has_port = 1
    else:
        hostname = host_port

    hostname_lower = hostname.lower()
    path = parsed.path or ""
    query = parsed.query or ""

    url_length = len(url)
    domain_length = len(hostname_lower)
    path_length = len(path)
    query_length = len(query)

    tokens = [tok for tok in TOKEN_SPLIT_RE.split(url) if tok]
    longest_token_length = max((len(t) for t in tokens), default=0)

    # Single-pass O(n) character frequency scan (DSA string traversal)
    num_dots = num_hyphens = num_underscores = num_slashes = 0
    num_qmarks = num_equals = num_ampersands = num_at = num_percent = 0
    num_digits = num_letters = num_special = 0

    for ch in url:
        if ch.isalpha():
            num_letters += 1
        elif ch.isdigit():
            num_digits += 1
        else:
            num_special += 1
            if ch == ".":
                num_dots += 1
            elif ch == "-":
                num_hyphens += 1
            elif ch == "_":
                num_underscores += 1
            elif ch == "/":
                num_slashes += 1
            elif ch == "?":
                num_qmarks += 1
            elif ch == "=":
                num_equals += 1
            elif ch == "&":
                num_ampersands += 1
            elif ch == "@":
                num_at += 1
            elif ch == "%":
                num_percent += 1

    safe_len = max(url_length, 1)
    special_char_ratio = round(num_special / safe_len, 6)
    digit_ratio = round(num_digits / safe_len, 6)
    letter_ratio = round(num_letters / safe_len, 6)

    is_ip = _is_ip_host(hostname_lower)
    reg_domain, tld, num_subdomains = _extract_host_parts(hostname_lower, is_ip)

    is_suspicious_tld = int(tld in SUSPICIOUS_TLDS)
    is_punycode = int("xn--" in hostname_lower)
    is_shortener = int(reg_domain in SHORTENER_DOMAINS or hostname_lower in SHORTENER_DOMAINS)
    is_https = int(scheme == "https")
    has_at_symbol = int("@" in url)

    # Double slash appearing after protocol (e.g. http://evil.com//https://bank.com)
    scheme_sep = url.find("://")
    after_scheme = url[scheme_sep + 3 :] if scheme_sep != -1 else url
    has_double_slash_redirect = int("//" in after_scheme)
    has_obfuscated_percent = int(bool(PERCENT_ENCODED_RE.search(url)))

    url_lower = url.lower()
    suspicious_keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)

    domain_digits = sum(1 for ch in hostname_lower if ch.isdigit())
    domain_hyphens = hostname_lower.count("-")
    domain_digit_ratio = round(domain_digits / max(domain_length, 1), 6)
    domain_suspicious_keywords = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in hostname_lower)

    eff_host = hostname_lower.removeprefix("www.")
    _, _, non_www_subdomains = _extract_host_parts(eff_host, is_ip)
    has_deep_subdomains = int(non_www_subdomains >= 2)
    effective_domain_length = len(eff_host)
    effective_domain_entropy = shannon_entropy(eff_host)

    # Check if a known brand appears in subdomain/path while not being the registered domain
    subdomain_and_path = f"{hostname_lower.removesuffix(reg_domain)} {path.lower()}"
    reg_base = reg_domain.split(".")[0] if reg_domain else ""
    brand_in_subdomain = int(
        any(brand in subdomain_and_path and brand not in reg_base for brand in BRAND_KEYWORDS)
    )

    return URLFeatures(
        url_length=url_length,
        domain_length=domain_length,
        path_length=path_length,
        query_length=query_length,
        longest_token_length=longest_token_length,
        num_dots=num_dots,
        num_hyphens=num_hyphens,
        num_underscores=num_underscores,
        num_slashes=num_slashes,
        num_question_marks=num_qmarks,
        num_equals=num_equals,
        num_ampersands=num_ampersands,
        num_at_symbols=num_at,
        num_percent=num_percent,
        num_digits=num_digits,
        num_letters=num_letters,
        num_special_chars=num_special,
        special_char_ratio=special_char_ratio,
        digit_ratio=digit_ratio,
        letter_ratio=letter_ratio,
        has_ip_address=int(is_ip),
        has_port=has_port,
        num_subdomains=num_subdomains,
        tld_length=len(tld),
        is_suspicious_tld=is_suspicious_tld,
        is_punycode=is_punycode,
        is_shortener=is_shortener,
        is_https=is_https,
        has_at_symbol=has_at_symbol,
        has_double_slash_redirect=has_double_slash_redirect,
        has_obfuscated_percent=has_obfuscated_percent,
        url_entropy=shannon_entropy(url),
        domain_entropy=shannon_entropy(hostname_lower),
        char_continuation_rate=max_char_continuation_rate(url),
        suspicious_keyword_count=suspicious_keyword_count,
        brand_in_subdomain=brand_in_subdomain,
        domain_digits=domain_digits,
        domain_hyphens=domain_hyphens,
        domain_digit_ratio=domain_digit_ratio,
        domain_suspicious_keywords=domain_suspicious_keywords,
        effective_domain_length=effective_domain_length,
        non_www_subdomains=non_www_subdomains,
        has_deep_subdomains=has_deep_subdomains,
        effective_domain_entropy=effective_domain_entropy,
    )


def extract_features_batch(urls: Iterable[str]) -> list[dict[str, int | float]]:
    """Extract feature dictionaries for an iterable of URL strings."""
    return [extract_url_features(u).to_dict() for u in urls]
