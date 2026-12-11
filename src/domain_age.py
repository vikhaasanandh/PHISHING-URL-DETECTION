"""WHOIS Domain Age Analyzer with local JSON caching and timeout protection."""

from __future__ import annotations

import json
import socket
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Optional
from urllib.parse import urlparse

import whois

from src.feature_extractor import _extract_host_parts, _is_ip_host, _normalize_url


CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "whois_cache.json"
_CACHE_LOCK = threading.Lock()


@dataclass
class DomainAgeInfo:
    domain: str
    creation_date: Optional[str]
    expiration_date: Optional[str]
    domain_age_days: Optional[int]
    is_newly_registered: Optional[bool]
    registrar: Optional[str]
    status: str  # "ok", "ip_address", "not_found", "timeout", "error"

    def to_dict(self) -> dict:
        return asdict(self)


def extract_registered_domain(raw_url: str) -> tuple[str, bool]:
    """Extract the registrable domain (e.g., example.com) and whether host is an IP."""
    parsed = urlparse(_normalize_url(raw_url))
    host_port = (parsed.netloc or "").rsplit("@", 1)[-1]
    if host_port.startswith("["):
        end = host_port.find("]")
        hostname = host_port[: end + 1] if end != -1 else host_port
    else:
        hostname = host_port.rsplit(":", 1)[0]
    hostname = hostname.lower().strip(".")
    is_ip = _is_ip_host(hostname)
    if is_ip:
        return hostname, True
    reg_domain, _, _ = _extract_host_parts(hostname, is_ip=False)
    return reg_domain, False


def _coerce_datetime(value) -> Optional[datetime]:
    """Normalize whois date values (single datetime, list, or ISO string) to UTC datetime."""
    if value is None:
        return None
    if isinstance(value, list):
        candidates = [_coerce_datetime(v) for v in value]
        candidates = [c for c in candidates if c is not None]
        return min(candidates) if candidates else None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ"):
            try:
                return datetime.strptime(value.strip(), fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _load_cache(cache_path: Path = CACHE_PATH) -> dict[str, dict]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict[str, dict], cache_path: Path = CACHE_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _query_whois_sync(domain: str, socket_timeout: float = 5.0) -> DomainAgeInfo:
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(socket_timeout)
    try:
        record = whois.whois(domain)
        created = _coerce_datetime(getattr(record, "creation_date", None))
        expires = _coerce_datetime(getattr(record, "expiration_date", None))
        registrar_raw = getattr(record, "registrar", None)
        if isinstance(registrar_raw, list):
            registrar = str(registrar_raw[0]) if registrar_raw else None
        else:
            registrar = str(registrar_raw) if registrar_raw else None

        if created is None:
            return DomainAgeInfo(
                domain=domain,
                creation_date=None,
                expiration_date=expires.isoformat() if expires else None,
                domain_age_days=None,
                is_newly_registered=None,
                registrar=registrar,
                status="not_found",
            )

        now = datetime.now(timezone.utc)
        age_days = max(0, (now - created).days)
        return DomainAgeInfo(
            domain=domain,
            creation_date=created.date().isoformat(),
            expiration_date=expires.date().isoformat() if expires else None,
            domain_age_days=age_days,
            is_newly_registered=(age_days < 180),
            registrar=registrar,
            status="ok",
        )
    except Exception:
        return DomainAgeInfo(
            domain=domain,
            creation_date=None,
            expiration_date=None,
            domain_age_days=None,
            is_newly_registered=None,
            registrar=None,
            status="error",
        )
    finally:
        socket.setdefaulttimeout(old_timeout)


def lookup_domain_age(
    raw_url: str,
    timeout_seconds: float = 6.0,
    use_cache: bool = True,
    cache_path: Path = CACHE_PATH,
) -> DomainAgeInfo:
    """Look up WHOIS creation date and domain age in days for a URL."""
    domain, is_ip = extract_registered_domain(raw_url)
    if is_ip or not domain:
        return DomainAgeInfo(
            domain=domain,
            creation_date=None,
            expiration_date=None,
            domain_age_days=None,
            is_newly_registered=None,
            registrar=None,
            status="ip_address" if is_ip else "error",
        )

    if use_cache:
        with _CACHE_LOCK:
            cache = _load_cache(cache_path)
            if domain in cache:
                return DomainAgeInfo(**cache[domain])

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_query_whois_sync, domain, max(timeout_seconds - 1.0, 2.0))
    try:
        info = future.result(timeout=timeout_seconds)
    except FutureTimeout:
        info = DomainAgeInfo(
            domain=domain,
            creation_date=None,
            expiration_date=None,
            domain_age_days=None,
            is_newly_registered=None,
            registrar=None,
            status="timeout",
        )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if use_cache and info.status in {"ok", "not_found"}:
        with _CACHE_LOCK:
            cache = _load_cache(cache_path)
            cache[domain] = info.to_dict()
            _save_cache(cache, cache_path)

    return info
