"""Tiny JSON POST helper with retry/backoff, shared by the LLM reader and judge.

Providers shed load with 429/5xx (Gemini's "high demand" 503 is common on free
tiers). Without retries one spike aborts a whole run; worse, the judge used to
swallow every network error and silently score the answer *wrong*. Retriable
failures are retried with exponential backoff (honouring ``Retry-After``);
everything else raises ``RuntimeError("<label> HTTP <code>: <detail>")`` so the
runner records a real error instead of a fake verdict.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

RETRY_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


_DELAY = re.compile(r"retry[^0-9]{0,24}?(\d+(?:\.\d+)?)\s*s\b")
_HARD_QUOTA = ("exceeded your current quota", "check your plan and billing", "insufficient_quota",
               "billing details", "daily limit")

_MIN_INTERVAL = 0.0   # seconds between calls (0 = unthrottled)
_NEXT_OK = 0.0


def set_rate_limit(rpm: float) -> None:
    """Global cap on LLM calls per minute (free tiers allow only a handful)."""
    global _MIN_INTERVAL, _NEXT_OK
    _MIN_INTERVAL = 60.0 / float(rpm) if rpm and rpm > 0 else 0.0
    _NEXT_OK = 0.0


def _throttle(sleep: Callable[[float], None]) -> None:
    global _NEXT_OK
    if _MIN_INTERVAL <= 0:
        return
    now = time.monotonic()
    wait = _NEXT_OK - now
    if wait > 0:
        sleep(wait)
    _NEXT_OK = max(now, _NEXT_OK) + _MIN_INTERVAL


def _provider_delay(text: str) -> Optional[float]:
    """Seconds the provider asks us to wait ("retry in 23s" / retryDelay "23s"), if stated."""
    m = _DELAY.search((text or "").lower())
    return float(m.group(1)) if m else None


def _retry_after(err: urllib.error.HTTPError) -> Optional[float]:
    try:
        v = err.headers.get("Retry-After") if err.headers else None
        return min(120.0, float(v)) if v else None
    except (TypeError, ValueError):
        return None


def post_json(url: str, body: Dict[str, Any], headers: Dict[str, str], *, timeout: float,
              label: str = "provider", retries: int = 6, net_retries: int = 2,
              sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    net_failures = 0
    attempt = 0
    while True:
        _throttle(sleep)
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", "ignore")[:4000]  # parse the whole body ...
            detail = raw[:300]                                   # ... but show only a short part
            if err.code == 429:
                delay = _provider_delay(raw)
                if delay is not None and delay > 120:
                    raise RuntimeError(f"{label} HTTP 429 (provider asks to wait {delay:.0f}s, "
                                       f"not retrying): {detail}") from err
                if delay is None and any(k in raw.lower() for k in _HARD_QUOTA):
                    raise RuntimeError(f"{label} HTTP 429 (quota exhausted, not retrying): {detail}") from err
            else:
                delay = None
            if err.code in RETRY_CODES and attempt < retries:
                wait = (delay if err.code == 429 and delay is not None else _retry_after(err)
                        or min(60.0, 2.0 ** attempt))
                wait += random.uniform(0.0, 0.5)
                attempt += 1
                print(f"  [retry] {label} HTTP {err.code}; attempt {attempt}/{retries}, waiting {wait:.1f}s",
                      file=sys.stderr, flush=True)
                sleep(wait)
                continue
            raise RuntimeError(f"{label} HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            if net_failures < net_retries:
                net_failures += 1
                sleep(min(10.0, 2.0 ** net_failures))
                continue
            raise RuntimeError(f"{label} network error: {err}") from err
        except ValueError as err:
            raise RuntimeError(f"{label} returned invalid JSON: {err}") from err


__all__ = ["post_json", "set_rate_limit", "RETRY_CODES"]
