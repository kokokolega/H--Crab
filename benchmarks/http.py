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
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

RETRY_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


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
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "ignore")[:300]
            if err.code in RETRY_CODES and attempt < retries:
                wait = _retry_after(err) or min(60.0, 2.0 ** attempt)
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


__all__ = ["post_json", "RETRY_CODES"]
