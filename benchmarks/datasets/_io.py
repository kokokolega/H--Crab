"""Shared dataset IO helpers: cached downloads + timestamp parsing.

Deliberately stdlib-only (``urllib`` + ``json``): the benchmark suite must run
on a bare Python install with no extra wheels, exactly like the engine itself.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "data" / "raw"

USER_AGENT = "neural-hcrab-bench/1.0 (+local)"


class DatasetUnavailable(RuntimeError):
    """Raised when a dataset is neither cached locally nor downloadable."""


# --------------------------------------------------------------------------- #
# download + json cache
# --------------------------------------------------------------------------- #
def download(url: str, dest: Path, *, timeout: int = 600, retries: int = 2) -> Path:
    """Download ``url`` to ``dest`` (atomically) and return the path."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, OSError, TimeoutError) as err:  # pragma: no cover
            last_err = err
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise DatasetUnavailable(f"could not download {url}: {last_err}")


def load_json_cached(
    filename: str,
    urls: List[str],
    *,
    allow_download: bool = True,
    downloader: Callable[[str, Path], Path] = download,
) -> Any:
    """Load ``RAW_DIR/filename`` from cache, downloading from the first working
    ``urls`` entry when absent."""
    path = RAW_DIR / filename
    if not path.exists():
        if not allow_download:
            raise DatasetUnavailable(
                f"{path} is missing and downloads are disabled "
                f"(pass --download or place the file manually)"
            )
        last: Optional[Exception] = None
        for url in urls:
            try:
                downloader(url, path)
                last = None
                break
            except DatasetUnavailable as err:  # pragma: no cover - network dependent
                last = err
        if last is not None:
            raise last
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# timestamp parsing (deterministic UTC epoch seconds)
# --------------------------------------------------------------------------- #
_LOCOMO_FMT = "%I:%M %p on %d %B, %Y"
_LONGMEME_FMT = "%Y/%m/%d (%a) %H:%M"


def _to_epoch(dt: datetime) -> float:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def parse_locomo_datetime(raw: str) -> Optional[float]:
    """``"1:56 pm on 8 May, 2023"`` -> epoch seconds (UTC)."""
    raw = (raw or "").strip()
    if not raw:
        return None
    for fmt in (_LOCOMO_FMT, "%I:%M%p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return _to_epoch(datetime.strptime(raw, fmt))
        except ValueError:
            continue
    return None


def parse_longmemeval_datetime(raw: str) -> Optional[float]:
    """``"2023/04/10 (Mon) 23:07"`` -> epoch seconds (UTC)."""
    raw = (raw or "").strip()
    if not raw:
        return None
    for fmt in (_LONGMEME_FMT, "%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            return _to_epoch(datetime.strptime(raw, fmt))
        except ValueError:
            continue
    return None


__all__ = [
    "RAW_DIR",
    "DatasetUnavailable",
    "download",
    "load_json_cached",
    "parse_locomo_datetime",
    "parse_longmemeval_datetime",
]
