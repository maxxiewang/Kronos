"""Shared HTTP and atomic file writing for public market data downloads."""
import csv
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("BTC", "ETH", "SOL", "DOGE", "XRP", "BNB", "HYPE")


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch(url, params=None):
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "Kronos-data-coverage/1.0"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read()
                return gzip.decompress(payload) if response.headers.get("Content-Encoding") == "gzip" else payload
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"{error.code} {url}: {error.read(300).decode(errors='replace')}") from error
            delay = error.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else 2**attempt)
        except (OSError, URLError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def fetch_json(url, params=None):
    return json.loads(fetch(url, params))


def save_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def save_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(temporary, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    temporary.replace(path)


def save_json(path, value):
    save_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())
