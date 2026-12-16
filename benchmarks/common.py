"""What every benchmark shares: where data is cached, how it is downloaded, how a result is written down.

Downloads use the standard library only. A file on the Hugging Face Hub is fetched as it is; a dataset that the
Hub keeps only as Parquet is read through the Hub's dataset viewer API (``datasets-server``), 100 rows a page,
and cached as JSON lines. Every download is checked into the cache once and reused; nothing is committed.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import ROOT

CACHE = Path(os.environ.get("NEURONIUM_BENCH_CACHE") or ROOT / ".cache")
RESULTS = ROOT / "results"
HF = "https://huggingface.co/datasets"
VIEWER = "https://datasets-server.huggingface.co"
AGENT = "neuronium-benchmarks/1"  # a generic client name: no user or project detail goes out with a request


def get(url: str, *, retries: int = 8, timeout: float = 120.0) -> bytes:
    """GET ``url``; transient failures (timeouts, 429, 5xx) are retried with exponential backoff, and a server's
    ``Retry-After`` is honoured (rate limits on the Hub and on raw GitHub files are common)."""
    delay = 2.0
    for attempt in range(retries):
        wait = delay
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            after = exc.headers.get("Retry-After") if exc.headers else None
            if after and after.strip().isdigit():
                wait = max(wait, min(120.0, float(after)))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(wait)
        delay = min(delay * 2, 60.0)
    raise RuntimeError("unreachable")  # pragma: no cover


def fetch(url: str, dest: Path) -> Path:
    """``url`` saved at ``dest`` (written atomically), unless it is already there."""
    if dest.exists() and dest.stat().st_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(get(url))
    tmp.replace(dest)
    return dest


def hf_file(repo: str, filename: str, dest: Path | None = None) -> Path:
    """A file of a Hugging Face dataset repository, as it is stored there."""
    return fetch(f"{HF}/{repo}/resolve/main/{filename}", dest or CACHE / repo.replace("/", "__") / filename)


def hf_rows(repo: str, config: str, split: str, dest: Path | None = None, *, workers: int = 2) -> Path:
    """Every row of one split of a Hub dataset, as JSON lines, read through the dataset viewer API."""
    dest = dest or CACHE / repo.replace("/", "__") / f"{config}.{split}.jsonl"
    if dest.exists() and dest.stat().st_size:
        return dest
    q = urllib.parse.urlencode({"dataset": repo, "config": config, "split": split})

    def page(offset: int) -> dict[str, Any]:
        return json.loads(get(f"{VIEWER}/rows?{q}&offset={offset}&length=100"))

    first = page(0)
    total = int(first.get("num_rows_total") or 0)
    pages = {0: first}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset, data in zip(range(100, total, 100), pool.map(page, range(100, total, 100))):
            pages[offset] = data
    rows = [r["row"] for off in sorted(pages) for r in pages[off].get("rows") or []]
    if len(rows) != total:
        raise RuntimeError(f"{repo}/{config}/{split}: got {len(rows)} rows of {total}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(dest)
    return dest


def hf_configs(repo: str) -> list[tuple[str, str]]:
    """``(config, split)`` pairs of a Hub dataset, as the dataset viewer lists them."""
    data = json.loads(get(f"{VIEWER}/splits?" + urllib.parse.urlencode({"dataset": repo})))
    return [(s["config"], s["split"]) for s in data.get("splits") or []]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


CODE = ("neuronium/src", "syntropy/src", "pygmalion/src", "contracts", ":(glob)benchmarks/*.py")  # a result's code


def environment() -> dict[str, Any]:
    """What produced a result: code version, interpreter, machine. No user detail."""
    from neuronium import __version__

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", *CODE], cwd=ROOT.parent,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", False
    return {"neuronium": __version__, "commit": commit + ("+dirty" if dirty else ""),
            "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
            "cpus": os.cpu_count(), "date": time.strftime("%Y-%m-%d"),
            "passed_env": sorted(engine_env())}  # names only, never values


def engine_env() -> dict[str, str]:
    """The environment an engine under test sees: none of this process's variables except those named in
    ``NEURONIUM_BENCH_PASS_ENV`` (comma-separated, e.g. ``OPENAI_API_KEY``). A key or endpoint set on the machine
    for another purpose is never used by a benchmark run unless the run names it."""
    names = [n.strip() for n in os.environ.get("NEURONIUM_BENCH_PASS_ENV", "").split(",") if n.strip()]
    return {n: os.environ[n] for n in names if n in os.environ}


def save(name: str, result: dict[str, Any]) -> Path:
    """Write ``results/<name>.json`` with the environment that produced it."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"benchmark": name, "environment": environment(), **result}, ensure_ascii=False,
                               indent=1) + "\n", encoding="utf-8")
    return path


def is_dev(item_id: Any) -> bool:
    """A fifth of the items, by a hash of the id: the same split on every machine and every run. A choice made
    while measuring (a weight, a cut-off) is made on this fifth and reported on the other four."""
    return int(hashlib.sha256(str(item_id).encode()).hexdigest(), 16) % 5 == 0


def batched(items: Iterable[Any], n: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def seconds(self) -> float:
        return round(time.perf_counter() - self.start, 2)
