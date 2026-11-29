"""Shared helpers: configuration, folders, logging and resumable downloads."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "Mozilla/5.0 (phact-data-collection; academic research)"

log = logging.getLogger("collection")


# ---------------------------------------------------------------------------
# Configuration and folders
# ---------------------------------------------------------------------------
def load_config(path: Optional[Path] = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    folder = Path(cfg.get("data_dir", "../data"))
    if not folder.is_absolute():
        folder = ROOT / folder
    cfg["_data_dir"] = folder.resolve()
    for code, s in cfg["sites"].items():
        s["code"] = code
    return cfg


@dataclass
class Dirs:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def raw_dir(self, site: str) -> Path:
        p = self.raw / site
        p.mkdir(parents=True, exist_ok=True)
        return p

    def gfs_dir(self, site: str) -> Path:
        p = self.raw / "gfs" / site
        p.mkdir(parents=True, exist_ok=True)
        return p

    def processed_dir(self, site: str) -> Path:
        p = self.processed / site
        p.mkdir(parents=True, exist_ok=True)
        return p


def make_dirs(cfg: dict) -> Dirs:
    d = Dirs(cfg["_data_dir"])
    for p in (d.raw, d.processed, d.logs):
        p.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(logs_dir: Path, verbose: bool = False) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger("collection")
    root.setLevel(logging.DEBUG)
    if root.handlers:
        return
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    file = logging.FileHandler(logs_dir / "collection.log", encoding="utf-8")
    file.setLevel(logging.DEBUG)
    file.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file)


# ---------------------------------------------------------------------------
# Download with resume (HTTP Range), size and MD5 checks
# ---------------------------------------------------------------------------
def new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def file_md5(path: Path, block: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fmt_bytes(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def download_file(
    url: str,
    dest: Path,
    expected_size: Optional[int] = None,
    md5: Optional[str] = None,
    session: Optional[requests.Session] = None,
    retries: int = 6,
    timeout: int = 60,
    description: Optional[str] = None,
) -> Path:
    """Downloads `url` to `dest`, resuming partial downloads. Skips the file if it is already complete."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = description or dest.name
    if dest.exists():
        size_ok = expected_size is None or dest.stat().st_size == expected_size
        if size_ok and (md5 is None or file_md5(dest) == md5):
            log.info("  already there: %s (%s)", name, _fmt_bytes(dest.stat().st_size))
            return dest
        log.warning("  existing file incomplete or corrupted, downloading again: %s", name)
        dest.unlink()

    partial = dest.with_name(dest.name + ".part")
    session = session or new_session()
    wait_s = 5
    for attempt in range(1, retries + 1):
        try:
            have = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with session.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416 and have:  # already complete
                    break
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                    raise IOError(f"HTTP {r.status_code}")
                if have and r.status_code == 200:  # the server ignored the Range header
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                total = r.headers.get("Content-Length")
                total = int(total) + have if total is not None else expected_size
                done = have
                t0 = time.time()
                last = 0.0
                with open(partial, mode) as f:
                    for block in r.iter_content(chunk_size=1 << 20):
                        if not block:
                            continue
                        f.write(block)
                        done += len(block)
                        now = time.time()
                        if now - last > 10:
                            last = now
                            speed = (done - have) / max(now - t0, 1e-6)
                            pct = f"{100 * done / total:.1f}%" if total else "?"
                            log.info("  %s: %s of %s (%s, %s/s)", name, _fmt_bytes(done),
                                     _fmt_bytes(total) if total else "?", pct, _fmt_bytes(speed))
            if expected_size is not None and partial.stat().st_size < expected_size:
                raise IOError(f"download interrupted ({partial.stat().st_size} of {expected_size} bytes)")
            break
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            log.warning("  failed to download %s (attempt %d/%d): %s; retrying in %ds",
                        name, attempt, retries, e, wait_s)
            time.sleep(wait_s)
            wait_s = min(wait_s * 2, 120)

    if expected_size is not None and partial.stat().st_size != expected_size:
        raise IOError(f"unexpected size for {name}: {partial.stat().st_size} != {expected_size}")
    if md5 is not None:
        calc = file_md5(partial)
        if calc != md5:
            partial.unlink()
            raise IOError(f"MD5 mismatch for {name}: {calc} != {md5}")
    os.replace(partial, dest)
    log.info("  ok: %s (%s)", name, _fmt_bytes(dest.stat().st_size))
    return dest
