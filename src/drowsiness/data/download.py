"""Fetch the public dataset from Figshare and verify its checksum."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

from drowsiness.config import ROOT, Config

log = logging.getLogger(__name__)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(config: Config) -> Path:
    spec = config["dataset"]
    target = ROOT / spec["path"]
    if target.exists() and md5sum(target) == spec["md5"]:
        log.info("Dataset already present and verified: %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    log.info("Downloading %s (about 172 MB)", spec["url"])
    urllib.request.urlretrieve(spec["url"], partial)
    if (actual := md5sum(partial)) != spec["md5"]:
        partial.unlink()
        raise RuntimeError(f"Checksum mismatch: expected {spec['md5']}, got {actual}")
    partial.replace(target)
    log.info("Saved %s", target)
    return target
