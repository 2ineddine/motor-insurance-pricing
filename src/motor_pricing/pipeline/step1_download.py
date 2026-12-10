"""Step 1: download freMTPL2freq and freMTPL2sev from OpenML (Parquet, CC0).

    python -m motor_pricing.pipeline.step1_download

Outputs: data/raw/freMTPL2freq.parquet, data/raw/freMTPL2sev.parquet
"""

from __future__ import annotations

import logging
import urllib.request

import pandas as pd

from motor_pricing.config import get_paths, load_config, setup_logging

log = logging.getLogger(__name__)


def download(cfg: dict) -> None:
    raw = get_paths(cfg)["raw"]
    for name, key in [("freMTPL2freq", "frequency_url"), ("freMTPL2sev", "severity_url")]:
        target = raw / f"{name}.parquet"
        if target.exists():
            log.info("%s already downloaded", target.name)
            continue
        tmp = target.with_suffix(".part")
        log.info("Downloading %s", cfg["data"][key])
        urllib.request.urlretrieve(cfg["data"][key], tmp)
        rows = len(pd.read_parquet(tmp))  # fails here if the file is not a readable table
        tmp.rename(target)
        log.info("%s: %d rows", target.name, rows)


if __name__ == "__main__":
    setup_logging()
    download(load_config())
