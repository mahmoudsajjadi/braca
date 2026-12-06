"""Dataset access. Data files are downloaded, not redistributed with the repository.

Pima Indians Diabetes: OpenML dataset 37 ("diabetes", version 1). Cached as data/raw/pima.csv
(8 features in the original column order + 0/1 label). Override the location with BRACA_DATA.
"""
from __future__ import annotations

import hashlib
import os
import pathlib

import numpy as np

DATA = pathlib.Path(os.environ.get("BRACA_DATA", pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"))


def load_pima():
    path = DATA / "pima.csv"
    if not path.exists():
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=37, as_frame=True, parser="auto")
        cols = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]
        X = bunch.data[cols].to_numpy(float)
        y = (bunch.target.astype(str) == "tested_positive").to_numpy(float)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.column_stack([X, y]), delimiter=",", fmt="%.6g")
    raw = np.loadtxt(path, delimiter=",")
    return raw[:, :8], raw[:, 8]


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
