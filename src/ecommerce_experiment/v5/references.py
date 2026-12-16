"""Isolate LightGBM's OpenMP runtime from the PyTorch process on macOS."""

import sys
from pathlib import Path

import numpy as np

from ecommerce_experiment.v4.learners import estimate

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with np.load(folder / "input.npz") as inputs:
        scores = estimate(**inputs)
    np.savez(folder / "ref.npz", **scores)
