#!/usr/bin/env python3
"""Command-line entry point for the PySpark event pipeline."""

from __future__ import annotations

import argparse
import json

from ecommerce_experiment.config import project_path
from ecommerce_experiment.data_pipeline import default_input_path, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(default_input_path()))
    parser.add_argument("--output", default=str(project_path("data", "processed")))
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(run_pipeline(arguments.input, arguments.output), indent=2))
