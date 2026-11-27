# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
"""Create a small MAT fixture from the source data."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from regrpo.common.io import iter_json_array, write_json


def main() -> None:
    """Write the first 40 source records as a compact test fixture."""

    source = ROOT / "dataset" / "mat_train.json"
    target = ROOT / "tests" / "fixtures" / "mat_sample.json"
    records = list(itertools.islice(iter_json_array(source), 40))
    write_json(target, records, indent=2)


if __name__ == "__main__":
    main()
