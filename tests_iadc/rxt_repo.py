"""Find measurements in the private repository iad_rxt.

The environment variable ``RXT_REPO`` gives its location if it is not next to this repository.
"""

import csv
import os
from pathlib import Path

RXT_REPO = Path(os.environ.get("RXT_REPO", Path(__file__).resolve().parents[2] / "iad_rxt"))


def rxt_files(source):
    """Return paths of the readable files that came from a folder, or nothing without iad_rxt."""
    index = RXT_REPO / "index.csv"
    if not index.is_file():
        return []
    with index.open(encoding="utf-8", newline="") as file:
        names = {row["file"] for row in csv.DictReader(file) if source in row["sources"] and row["rows"]}
    return sorted(path for path in RXT_REPO.glob("[012]_sphere/*/*.rxt") if path.name in names)
