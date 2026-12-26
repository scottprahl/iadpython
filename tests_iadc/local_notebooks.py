"""Check the notebooks that ``make note-test`` skips.

These are listed in ``.testignore`` because they need the C library or files that are not in
the repository, so they only run on a computer that has both.  Use ``make note-test-local``.
The name of this file keeps ``make iadc-test`` from collecting it.
"""

from pathlib import Path

import nbclient
import nbformat
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# these run the slow lost-light code
LOST_LIGHT = {"lost_light_variance_reduction.ipynb", "mc_convergence.ipynb"}

SKIPPED = [Path(line.strip()).name for line in (ROOT / ".testignore").read_text(encoding="utf-8").splitlines()]
NOTEBOOKS = sorted(name for name in SKIPPED if name.endswith(".ipynb") and name not in LOST_LIGHT)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name):
    """Execute a notebook from the docs directory; any cell error fails the test."""
    notebook = nbformat.read(DOCS / name, as_version=4)
    nbclient.NotebookClient(notebook, timeout=600, resources={"metadata": {"path": DOCS}}).execute()
