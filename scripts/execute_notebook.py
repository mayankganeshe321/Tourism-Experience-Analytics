"""Execute a Jupyter notebook in place (uses nbclient, no nbconvert dependency).

Usage:
    python scripts/execute_notebook.py 01_Data_Understanding.ipynb
    python scripts/execute_notebook.py notebooks/eda_analysis.ipynb
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def execute(path: Path, timeout: int = 900) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(nb, path)
    print(f"Executed and saved -> {path}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/execute_notebook.py <notebook.ipynb> [...]")
    for arg in sys.argv[1:]:
        execute(Path(arg))


if __name__ == "__main__":
    main()
