"""Execute a notebook from beginning to end and fail if any cell raises an error.

Usage:
    python scripts/run_notebook.py notebooks/dtr_qlearn_tutorial.ipynb
    python scripts/run_notebook.py notebooks/dtr_qlearn_tutorial.ipynb --save
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK_TIMEOUT_SECONDS = 600


def run_notebook(notebook_path: Path, save_outputs: bool) -> None:
    # Executes every cell of the notebook and optionally saves the outputs.
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=NOTEBOOK_TIMEOUT_SECONDS,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()

    if save_outputs:
        nbformat.write(notebook, notebook_path)

    print(f"Executed {notebook_path} without errors.")


def main() -> None:
    # Reads the command-line arguments and runs the notebook.
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/run_notebook.py NOTEBOOK [--save]")

    notebook_path = Path(sys.argv[1])
    save_outputs = "--save" in sys.argv[2:]
    run_notebook(notebook_path, save_outputs)


if __name__ == "__main__":
    main()
