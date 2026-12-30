"""Execute each notebook in an isolated in-process Jupyter kernel without network ports."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

KERNEL = """
import sys
import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager

book = nbformat.read(sys.argv[1], as_version=4)
nbformat.validate(book)
km = InProcessKernelManager()
km.start_kernel()
try:
    shell = km.kernel.shell
    for cell in book.cells:
        if cell.cell_type == 'code':
            shell.run_cell(cell.source, store_history=True).raise_error()
    shell.run_cell("with ResourceProfiler('test') as t:\\n    total = sum(range(5))").raise_error()
    assert shell.user_ns['total'] == 10 and shell.user_ns['t'].results['ok']
    assert shell.user_ns['t'].diagnose(display=False)['mode'] == 'inventory'
finally:
    km.shutdown_kernel()
"""


@pytest.mark.parametrize("name", ["00_quickstart", "01_resource_profiler"])
def test_notebook_in_kernel(name, tmp_path):
    pytest.importorskip("nbformat")
    pytest.importorskip("ipykernel")
    path = ROOT / "notebooks" / (name + ".ipynb")
    subprocess.run(
        [sys.executable, "-I", "-c", KERNEL, str(path)], check=True, cwd=tmp_path, timeout=90
    )
