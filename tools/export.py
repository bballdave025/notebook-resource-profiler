"""Export only tagged notebook cells. Run with --check to detect drift."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_resource_profiler.ipynb"
MODULE = ROOT / "src" / "notebook_resource_profiler" / "profiler.py"


def exported():
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [
        "".join(cell["source"]).strip()
        for cell in book["cells"]
        if cell["cell_type"] == "code" and "package" in cell["metadata"].get("tags", [])
    ]
    if not cells:
        raise ValueError("No package cells found")
    source = "# Generated from notebooks/01_resource_profiler.ipynb by tools/export.py\n"
    source += "\n\n\n".join(cells) + "\n"
    compile(source, str(MODULE), "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if MODULE.read_text(encoding="utf-8") != exported():
            raise SystemExit("Notebook and module differ. Run python tools/export.py")
        print("Module matches the notebook.")
    else:
        MODULE.write_text(exported(), encoding="utf-8", newline="\n")
