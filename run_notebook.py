"""Execute REEF911 in project order. Only replace the notebook on success."""
from pathlib import Path
import argparse
import os
import sys
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from jupyter_client import KernelManager

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--export-only", action="store_true", help="Export the executed notebook without refitting")
args = parser.parse_args()
root = Path(__file__).resolve().parent
# A venv with inherited packages may have nbconvert's templates in the base Python.
share = Path(sys.base_prefix) / "share" / "jupyter"
if not (Path(sys.prefix) / "share/jupyter/nbconvert/templates/lab").exists() and (share / "nbconvert/templates/lab").exists():
    os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, [os.getenv("JUPYTER_PATH"), str(share)]))
path = root / "REEF911.ipynb"
notebook = nbformat.read(path, as_version=4)
if not args.export_only:
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(notebook, timeout=1200, km=manager,
                            resources={"metadata": {"path": str(root)}})
    client.on_cell_start = lambda cell, cell_index: print(
        f"{cell_index+1:02d}/{len(notebook.cells)}  {cell.source.splitlines()[0][:65].encode('ascii','replace').decode()}",
        flush=True)
    client.execute(cleanup_kc=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print("Executed and saved REEF911.ipynb")
(root / "outputs/reports").mkdir(exist_ok=True, parents=True)
html, _ = HTMLExporter(exclude_input=True, exclude_input_prompt=True,
                       exclude_output_prompt=True).from_notebook_node(
    notebook, resources={"metadata": {"name": "REEF911 - Coral bleaching and ocean productivity"}})
(root / "outputs/reports/REEF911.html").write_text(html, encoding="utf-8")
print("Saved the presentation copy in outputs/reports/REEF911.html")
