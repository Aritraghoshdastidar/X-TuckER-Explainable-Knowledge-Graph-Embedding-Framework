"""Build notebooks/<name>.ipynb from notebooks/<name>.py (percent format).

The .py files are the reviewed sources; run this after editing one:
    python notebooks/py2ipynb.py                   # both notebooks
    python notebooks/py2ipynb.py verify_results    # one of them
"""
import os
import re
import sys

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
def build(name):
    src = open(os.path.join(HERE, f"{name}.py"), encoding="utf-8").read()
    cells = []
    for block in re.split(r"^# %%", src, flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        if header.strip().startswith("[markdown]"):
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    out = os.path.join(HERE, f"{name}.ipynb")
    nbformat.write(nb, out)
    print("wrote", out, "with", len(cells), "cells")


for name in (sys.argv[1:] or ["reproduce_all", "verify_results"]):
    build(name)
