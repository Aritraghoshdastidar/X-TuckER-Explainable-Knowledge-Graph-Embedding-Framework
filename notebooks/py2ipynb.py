"""Build notebooks/verify_results.ipynb from notebooks/verify_results.py (percent format).

The .py file is the reviewed source; run this after editing it:
    python notebooks/py2ipynb.py
"""
import os
import re

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "verify_results.py"), encoding="utf-8").read()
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
out = os.path.join(HERE, "verify_results.ipynb")
nbformat.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
