"""Build dr_improved_training.ipynb from dr_improved_training.py.

The .py file is the single source of truth. Cells are separated by lines that
start with "# %%". Markers:
  # %%                 code cell
  # %% [markdown]      markdown cell (text lines are commented with "# ")
  # %% [smoke-skip]    code cell that the local smoke test skips (pip install, Drive mount)

Run:  python build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "dr_improved_training.py"
OUT = HERE / "dr_improved_training.ipynb"


def parse_cells(text: str):
    """Return a list of (cell_type, marker, lines) tuples."""
    cells = []
    cur_type, cur_marker, cur_lines = None, "", []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if cur_type is not None:
                cells.append((cur_type, cur_marker, cur_lines))
            marker = line[4:].strip()  # after "# %%"
            cur_type = "markdown" if marker == "[markdown]" else "code"
            cur_marker = marker
            cur_lines = []
        elif cur_type is not None:
            cur_lines.append(line)
    if cur_type is not None:
        cells.append((cur_type, cur_marker, cur_lines))
    return cells


def markdown_lines(lines):
    out = []
    for line in lines:
        if line == "#":
            out.append("")
        elif line.startswith("# "):
            out.append(line[2:])
        else:
            out.append(line)
    return out


def strip_blank_edges(lines):
    lines = list(lines)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def to_source(lines):
    if not lines:
        return []
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def main():
    cells = parse_cells(SRC.read_text(encoding="utf-8"))
    nb_cells = []
    for cell_type, _marker, lines in cells:
        if cell_type == "markdown":
            source = strip_blank_edges(markdown_lines(lines))
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": to_source(source)})
        else:
            source = strip_blank_edges(lines)
            nb_cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": to_source(source)})
    nb = {
        "cells": nb_cells,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_md = sum(1 for c in nb_cells if c["cell_type"] == "markdown")
    print(f"Wrote {OUT.name}: {len(nb_cells)} cells ({n_md} markdown, {len(nb_cells) - n_md} code)")


if __name__ == "__main__":
    main()
