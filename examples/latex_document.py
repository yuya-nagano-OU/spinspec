"""Print the formulas of an example, or write them to a LaTeX document."""

import sys
from pathlib import Path


def document(formulas, height):
    lines = [
        r"\documentclass[9pt]{extarticle}",
        r"\usepackage{amsmath,amssymb}",
        rf"\usepackage[paperwidth=440mm,paperheight={height}mm,margin=12mm]{{geometry}}",
        r"\allowdisplaybreaks\begin{document}",
    ]
    last = None
    for title, text in formulas:
        if title != last:
            lines.append(rf"\section*{{{title}}}")
            last = title
        lines.append("\\[\n" + text + "\n\\]")
    return "\n".join([*lines, r"\end{document}", ""])


def main(formulas, height=420):
    """`formulas` yields (title, LaTeX formula). Writes a document if a file name is given, and prints otherwise."""
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(document(formulas, height))
        return
    last = None
    for title, text in formulas:
        if title != last:
            print(f"\n% {title}")
            last = title
        print(text, "\n")
