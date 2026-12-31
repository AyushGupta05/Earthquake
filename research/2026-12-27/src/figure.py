"""Regenerate the manuscript's finite-result figure from two aggregate CSVs."""

import argparse
import csv
from pathlib import Path


def read(path, fields):
    with path.open() as f:
        return {tuple(r[k] for k in fields): r for r in csv.DictReader(f)}


def render(source):
    data = read(source / "finite.csv", ("point", "m", "design"))
    limits = read(source / "limit.csv", ("point", "design"))
    lines = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize]"]
    for i, (point, low, high, ticks) in enumerate([
        ("Selective", -1.5, 2.5, [-1, 0, 1, 2]),
        ("Broad", -12.5, 4.5, [-12, -8, -4, 0, 4]),
    ]):
        lines.append(rf"\begin{{scope}}[xshift={i*7.45}cm]")
        def y(value):
            return f"{3.45*(value-low)/(high-low):.4f}"

        lines.append(rf"\node[anchor=west,font=\sffamily\bfseries] at (-.5,3.94) {{{point}}};")
        for tick in ticks:
            color = "muted" if tick == 0 else "grid"
            lines.append(rf"\draw[{color}] (0,{y(tick)})--(6.32,{y(tick)});")
            lines.append(rf"\node[anchor=east,text=muted] at (0,{y(tick)}) {{\({tick}\)}};")
        lines.append(r"\draw[muted,densely dashed] (5.07,0)--(5.07,3.45);")
        for k, size in enumerate(["31", "127", "509", "2039", "Limit"]):
            x = .62 + 1.28*k
            label = "2,039" if size == "2039" else size
            lines.append(rf"\node[text=muted] at ({x:.3f},-.28) {{{label}}};")
            for design, color, offset in [("Global", "sea", -.155), ("Split", "rust", .155)]:
                x0 = x + offset
                if size == "Limit":
                    row = limits[point, design]
                    v = 500 * (float(row["value_lo"]) + float(row["value_hi"]))
                else:
                    row = data[point, size, design]
                    v = 500 * (float(row["opt_lower"]) + float(row["opt_upper"]))
                    l, h = [1000 * float(row[key]) for key in ("lower95", "upper95")]
                    if not low < l <= v <= h < high:
                        raise ValueError("out-of-bounds observation")
                    lines.append(rf"\draw[{color},line width=.75pt] ({x0:.3f},{y(l)})--({x0:.3f},{y(h)});")
                    for r in [l, h]:
                        lines.append(rf"\draw[{color}] ({x0-.065:.3f},{y(r)})--({x0+.065:.3f},{y(r)});")
                if not low < v < high:
                    raise ValueError("point outside chart")
                shape = "circle" if design == "Global" else "rectangle"
                lines.append(rf"\node[{shape},fill={color},inner sep=0pt,minimum size=4.3pt] at ({x0:.3f},{y(v)}) {{}};")
        lines.append(r"\end{scope}")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    args.target.write_text(render(args.source))
