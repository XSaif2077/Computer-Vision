"""F4 (part 1): group detected boxes into shelf rows and order them left to right.

Why not simply cluster the vertical centres?  Real photos are slanted: a row
that is 150 px lower on the right side of the picture than on the left overlaps
the neighbouring rows in a global y-histogram.  The ``chain`` method therefore
builds every row *locally*: boxes are visited from left to right and each box
is attached to the row whose most recent (right-most) box sits at a similar
height.  A slanted row is followed step by step, like tracing a line.

Two boxes are "at a similar height" when the vertical distance of their centres
is at most ``center_tolerance`` times the height of the smaller box.  The same
rule keeps two stacked layers of small boxes apart, and it separates a small
product from a tall neighbour whose centre is far away.

``ycluster`` is the naive baseline kept for the ablation study: it sorts the
vertical centres and starts a new row whenever the gap to the running row mean
is too large.
"""
from __future__ import annotations


def _geometry(boxes):
    xc = [(b[0] + b[2]) / 2 for b in boxes]
    yc = [(b[1] + b[3]) / 2 for b in boxes]
    h = [max(1e-6, b[3] - b[1]) for b in boxes]
    return xc, yc, h


def group_rows_chain(boxes, center_tolerance: float = 0.5) -> list[list[int]]:
    """Left-to-right chaining.  Returns rows (top to bottom) of box indices (left to right)."""
    xc, yc, h = _geometry(boxes)
    rows: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda k: xc[k]):
        best_row, best_distance = None, None
        for row in rows:
            last = row[-1]
            distance = abs(yc[i] - yc[last]) / min(h[i], h[last])  # normalised vertical offset
            if distance <= center_tolerance and (best_distance is None or distance < best_distance):
                best_row, best_distance = row, distance
        if best_row is None:
            rows.append([i])
        else:
            best_row.append(i)
    rows.sort(key=lambda row: sum(yc[i] for i in row) / len(row))
    return rows


def group_rows_ycluster(boxes, center_tolerance: float = 0.5) -> list[list[int]]:
    """Naive baseline: 1-D clustering of the vertical centres (fails on slanted photos)."""
    xc, yc, h = _geometry(boxes)
    rows: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda k: yc[k]):
        if rows:
            row = rows[-1]
            row_mean = sum(yc[j] for j in row) / len(row)
            row_height = min(h[j] for j in row)
            if abs(yc[i] - row_mean) <= center_tolerance * min(h[i], row_height):
                row.append(i)
                continue
        rows.append([i])
    for row in rows:
        row.sort(key=lambda k: xc[k])
    return rows


def group_rows(boxes, method: str = "chain", center_tolerance: float = 0.5) -> list[list[int]]:
    """Group boxes ``[x1, y1, x2, y2]`` into rows.  ``method`` is ``chain`` or ``ycluster``."""
    if not boxes:
        return []
    if method == "chain":
        return group_rows_chain(boxes, center_tolerance)
    if method == "ycluster":
        return group_rows_ycluster(boxes, center_tolerance)
    raise ValueError(f"unknown row grouping method: {method!r}")
