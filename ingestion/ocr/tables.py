"""Table detection + cell-by-cell OCR for scanned pages (ruled tables).

Finds the ruling lines, turns the enclosed cells into a row/column grid, OCRs each cell
separately (so columns can never mix) and returns a Markdown table.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocess import median_char_height


@dataclass
class TableRegion:
    x: int
    y: int
    w: int
    h: int
    cells: list  # (x, y, w, h)


def line_masks(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    # Tamil glyphs have long vertical stems and short horizontal strokes, so a ruling line must be
    # clearly longer than the glyphs: size the kernels from the text height, not the page size.
    ch = median_char_height(gray) or 26.0
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, int(4 * ch), w // 30), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, int(3 * ch))))
    return cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk), cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)


def _groups(idx: np.ndarray, gap: int = 4) -> list[int]:
    """Centres of runs of consecutive indices (a thick/blurred line spans several pixel rows)."""
    if len(idx) == 0:
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            out.append(int((start + prev) // 2))
            start = i
        prev = i
    out.append(int((start + prev) // 2))
    return out


def detect_tables(gray: np.ndarray, min_cells: int = 4) -> tuple[list[TableRegion], np.ndarray]:
    """Find ruled tables. Grid lines are located by projection, so small breaks in a ruling
    line (noise, JPEG artefacts) do not lose cells."""
    H, W = gray.shape
    horiz, vert = line_masks(gray)
    mask = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    joined = cv2.dilate(mask, np.ones((9, 9), np.uint8))  # connect broken rulings into one component
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    tables = []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        if w < 0.2 * W or h < 0.03 * H:
            continue
        hp = (horiz[y : y + h, x : x + w] > 0).sum(axis=1)
        vp = (vert[y : y + h, x : x + w] > 0).sum(axis=0)
        ys = [y + v for v in _groups(np.where(hp > 0.45 * w)[0])]
        xs = [x + v for v in _groups(np.where(vp > 0.45 * h)[0])]
        if len(ys) < 2 or len(xs) < 2:
            continue
        cells = [
            (xs[c] , ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
            for r in range(len(ys) - 1) for c in range(len(xs) - 1)
        ]
        cells = [c for c in cells if c[2] > 25 and c[3] > 15]
        if len(cells) >= min_cells:
            tables.append(TableRegion(xs[0], ys[0], xs[-1] - xs[0], ys[-1] - ys[0], cells))
    tables.sort(key=lambda t: t.y)
    return tables, mask


def cells_to_grid(cells: list) -> list[list[tuple]]:
    """Group cells into rows by vertical position, sort each row left-to-right."""
    cells = sorted(cells, key=lambda c: (c[1], c[0]))
    med_h = float(np.median([c[3] for c in cells]))
    rows: list[list[tuple]] = []
    for c in cells:
        cy = c[1] + c[3] / 2
        if rows and abs(cy - np.mean([r[1] + r[3] / 2 for r in rows[-1]])) < 0.6 * med_h:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [sorted(r, key=lambda c: c[0]) for r in rows]


def grid_to_markdown(rows: list[list[str]]) -> str:
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    esc = lambda s: s.replace("|", "/").replace("\n", " ").strip()  # noqa: E731
    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |", "|" + "---|" * ncol]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)
