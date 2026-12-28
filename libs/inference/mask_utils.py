#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Mask-to-polygon conversion and polygon simplification utilities.

Zero heavy runtime dependencies at module import: ``numpy`` is imported lazily
inside ``mask_to_polygon``.  No ``cv2``, ``scipy``, ``PIL``, or Qt imports.
``polygon_area`` and ``is_simple_polygon`` are re-exported directly from
``libs.coco_io`` so every layer shares one validation rule.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from libs.coco_io import is_simple_polygon, polygon_area

from .types import Point

__all__ = [
    'polygon_area',
    'is_simple_polygon',
    'simplify_polygon',
    'mask_to_polygon',
]


def _point_to_segment_dist_sq(px: float, py: float,
                              ax: float, ay: float,
                              bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 0.0:
        ex = px - ax
        ey = py - ay
        return ex * ex + ey * ey
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    ex = px - proj_x
    ey = py - proj_y
    return ex * ex + ey * ey


def _rdp_open_iterative(pts: Sequence[Point], epsilon: float) -> List[Point]:
    n = len(pts)
    if n <= 2:
        return list(pts)
    eps_sq = epsilon * epsilon
    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack: List[Tuple[int, int]] = [(0, n - 1)]

    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue
        ax, ay = pts[start]
        bx, by = pts[end]
        max_dist_sq = -1.0
        split_idx = start
        for i in range(start + 1, end):
            px, py = pts[i]
            d_sq = _point_to_segment_dist_sq(px, py, ax, ay, bx, by)
            if d_sq > max_dist_sq:
                max_dist_sq = d_sq
                split_idx = i
        if max_dist_sq > eps_sq:
            keep[split_idx] = True
            stack.append((start, split_idx))
            stack.append((split_idx, end))

    return [pts[i] for i in range(n) if keep[i]]


def simplify_polygon(points: Sequence[Point], epsilon: float = 2.0) -> List[Point]:
    """Simplify a closed polygon ring using iterative Ramer-Douglas-Peucker.

    Splits the closed ring at the vertex farthest from index 0, simplifies both
    open halves with an explicit stack (no recursion limit risk), and drops the
    duplicate seam vertices.
    """
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) <= 3 or epsilon <= 0.0:
        return pts

    p0x, p0y = pts[0]
    far_idx = 0
    far_dist_sq = -1.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - p0x
        dy = pts[i][1] - p0y
        d_sq = dx * dx + dy * dy
        if d_sq > far_dist_sq:
            far_dist_sq = d_sq
            far_idx = i

    if far_idx == 0:
        return pts

    part1 = _rdp_open_iterative(pts[:far_idx + 1], epsilon)
    part2 = _rdp_open_iterative(list(pts[far_idx:]) + [pts[0]], epsilon)
    return part1[:-1] + part2[:-1]


def _signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    x0, y0 = pts[-1]
    for x1, y1 in pts:
        acc += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * acc


def _remove_collinear(pts: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = list(pts)
    if len(out) < 3:
        return out
    changed = True
    while changed and len(out) >= 3:
        changed = False
        next_out: List[Tuple[int, int]] = []
        n = len(out)
        for i in range(n):
            ax, ay = out[(i - 1) % n]
            bx, by = out[i]
            cx, cy = out[(i + 1) % n]
            cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
            if cross == 0:
                changed = True
                continue
            next_out.append((bx, by))
        out = next_out
    return out


def _uniform_subsample(pts: Sequence[Point], count: int) -> List[Point]:
    n = len(pts)
    if n <= count:
        return list(pts)
    return [pts[(i * n) // count] for i in range(count)]


def _largest_component_mask(fg, np):
    """Extract the largest 4-connected foreground component using runs + UF."""
    work_h, work_w = fg.shape
    padded = np.zeros((work_h, work_w + 2), dtype=np.int8)
    padded[:, 1:-1] = fg
    diff = np.diff(padded, axis=1)
    starts = np.argwhere(diff == 1)
    ends = np.argwhere(diff == -1)

    num_runs = int(starts.shape[0])
    if num_runs == 0:
        return None
    if num_runs == 1:
        r0 = int(starts[0, 0])
        s0 = int(starts[0, 1])
        e0 = int(ends[0, 1])
        comp = np.zeros((work_h, work_w), dtype=bool)
        comp[r0, s0:e0] = True
        return comp

    run_rows = starts[:, 0].tolist()
    run_starts = starts[:, 1].tolist()
    run_ends = ends[:, 1].tolist()
    run_areas = [e - s for s, e in zip(run_starts, run_ends)]

    parent = list(range(num_runs))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    # Two-pointer merge across adjacent rows (starts are sorted row-major).
    prev_begin = 0
    prev_end = 0
    prev_row = -2
    idx = 0
    while idx < num_runs:
        row = run_rows[idx]
        cur_begin = idx
        while idx < num_runs and run_rows[idx] == row:
            idx += 1
        cur_end = idx
        if row == prev_row + 1:
            p = prev_begin
            c = cur_begin
            while p < prev_end and c < cur_end:
                ps, pe = run_starts[p], run_ends[p]
                cs, ce = run_starts[c], run_ends[c]
                if ps < ce and cs < pe:
                    union(p, c)
                if pe <= ce:
                    p += 1
                else:
                    c += 1
        prev_begin = cur_begin
        prev_end = cur_end
        prev_row = row

    root_areas: Dict[int, int] = {}
    best_root = 0
    best_area = -1
    for i in range(num_runs):
        r = find(i)
        total = root_areas.get(r, 0) + run_areas[i]
        root_areas[r] = total
        if total > best_area:
            best_area = total
            best_root = r

    comp = np.zeros((work_h, work_w), dtype=bool)
    for i in range(num_runs):
        if find(i) == best_root:
            comp[run_rows[i], run_starts[i]:run_ends[i]] = True
    return comp


def _extract_exterior_loop(comp, np) -> List[Tuple[int, int]]:
    """Trace exposed grid boundary edges keeping foreground on the right."""
    p = np.pad(comp, 1, mode='constant', constant_values=False)
    top = np.argwhere(comp & ~p[:-2, 1:-1])
    right = np.argwhere(comp & ~p[1:-1, 2:])
    bottom = np.argwhere(comp & ~p[2:, 1:-1])
    left = np.argwhere(comp & ~p[1:-1, :-2])

    outgoing: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def _add_edge(src: Tuple[int, int], dst: Tuple[int, int]) -> None:
        bucket = outgoing.get(src)
        if bucket is None:
            outgoing[src] = [dst]
        else:
            bucket.append(dst)

    for r, c in top.tolist():
        _add_edge((c, r), (c + 1, r))
    for r, c in right.tolist():
        _add_edge((c + 1, r), (c + 1, r + 1))
    for r, c in bottom.tolist():
        _add_edge((c + 1, r + 1), (c, r + 1))
    for r, c in left.tolist():
        _add_edge((c, r + 1), (c, r))

    if not outgoing:
        return []

    def _pick_next(curr: Tuple[int, int], cands: List[Tuple[int, int]],
                   dx: int, dy: int) -> Tuple[int, int]:
        if len(cands) == 1:
            return cands.pop()
        # Rightmost turn in y-down screen coordinates keeps foreground on right.
        order = ((-dy, dx), (dx, dy), (dy, -dx))
        for preferred in order:
            for idx, nxt in enumerate(cands):
                if (nxt[0] - curr[0], nxt[1] - curr[1]) == preferred:
                    return cands.pop(idx)
        return cands.pop()

    simple_loops: List[List[Tuple[int, int]]] = []
    for start in list(outgoing):
        while True:
            cands = outgoing.get(start)
            if not cands:
                break
            nxt = cands.pop()
            if not cands:
                del outgoing[start]

            loop: List[Tuple[int, int]] = [start]
            prev = start
            curr = nxt
            while curr != start:
                loop.append(curr)
                cands = outgoing.get(curr)
                if not cands:
                    break
                chosen = _pick_next(curr, cands, curr[0] - prev[0], curr[1] - prev[1])
                if not cands:
                    del outgoing[curr]
                prev, curr = curr, chosen

            if curr != start or len(loop) < 3:
                continue

            # Split at repeated (pinch) vertices into strictly simple sub-loops.
            stack: List[Tuple[int, int]] = []
            pos_map: Dict[Tuple[int, int], int] = {}
            for v in loop:
                seen_at = pos_map.get(v)
                if seen_at is not None:
                    sub = stack[seen_at:]
                    if len(sub) >= 3:
                        simple_loops.append(sub)
                    while len(stack) > seen_at + 1:
                        removed = stack.pop()
                        del pos_map[removed]
                else:
                    pos_map[v] = len(stack)
                    stack.append(v)
            if len(stack) >= 3:
                simple_loops.append(stack)

    if not simple_loops:
        return []

    best_pos_loop: List[Tuple[int, int]] = []
    best_pos_area = -1.0
    best_abs_loop: List[Tuple[int, int]] = []
    best_abs_area = -1.0
    for loop in simple_loops:
        area = _signed_area(loop)
        abs_area = abs(area)
        if area > best_pos_area:
            best_pos_area = area
            best_pos_loop = loop
        if abs_area > best_abs_area:
            best_abs_area = abs_area
            best_abs_loop = loop

    chosen_loop = best_pos_loop if best_pos_area > 0.0 else best_abs_loop
    return _remove_collinear(chosen_loop)


def mask_to_polygon(mask,
                    *,
                    threshold: float = 0.0,
                    simplify_epsilon: float = 2.0,
                    max_points: int = 256,
                    max_work_dim: int = 512) -> List[Point]:
    """Convert a 2D mask array into a single simple exterior polygon.

    Returns ``[]`` if the mask has no foreground pixels or cannot be reduced
    to a valid simple polygon within ``max_points`` vertices.
    """
    if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 3:
        raise ValueError('max_points must be an integer >= 3, got %r' % (max_points,))
    if (isinstance(max_work_dim, bool)
            or not isinstance(max_work_dim, int)
            or max_work_dim < 16
            or max_work_dim > 512):
        raise ValueError('max_work_dim must be an integer in [16, 512], got %r' % (max_work_dim,))
    if not math.isfinite(float(simplify_epsilon)) or float(simplify_epsilon) < 0.0:
        raise ValueError('simplify_epsilon must be finite and >= 0, got %r' % (simplify_epsilon,))

    import numpy as np

    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError('mask must be a non-empty 2D array, got shape %r' % (tuple(arr.shape),))

    fg = arr > threshold
    if not np.any(fg):
        return []

    orig_h, orig_w = int(fg.shape[0]), int(fg.shape[1])
    if max(orig_h, orig_w) > max_work_dim:
        scale = max_work_dim / float(max(orig_h, orig_w))
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        row_idx = np.clip(
            np.floor((np.arange(work_h) + 0.5) * (orig_h / float(work_h))).astype(np.int64),
            0,
            orig_h - 1,
        )
        col_idx = np.clip(
            np.floor((np.arange(work_w) + 0.5) * (orig_w / float(work_w))).astype(np.int64),
            0,
            orig_w - 1,
        )
        work_fg = fg[np.ix_(row_idx, col_idx)]
        if not np.any(work_fg):
            return []
    else:
        work_fg = fg
        work_h, work_w = orig_h, orig_w

    comp = _largest_component_mask(work_fg, np)
    if comp is None:
        return []

    raw_loop_grid = _extract_exterior_loop(comp, np)
    if len(raw_loop_grid) < 3:
        return []

    sx = orig_w / float(work_w)
    sy = orig_h / float(work_h)
    fw = float(orig_w)
    fh = float(orig_h)
    raw_loop: List[Point] = [
        (min(fw, max(0.0, x * sx)), min(fh, max(0.0, y * sy)))
        for x, y in raw_loop_grid
    ]

    max_rdp_points = max(1024, min(4096, max_points * 8))
    if len(raw_loop) > max_rdp_points:
        rdp_input = _uniform_subsample(raw_loop, max_rdp_points)
    else:
        rdp_input = raw_loop

    eps = float(simplify_epsilon)
    eps_cap = float(max(orig_h, orig_w))
    cand = simplify_polygon(rdp_input, epsilon=eps)

    for _ in range(6):
        if len(cand) <= max_points:
            break
        next_eps = min(max(eps * 2.0, 1.0), eps_cap)
        if next_eps == eps:
            break
        eps = next_eps
        cand = simplify_polygon(rdp_input, epsilon=eps)

    if len(cand) > max_points:
        cand = _uniform_subsample(cand, max_points)

    if len(cand) <= max_points and is_simple_polygon(cand):
        return cand

    for _ in range(4):
        eps *= 0.5
        cand = simplify_polygon(rdp_input, epsilon=eps)
        if len(cand) > max_points:
            cand = _uniform_subsample(cand, max_points)
        if len(cand) <= max_points and is_simple_polygon(cand):
            return cand

    if len(raw_loop) <= max_points and is_simple_polygon(raw_loop):
        return raw_loop

    return []
