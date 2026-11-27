import cv2
import numpy as np


def _trace_ordered_paths(branches_mask: np.ndarray) -> list[np.ndarray]:
    """Trace 1-pixel connected components into ordered (N, 2) coordinate arrays."""
    num_labels, labels = cv2.connectedComponents(branches_mask, connectivity=8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    paths: list[np.ndarray] = []

    for label_id in range(1, num_labels):
        comp = (labels == label_id).astype(np.uint8)
        ys, xs = np.where(comp > 0)
        if len(xs) < 2:
            continue

        neighbor_counts = cv2.filter2D(comp, -1, kernel) * comp
        endpoints = np.argwhere((comp > 0) & (neighbor_counts == 1))

        if len(endpoints) > 0:
            start_y, start_x = int(endpoints[0][0]), int(endpoints[0][1])
        else:
            start_y, start_x = int(ys[0]), int(xs[0])

        unvisited = set(zip(xs.tolist(), ys.tolist()))
        ordered = [(start_x, start_y)]
        unvisited.remove((start_x, start_y))

        curr_x, curr_y = start_x, start_y
        while unvisited:
            next_pt = None
            for dx, dy in [
                (0, -1), (0, 1), (-1, 0), (1, 0),
                (-1, -1), (1, -1), (-1, 1), (1, 1),
            ]:
                cand = (curr_x + dx, curr_y + dy)
                if cand in unvisited:
                    next_pt = cand
                    break
            if next_pt is None:
                break
            ordered.append(next_pt)
            unvisited.remove(next_pt)
            curr_x, curr_y = next_pt

        if len(ordered) >= 2:
            paths.append(np.array(ordered, dtype=np.int32))

    return paths


def _endpoint_tangent(pts: np.ndarray, at_start: bool) -> np.ndarray | None:
    """Compute an outward unit direction vector at either end of a polyline."""
    step = min(8, len(pts) - 1)
    if step < 1:
        return None
    if at_start:
        vec = pts[0].astype(np.float64) - pts[step].astype(np.float64)
    else:
        vec = pts[-1].astype(np.float64) - pts[-1 - step].astype(np.float64)

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return None
    return vec / norm


def _merge_collinear_paths(
    paths: list[np.ndarray],
    max_gap: float = 9.0,
    cos_threshold: float = -0.82,
) -> list[np.ndarray]:
    """Re-stitch branch pairs that continue straight across a removed junction."""
    merged = [p.copy() for p in paths]

    while True:
        best_pair = None
        best_dot = 1.0

        for i in range(len(merged)):
            for end_i in (0, 1):
                pt_i = merged[i][0] if end_i == 0 else merged[i][-1]
                vec_i = _endpoint_tangent(merged[i], at_start=(end_i == 0))
                if vec_i is None:
                    continue

                for j in range(i + 1, len(merged)):
                    for end_j in (0, 1):
                        pt_j = merged[j][0] if end_j == 0 else merged[j][-1]
                        if np.linalg.norm(pt_i - pt_j) > max_gap:
                            continue

                        vec_j = _endpoint_tangent(merged[j], at_start=(end_j == 0))
                        if vec_j is None:
                            continue

                        dot = float(np.dot(vec_i, vec_j))
                        if dot <= cos_threshold and dot < best_dot:
                            best_dot = dot
                            best_pair = (i, end_i, j, end_j)

        if best_pair is None:
            break

        i, end_i, j, end_j = best_pair
        p_i = merged[i][::-1] if end_i == 0 else merged[i]
        p_j = merged[j][::-1] if end_j == 1 else merged[j]
        combined = np.vstack([p_i, p_j])

        for idx in sorted((i, j), reverse=True):
            merged.pop(idx)
        merged.append(combined)

    return merged


def extract_simplified_curves(
    skeleton: np.ndarray,
    min_length: float = 30.0,
    epsilon_ratio: float = 0.005,
) -> list[dict]:
    """Decompose skeleton at junctions, merge collinear stems, and smoothly simplify."""
    skel_bin = (skeleton > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbor_counts = cv2.filter2D(skel_bin, -1, kernel) * skel_bin

    branches = skel_bin.copy()
    branches[neighbor_counts >= 3] = 0

    raw_paths = _trace_ordered_paths(branches)
    stitched_paths = _merge_collinear_paths(raw_paths)

    curves: list[dict] = []
    for path in stitched_paths:
        contour = path.reshape(-1, 1, 2)
        length = cv2.arcLength(contour, closed=False)
        if length < min_length:
            continue

        epsilon = epsilon_ratio * length
        approx = cv2.approxPolyDP(contour, epsilon, closed=False)
        curves.append(
            {
                "points": approx,
                "length": float(length),
            }
        )

    return curves
