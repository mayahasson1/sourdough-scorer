import math
import os
import cv2
import numpy as np
import pymupdf


def _draw_dashed_ellipse(
    canvas: np.ndarray,
    center: tuple[int, int],
    axes: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    segments: int = 72,
) -> None:
    """Draw a dashed ellipse representing the inner safe-scoring boundary."""
    cx, cy = center
    rx, ry = axes
    angles = np.linspace(0, 2 * math.pi, segments + 1)
    for i in range(0, segments, 2):
        pt1 = (
            int(round(cx + rx * math.cos(angles[i]))),
            int(round(cy + ry * math.sin(angles[i]))),
        )
        pt2 = (
            int(round(cx + rx * math.cos(angles[i + 1]))),
            int(round(cy + ry * math.sin(angles[i + 1]))),
        )
        cv2.line(canvas, pt1, pt2, color, thickness, cv2.LINE_AA)


def _draw_dashed_polyline(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
    is_closed: bool = False,
    dash_len: float = 8.0,
) -> None:
    """Draw a dashed polyline for upcoming cuts in step-by-step baker mode."""
    coords = pts.reshape(-1, 2).astype(np.float64)
    if len(coords) < 2:
        return
    if is_closed:
        coords = np.vstack([coords, coords[0]])

    for i in range(len(coords) - 1):
        p1, p2 = coords[i], coords[i + 1]
        seg_len = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if seg_len < 1e-3:
            continue
        steps = max(1, int(seg_len // dash_len))
        for s in range(0, steps, 2):
            t1 = s / steps
            t2 = min(1.0, (s + 0.65) / steps)
            a = np.round(p1 + t1 * (p2 - p1)).astype(np.int32)
            b = np.round(p1 + t2 * (p2 - p1)).astype(np.int32)
            cv2.line(canvas, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)


def _draw_direction_arrow(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    is_closed: bool = False,
    arrow_len: float = 10.0,
) -> None:
    """Draw a directional arrowhead showing blade travel direction."""
    coords = pts.reshape(-1, 2).astype(np.float64)
    if len(coords) < 2:
        return

    if is_closed and len(coords) >= 4:
        idx = len(coords) // 4
        tip = coords[idx]
        prev = coords[idx - 1]
    else:
        tip = coords[-1]
        prev = coords[0]
        for k in range(len(coords) - 2, -1, -1):
            if np.hypot(tip[0] - coords[k][0], tip[1] - coords[k][1]) >= 8.0:
                prev = coords[k]
                break

    vec = tip - prev
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-4:
        return
    u = vec / norm
    perp = np.array([-u[1], u[0]])

    base = tip - u * arrow_len
    left = base + perp * (arrow_len * 0.48)
    right = base - perp * (arrow_len * 0.48)
    tri = np.round(np.array([tip, left, right])).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [tri], color, lineType=cv2.LINE_AA)


def _project_curves_to_loaf(
    curves: list[dict],
    center: tuple[int, int],
    safe_axes: tuple[int, int],
) -> list[dict]:
    """Uniformly scale and center extracted curves inside the safe loaf ellipse."""
    all_pts = np.vstack([c["points"].reshape(-1, 2) for c in curves])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)

    src_cx = (float(min_x) + float(max_x)) / 2.0
    src_cy = (float(min_y) + float(max_y)) / 2.0
    half_w = max((float(max_x) - float(min_x)) / 2.0, 1.0)
    half_h = max((float(max_y) - float(min_y)) / 2.0, 1.0)

    safe_rx, safe_ry = safe_axes
    scale = 0.94 / math.hypot(half_w / safe_rx, half_h / safe_ry)

    cx, cy = center
    projected: list[dict] = []
    for curve in curves:
        pts = curve["points"].reshape(-1, 2).astype(np.float64)
        mapped = np.round((pts - np.array([src_cx, src_cy])) * scale + np.array([cx, cy]))
        projected.append(
            {
                "points": mapped.astype(np.int32).reshape(-1, 1, 2),
                "length": curve["length"] * scale,
            }
        )
    return projected


def is_closed_loop(pts: np.ndarray, tol: float = 18.0) -> bool:
    """Return True if a polyline's endpoints meet."""
    if len(pts) < 4:
        return False
    start = pts[0][0].astype(np.float64)
    end = pts[-1][0].astype(np.float64)
    return float(np.linalg.norm(start - end)) <= tol


def _mean_normalized_radius(
    pts: np.ndarray,
    center: tuple[int, int],
    safe_axes: tuple[int, int],
) -> float:
    """Measure how close a curve lies to the loaf center (0 = dead center, 1 = safe margin)."""
    coords = pts.reshape(-1, 2).astype(np.float64)
    cx, cy = center
    rx, ry = safe_axes
    norm_r = np.hypot((coords[:, 0] - cx) / rx, (coords[:, 1] - cy) / ry)
    return float(np.mean(norm_r))


def _build_spine_segments(
    expansion_curves: list[dict],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Collect start and end vertices of all segments forming the deep expansion cut."""
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    for curve in expansion_curves:
        pts = curve["points"].reshape(-1, 2).astype(np.float64)
        if len(pts) >= 2:
            starts.append(pts[:-1])
            ends.append(pts[1:])
    if not starts:
        return None
    return np.vstack(starts), np.vstack(ends)


def _min_distance_to_segments(
    pt: np.ndarray,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
) -> float:
    """Compute exact shortest Euclidean distance from a 2D point to polyline segments."""
    p = pt.astype(np.float64)
    ab = seg_ends - seg_starts
    ab_len_sq = np.sum(ab * ab, axis=1)
    safe_len_sq = np.where(ab_len_sq == 0.0, 1.0, ab_len_sq)

    ap = p - seg_starts
    t = np.clip(np.sum(ap * ab, axis=1) / safe_len_sq, 0.0, 1.0)
    closest = seg_starts + t[:, None] * ab
    dists = np.hypot(p[0] - closest[:, 0], p[1] - closest[:, 1])
    return float(np.min(dists))


def _normalize_cut_direction(
    pts: np.ndarray,
    cut_type: str,
    center: tuple[int, int],
    spine_segments: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Enforce ergonomic blade direction: top-down for deep cuts, outer-in for shallow."""
    if len(pts) < 2:
        return pts

    p_start = pts[0][0]
    p_end = pts[-1][0]

    if cut_type == "deep":
        if p_start[1] > p_end[1] + 3 or (
            abs(int(p_start[1]) - int(p_end[1])) <= 3 and p_start[0] > p_end[0]
        ):
            return pts[::-1]
        return pts

    if is_closed_loop(pts):
        top_idx = int(np.argmin(pts[:, 0, 1]))
        return np.roll(pts, -top_idx, axis=0)

    if spine_segments is not None:
        seg_starts, seg_ends = spine_segments
        d_start = _min_distance_to_segments(p_start, seg_starts, seg_ends)
        d_end = _min_distance_to_segments(p_end, seg_starts, seg_ends)
        if abs(d_end - d_start) > 3.0:
            return pts[::-1] if d_end > d_start else pts
        if p_start[1] > p_end[1] + 3:
            return pts[::-1]
        return pts

    cx, cy = center
    d_start = math.hypot(float(p_start[0]) - cx, float(p_start[1]) - cy)
    d_end = math.hypot(float(p_end[0]) - cx, float(p_end[1]) - cy)
    if abs(d_end - d_start) > 3.0:
        return pts[::-1] if d_end > d_start else pts
    if p_start[1] > p_end[1] + 3:
        return pts[::-1]
    return pts


def prepare_loaf_cuts(
    curves: list[dict],
    canvas_shape: tuple[int, int],
    loaf_type: str = "batard",
    margin_ratio: float = 0.82,
) -> dict:
    """Project, classify, and direction-normalize curves onto loaf geometry."""
    if not curves:
        raise ValueError("No valid curves detected to generate a scoring guide.")

    loaf_key = loaf_type.strip().lower()
    if loaf_key not in {"boule", "batard"}:
        raise ValueError("loaf_type must be either 'boule' or 'batard'.")

    size = max(canvas_shape[0], canvas_shape[1], 650)
    center = (size // 2, size // 2 + 15)

    if loaf_key == "boule":
        axes = (int(size * 0.40), int(size * 0.40))
    else:
        axes = (int(size * 0.29), int(size * 0.42))

    safe_axes = (int(axes[0] * margin_ratio), int(axes[1] * margin_ratio))
    fitted_curves = _project_curves_to_loaf(curves, center, safe_axes)

    interior_open = [
        c
        for c in fitted_curves
        if not is_closed_loop(c["points"])
        and _mean_normalized_radius(c["points"], center, safe_axes) < 0.58
    ]

    if interior_open:
        primary_spine = max(
            interior_open,
            key=lambda c: c["length"]
            * (1.0 - 0.65 * _mean_normalized_radius(c["points"], center, safe_axes)),
        )
        expansion = [primary_spine]
        decorative = [c for c in fitted_curves if c is not primary_spine]
    else:
        expansion = []
        decorative = list(fitted_curves)

    spine_segments = _build_spine_segments(expansion)
    decorative.sort(key=lambda c: int(np.min(c["points"][:, 0, 1])))

    norm_decorative: list[dict] = []
    for c in decorative:
        pts = _normalize_cut_direction(
            c["points"], "shallow", center, spine_segments=spine_segments
        )
        norm_decorative.append({"points": pts, "length": c["length"]})

    norm_expansion: list[dict] = []
    for c in expansion:
        pts = _normalize_cut_direction(
            c["points"], "deep", center, spine_segments=spine_segments
        )
        norm_expansion.append({"points": pts, "length": c["length"]})

    ordered_cuts = [(c, "shallow") for c in norm_decorative] + [
        (c, "deep") for c in norm_expansion
    ]

    return {
        "loaf_key": loaf_key,
        "size": size,
        "center": center,
        "axes": axes,
        "safe_axes": safe_axes,
        "margin_ratio": margin_ratio,
        "decorative": norm_decorative,
        "expansion": norm_expansion,
        "ordered_cuts": ordered_cuts,
    }


def apply_cut_overrides(base_plan: dict, override_rows: list[dict]) -> dict:
    """Apply user edits (active toggle, cut type, direction reversal, ordering) to a loaf plan."""
    base_cuts = base_plan["ordered_cuts"]
    enriched: list[tuple[int, int, dict, str]] = []

    for row in override_rows:
        orig_idx = int(row["id"]) - 1
        if not row.get("active", True) or orig_idx < 0 or orig_idx >= len(base_cuts):
            continue

        orig_curve, _ = base_cuts[orig_idx]
        pts = orig_curve["points"].copy()
        if row.get("reverse", False):
            pts = pts[::-1]

        cut_type = "deep" if str(row.get("cut_type", "")).startswith("Deep") else "shallow"
        order_val = int(row.get("order", orig_idx + 1))
        enriched.append(
            (order_val, orig_idx, {"points": pts, "length": orig_curve["length"]}, cut_type)
        )

    enriched.sort(key=lambda item: (item[0], item[1]))

    ordered_cuts = [(curve, c_type) for _, _, curve, c_type in enriched]
    decorative = [curve for curve, c_type in ordered_cuts if c_type == "shallow"]
    expansion = [curve for curve, c_type in ordered_cuts if c_type == "deep"]

    return {
        "loaf_key": base_plan["loaf_key"],
        "size": base_plan["size"],
        "center": base_plan["center"],
        "axes": base_plan["axes"],
        "safe_axes": base_plan["safe_axes"],
        "margin_ratio": base_plan.get("margin_ratio", 0.82),
        "decorative": decorative,
        "expansion": expansion,
        "ordered_cuts": ordered_cuts,
    }


def render_scoring_guide(
    curves: list[dict],
    canvas_shape: tuple[int, int],
    output_path: str,
    loaf_type: str = "batard",
    margin_ratio: float = 0.82,
    custom_plan: dict | None = None,
) -> None:
    """Project curves onto a Boule/Batard template, normalize direction, and render guide."""
    plan = (
        custom_plan
        if custom_plan is not None
        else prepare_loaf_cuts(curves, canvas_shape, loaf_type, margin_ratio)
    )
    size = plan["size"]
    center = plan["center"]
    axes = plan["axes"]
    safe_axes = plan["safe_axes"]
    loaf_key = plan["loaf_key"]
    ordered_cuts = plan["ordered_cuts"]

    if not ordered_cuts:
        raise ValueError("At least one active cut is required to render the scoring guide.")

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)

    cv2.ellipse(canvas, center, axes, 0, 0, 360, (236, 244, 249), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, center, axes, 0, 0, 360, (110, 145, 180), 3, cv2.LINE_AA)
    _draw_dashed_ellipse(canvas, center, safe_axes, (150, 165, 180), thickness=1)

    deep_indices: list[str] = []
    for idx, (curve, cut_type) in enumerate(ordered_cuts, start=1):
        pts = curve["points"]
        closed = (cut_type == "shallow") and is_closed_loop(pts)

        if cut_type == "shallow":
            color = (220, 110, 20)
            thickness = 2
        else:
            color = (30, 30, 230)
            thickness = 4
            deep_indices.append(f"#{idx}")

        cv2.polylines(
            canvas, [pts], isClosed=closed, color=color, thickness=thickness, lineType=cv2.LINE_AA
        )
        _draw_direction_arrow(canvas, pts, color, is_closed=closed, arrow_len=10.0)

        start_x, start_y = int(pts[0][0][0]), int(pts[0][0][1])
        cv2.circle(canvas, (start_x, start_y), 11, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(idx),
            (start_x - 6 if idx < 10 else start_x - 10, start_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    deep_label = ", ".join(deep_indices) if deep_indices else "None"
    cv2.putText(
        canvas,
        f"Loaf: {loaf_key.upper()} | Dashed line: Safe scoring margin ({int(margin_ratio * 100)}%)",
        (14, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Blue: Shallow decorative cuts (90 deg, arrow = blade direction)",
        (14, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 110, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Red ({deep_label}): Deep expansion slash (35 deg)",
        (14, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (30, 30, 230),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)


def render_step_by_step_frame(
    plan: dict,
    step_index: int,
    output_path: str,
    width_cm: float = 16.0,
    length_cm: float = 25.0,
) -> dict:
    """Render a high-contrast single-step visual guide and return physical cut metadata."""
    ordered_cuts = plan["ordered_cuts"]
    if not ordered_cuts:
        raise ValueError("At least one active cut is required for Baker Mode.")

    total_steps = len(ordered_cuts)
    idx = max(0, min(step_index, total_steps - 1))

    size = plan["size"]
    center = plan["center"]
    axes = plan["axes"]
    safe_axes = plan["safe_axes"]
    loaf_key = plan["loaf_key"]

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    cv2.ellipse(canvas, center, axes, 0, 0, 360, (240, 246, 250), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, center, axes, 0, 0, 360, (125, 155, 185), 3, cv2.LINE_AA)
    _draw_dashed_ellipse(canvas, center, safe_axes, (175, 188, 200), thickness=1)

    # 1. Draw completed cuts (muted slate) and upcoming cuts (faint dashed)
    for k, (curve, cut_type) in enumerate(ordered_cuts):
        if k == idx:
            continue
        pts = curve["points"]
        closed = (cut_type == "shallow") and is_closed_loop(pts)
        if k < idx:
            cv2.polylines(
                canvas, [pts], isClosed=closed, color=(155, 170, 182), thickness=2, lineType=cv2.LINE_AA
            )
        else:
            _draw_dashed_polyline(
                canvas, pts, color=(190, 202, 212), thickness=1, is_closed=closed, dash_len=9.0
            )

    # 2. Highlight active cut with glow halo, bold stroke, large start marker & direction arrow
    active_curve, active_type = ordered_cuts[idx]
    pts = active_curve["points"]
    closed = (active_type == "shallow") and is_closed_loop(pts)

    if active_type == "deep":
        main_color = (25, 25, 230)
        halo_color = (180, 185, 255)
        stroke_thick = 5
    else:
        main_color = (225, 105, 15)
        halo_color = (255, 215, 175)
        stroke_thick = 4

    cv2.polylines(
        canvas, [pts], isClosed=closed, color=halo_color, thickness=stroke_thick + 8, lineType=cv2.LINE_AA
    )
    cv2.polylines(
        canvas, [pts], isClosed=closed, color=main_color, thickness=stroke_thick, lineType=cv2.LINE_AA
    )
    _draw_direction_arrow(canvas, pts, main_color, is_closed=closed, arrow_len=15.0)

    start_x, start_y = int(pts[0][0][0]), int(pts[0][0][1])
    cv2.circle(canvas, (start_x, start_y), 19, halo_color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (start_x, start_y), 14, main_color, -1, cv2.LINE_AA)
    step_num = idx + 1
    cv2.putText(
        canvas,
        str(step_num),
        (start_x - 6 if step_num < 10 else start_x - 11, start_y + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        f"BAKER MODE | {loaf_key.upper()} ({width_cm:.1f} x {length_cm:.1f} cm) | Step {step_num} of {total_steps}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (55, 65, 75),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Solid Gray: Done | Dashed: Upcoming | Highlighted: Current Cut",
        (14, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (100, 110, 120),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)

    # Compute physical cut length in cm and human-readable direction
    coords = pts.reshape(-1, 2).astype(np.float64)
    cm_per_px_x = (width_cm / 2.0) / max(float(axes[0]), 1.0)
    cm_per_px_y = (length_cm / 2.0) / max(float(axes[1]), 1.0)
    if len(coords) >= 2:
        diffs = np.diff(coords, axis=0)
        phys_len_cm = float(np.sum(np.hypot(diffs[:, 0] * cm_per_px_x, diffs[:, 1] * cm_per_px_y)))
    else:
        phys_len_cm = 0.0

    if closed:
        direction_text = "Continuous Closed Loop"
    else:
        dx = float(coords[-1][0] - coords[0][0])
        dy = float(coords[-1][1] - coords[0][1])
        v_dir = "Top-to-Bottom" if dy > 10 else ("Bottom-to-Top" if dy < -10 else "")
        h_dir = "Left-to-Right" if dx > 10 else ("Right-to-Left" if dx < -10 else "")
        parts = [p for p in (v_dir, h_dir) if p]
        direction_text = " & ".join(parts) if parts else "Short Tap / Score"

    return {
        "step_num": step_num,
        "total_steps": total_steps,
        "cut_type": active_type,
        "is_closed": closed,
        "length_cm": phys_len_cm,
        "direction_text": direction_text,
    }


def export_printable_stencil_pdf(
    plan: dict,
    output_pdf_path: str,
    width_cm: float = 16.0,
    length_cm: float = 25.0,
) -> None:
    """Export an exact 1:1 physical-scale A4 PDF stencil with a 10 cm calibration ruler."""
    ordered_cuts = plan["ordered_cuts"]
    if not ordered_cuts:
        raise ValueError("At least one active cut is required to export a stencil.")

    pt_per_cm = 72.0 / 2.54  # Exact PostScript points per centimeter
    page_w = 21.0 * pt_per_cm  # A4 width (595.28 pt)
    page_h = 29.7 * pt_per_cm  # A4 height (841.89 pt)

    doc = pymupdf.open()
    page = doc.new_page(width=page_w, height=page_h)

    loaf_key = plan["loaf_key"]
    margin_ratio = plan.get("margin_ratio", 0.82)

    # Header instructions
    page.insert_text(
        pymupdf.Point(1.5 * pt_per_cm, 1.4 * pt_per_cm),
        f"Sourdough Scorer — 1:1 Physical Stencil ({loaf_key.upper()}: {width_cm:.1f} cm x {length_cm:.1f} cm)",
        fontsize=12,
        color=(0.15, 0.15, 0.15),
    )
    page.insert_text(
        pymupdf.Point(1.5 * pt_per_cm, 1.95 * pt_per_cm),
        "PRINT AT 100% / ACTUAL SIZE (disable 'Fit to Page'). Verify with the 10 cm ruler below.",
        fontsize=9,
        color=(0.35, 0.35, 0.35),
    )

    # Draw 10 cm calibration ruler at top
    ruler_x0 = 1.5 * pt_per_cm
    ruler_y = 2.65 * pt_per_cm
    shape = page.new_shape()
    shape.draw_line(
        pymupdf.Point(ruler_x0, ruler_y),
        pymupdf.Point(ruler_x0 + 10.0 * pt_per_cm, ruler_y),
    )
    for cm_tick in range(11):
        tx = ruler_x0 + cm_tick * pt_per_cm
        tick_h = 7.0 if cm_tick % 5 == 0 else 4.0
        shape.draw_line(pymupdf.Point(tx, ruler_y - tick_h), pymupdf.Point(tx, ruler_y + tick_h))
    shape.finish(color=(0.2, 0.2, 0.2), width=0.9)
    shape.commit()

    for cm_tick in (0, 5, 10):
        page.insert_text(
            pymupdf.Point(ruler_x0 + cm_tick * pt_per_cm - 4, ruler_y + 16),
            f"{cm_tick}cm",
            fontsize=8,
            color=(0.25, 0.25, 0.25),
        )

    # Loaf center and physical radii in points
    loaf_cx = page_w / 2.0
    loaf_cy = page_h / 2.0 + 1.2 * pt_per_cm
    rx_pt = (width_cm / 2.0) * pt_per_cm
    ry_pt = (length_cm / 2.0) * pt_per_cm

    # Outer loaf contour (1:1 scale)
    shape = page.new_shape()
    outer_rect = pymupdf.Rect(loaf_cx - rx_pt, loaf_cy - ry_pt, loaf_cx + rx_pt, loaf_cy + ry_pt)
    shape.draw_oval(outer_rect)
    shape.finish(color=(0.35, 0.45, 0.55), fill=(0.96, 0.98, 0.99), width=1.6)
    shape.commit()

    # Safe margin dashed ellipse
    safe_rx_pt = rx_pt * margin_ratio
    safe_ry_pt = ry_pt * margin_ratio
    shape = page.new_shape()
    safe_rect = pymupdf.Rect(
        loaf_cx - safe_rx_pt, loaf_cy - safe_ry_pt, loaf_cx + safe_rx_pt, loaf_cy + safe_ry_pt
    )
    shape.draw_oval(safe_rect)
    shape.finish(color=(0.55, 0.62, 0.68), width=0.8, dashes="[4 4] 0")
    shape.commit()

    # Map normalized plan coordinates to 1:1 physical points
    cx_px, cy_px = plan["center"]
    rx_px, ry_px = float(plan["axes"][0]), float(plan["axes"][1])

    def _to_pdf_pt(px_pt: np.ndarray) -> pymupdf.Point:
        nx = (float(px_pt[0]) - cx_px) / max(rx_px, 1.0)
        ny = (float(px_pt[1]) - cy_px) / max(ry_px, 1.0)
        return pymupdf.Point(loaf_cx + nx * rx_pt, loaf_cy + ny * ry_pt)

    for idx, (curve, cut_type) in enumerate(ordered_cuts, start=1):
        pts = curve["points"].reshape(-1, 2)
        if len(pts) < 2:
            continue
        closed = (cut_type == "shallow") and is_closed_loop(curve["points"])
        pdf_pts = [_to_pdf_pt(p) for p in pts]
        if closed:
            pdf_pts.append(pdf_pts[0])

        is_deep = cut_type == "deep"
        stroke_col = (0.85, 0.12, 0.12) if is_deep else (0.10, 0.42, 0.82)
        stroke_w = 2.4 if is_deep else 1.2

        shape = page.new_shape()
        shape.draw_polyline(pdf_pts)
        shape.finish(color=stroke_col, width=stroke_w)
        shape.commit()

        # Start badge
        start_pt = pdf_pts[0]
        shape = page.new_shape()
        shape.draw_circle(start_pt, 7.5)
        shape.finish(color=stroke_col, fill=stroke_col)
        shape.commit()

        page.insert_text(
            pymupdf.Point(start_pt.x - (3.0 if idx < 10 else 5.5), start_pt.y + 3.0),
            str(idx),
            fontsize=7.5,
            color=(1.0, 1.0, 1.0),
        )

    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    doc.save(output_pdf_path)
    doc.close()