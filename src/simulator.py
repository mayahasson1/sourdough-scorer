import os
import cv2
import numpy as np
from src.scorer import is_closed_loop, prepare_loaf_cuts


def _resample_polyline(pts: np.ndarray, num_samples: int = 140) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a 2D polyline uniformly by arc length and compute unit tangents/normals."""
    coords = pts.reshape(-1, 2).astype(np.float64)
    diffs = np.diff(coords, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len < 1e-6:
        return coords, np.zeros_like(coords), np.zeros_like(coords)

    s_vals = np.linspace(0.0, total_len, num_samples)
    xs = np.interp(s_vals, cum_len, coords[:, 0])
    ys = np.interp(s_vals, cum_len, coords[:, 1])
    sampled = np.column_stack([xs, ys])

    grads = np.gradient(sampled, axis=0)
    norms = np.hypot(grads[:, 0], grads[:, 1])
    norms = np.where(norms == 0.0, 1.0, norms)
    tangents = grads / norms[:, None]
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    return sampled, tangents, normals


def _warp_decorative_curves(
    decorative: list[dict],
    spine_pts: np.ndarray,
    spine_normals: np.ndarray,
    max_expansion_px: float,
    spread_sigma: float,
) -> list[np.ndarray]:
    """Push decorative score lines outward perpendicular to the expansion cut during oven spring."""
    if max_expansion_px <= 0.5 or len(spine_pts) < 2:
        return [c["points"] for c in decorative]

    n_samples = len(spine_pts)
    s_norm = np.linspace(0.0, 1.0, n_samples)
    envelope = np.sin(np.pi * s_norm) ** 0.85

    warped_list: list[np.ndarray] = []
    for curve in decorative:
        pts = curve["points"].reshape(-1, 2).astype(np.float64)
        new_pts = np.empty_like(pts)
        for idx, p in enumerate(pts):
            deltas = p - spine_pts
            dists = np.hypot(deltas[:, 0], deltas[:, 1])
            nearest = int(np.argmin(dists))
            d = float(dists[nearest])
            n_vec = spine_normals[nearest]
            signed_side = float(np.dot(deltas[nearest], n_vec))
            sign = 1.0 if signed_side >= 0.0 else -1.0

            falloff = np.exp(-(d * d) / (2.0 * spread_sigma * spread_sigma))
            shift = sign * (max_expansion_px * 0.72) * float(envelope[nearest]) * falloff
            new_pts[idx] = p + shift * n_vec

        warped_list.append(np.round(new_pts).astype(np.int32).reshape(-1, 1, 2))

    return warped_list


def _generate_procedural_noise(size: int, sigma: float, seed: int) -> np.ndarray:
    """Create smooth deterministic 2D texture normalized to [0, 1]."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((size, size)).astype(np.float32)
    blurred = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma)
    b_min, b_max = float(blurred.min()), float(blurred.max())
    if b_max - b_min < 1e-6:
        return np.zeros((size, size), dtype=np.float32)
    return (blurred - b_min) / (b_max - b_min)


def render_baked_loaf(
    curves: list[dict],
    canvas_shape: tuple[int, int],
    output_path: str,
    loaf_type: str = "batard",
    margin_ratio: float = 0.82,
    oven_spring: float = 0.65,
    bake_darkness: float = 0.55,
    flour_dusting: float = 0.70,
    ear_direction: str = "right",
    custom_plan: dict | None = None,
) -> None:
    """Simulate a baked sourdough loaf with oven-spring expansion, ear lift, and Maillard crust."""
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
    decorative = plan["decorative"]
    expansion = plan["expansion"]

    canvas = np.full((size, size, 3), (242, 246, 250), dtype=np.float32)

    shadow_mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        shadow_mask,
        (center[0] + 6, center[1] + 12),
        (int(axes[0] * 1.01), int(axes[1] * 1.01)),
        0,
        0,
        360,
        1.0,
        -1,
        cv2.LINE_AA,
    )
    shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=14.0)
    canvas -= shadow_mask[:, :, None] * np.array([38.0, 34.0, 30.0], dtype=np.float32)

    loaf_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(loaf_mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rx, ry = float(axes[0]), float(axes[1])
    norm_r2 = ((xx - center[0]) / rx) ** 2 + ((yy - center[1]) / ry) ** 2
    dome = np.clip(1.0 - 0.55 * norm_r2, 0.35, 1.0)

    light_crust = np.array([68.0, 136.0, 208.0], dtype=np.float32)
    dark_crust = np.array([22.0, 52.0, 118.0], dtype=np.float32)
    base_crust = (1.0 - bake_darkness) * light_crust + bake_darkness * dark_crust

    blister_noise = _generate_procedural_noise(size, sigma=4.5, seed=11)
    crust_rgb = base_crust[None, None, :] * dome[:, :, None]
    crust_rgb += (blister_noise[:, :, None] - 0.5) * 26.0

    flour_macro = _generate_procedural_noise(size, sigma=18.0, seed=23)
    flour_grain = _generate_procedural_noise(size, sigma=1.6, seed=37)
    flour_alpha = np.clip(
        flour_dusting * (0.55 + 0.45 * flour_macro) * (0.75 + 0.35 * flour_grain) * (1.0 - 0.35 * norm_r2),
        0.0,
        0.88,
    )
    flour_color = np.array([232.0, 240.0, 246.0], dtype=np.float32)
    skin_rgb = crust_rgb * (1.0 - flour_alpha[:, :, None]) + flour_color[None, None, :] * flour_alpha[:, :, None]

    # Warp decorative cuts outward cumulatively for each deep expansion slash
    warped_decorative = [c["points"] for c in decorative]
    spine_data: list[tuple[np.ndarray, np.ndarray]] = []
    max_belly_width = float(safe_axes[0]) * 0.24 * oven_spring
    spread_sigma = float(safe_axes[0]) * 0.48

    for exp_curve in expansion:
        s_pts, _, s_normals = _resample_polyline(exp_curve["points"], num_samples=150)
        if len(s_pts) >= 4:
            spine_data.append((s_pts, s_normals))
            temp_curves = [{"points": pts} for pts in warped_decorative]
            warped_decorative = _warp_decorative_curves(
                temp_curves, s_pts, s_normals, max_belly_width, spread_sigma
            )

    dec_mask = np.zeros((size, size), dtype=np.float32)
    dec_thickness = max(2, int(round(2 + 2.5 * oven_spring)))
    for pts in warped_decorative:
        closed = is_closed_loop(pts)
        cv2.polylines(
            dec_mask, [pts], isClosed=closed, color=1.0, thickness=dec_thickness, lineType=cv2.LINE_AA
        )
    dec_mask = cv2.GaussianBlur(dec_mask, (0, 0), sigmaX=0.8)

    exposed_score_color = crust_rgb * 0.92
    skin_rgb = skin_rgb * (1.0 - dec_mask[:, :, None]) + exposed_score_color * dec_mask[:, :, None]

    alpha_loaf = (loaf_mask.astype(np.float32) / 255.0)[:, :, None]
    result = canvas * (1.0 - alpha_loaf) + skin_rgb * alpha_loaf

    # Render Oven-Spring Opened Belly & Lifted Ear for each deep expansion slash
    side = 1.0 if ear_direction == "right" else -1.0
    stretch_tex = _generate_procedural_noise(size, sigma=2.2, seed=53)
    belly_base = np.array([105.0, 178.0, 228.0], dtype=np.float32) * (1.0 - 0.35 * bake_darkness)
    belly_rgb = belly_base[None, None, :] * (0.85 + 0.30 * stretch_tex[:, :, None])
    ear_color = np.array([14.0, 34.0, 88.0], dtype=np.float32)
    hi_color = np.array([120.0, 195.0, 240.0], dtype=np.float32)

    for spine_pts, spine_normals in spine_data:
        n_samples = len(spine_pts)
        s_norm = np.linspace(0.0, 1.0, n_samples)
        envelope = np.sin(np.pi * s_norm) ** 0.85

        belly_widths = np.maximum(2.5, max_belly_width * envelope)
        ear_edge = spine_pts - (0.32 * side * belly_widths)[:, None] * spine_normals
        belly_edge = spine_pts + (1.15 * side * belly_widths)[:, None] * spine_normals

        belly_poly = np.vstack([ear_edge, belly_edge[::-1]]).astype(np.int32).reshape(-1, 1, 2)
        belly_mask = np.zeros((size, size), dtype=np.float32)
        cv2.fillPoly(belly_mask, [belly_poly], 1.0, lineType=cv2.LINE_AA)
        belly_mask = cv2.GaussianBlur(belly_mask, (0, 0), sigmaX=1.1)

        shadow_line_mask = np.zeros((size, size), dtype=np.float32)
        shadow_pts = np.round(ear_edge + (0.16 * side * belly_widths)[:, None] * spine_normals).astype(np.int32)
        cv2.polylines(
            shadow_line_mask,
            [shadow_pts.reshape(-1, 1, 2)],
            isClosed=False,
            color=1.0,
            thickness=max(3, int(round(3 + 6 * oven_spring))),
            lineType=cv2.LINE_AA,
        )
        shadow_line_mask = cv2.GaussianBlur(shadow_line_mask, (0, 0), sigmaX=3.2) * belly_mask
        local_belly = belly_rgb * (1.0 - 0.42 * shadow_line_mask[:, :, None])

        result = result * (1.0 - belly_mask[:, :, None]) + local_belly * belly_mask[:, :, None]

        ear_pts = np.round(ear_edge).astype(np.int32).reshape(-1, 1, 2)
        ear_crest_mask = np.zeros((size, size), dtype=np.float32)
        ear_thick = max(2, int(round(2.5 + 3.5 * oven_spring)))
        cv2.polylines(
            ear_crest_mask, [ear_pts], isClosed=False, color=1.0, thickness=ear_thick, lineType=cv2.LINE_AA
        )
        ear_crest_mask = cv2.GaussianBlur(ear_crest_mask, (0, 0), sigmaX=0.7)
        result = result * (1.0 - ear_crest_mask[:, :, None]) + ear_color[None, None, :] * ear_crest_mask[:, :, None]

        highlight_pts = np.round(ear_edge - (1.5 * side) * spine_normals).astype(np.int32).reshape(-1, 1, 2)
        hi_mask = np.zeros((size, size), dtype=np.float32)
        cv2.polylines(hi_mask, [highlight_pts], isClosed=False, color=0.55, thickness=1, lineType=cv2.LINE_AA)
        result = result * (1.0 - hi_mask[:, :, None]) + hi_color[None, None, :] * hi_mask[:, :, None]

    final_img = np.clip(result, 0, 255).astype(np.uint8)

    cv2.putText(
        final_img,
        f"Baked Preview: {loaf_key.upper()} | Oven Spring: {int(oven_spring * 100)}% | Bake: {int(bake_darkness * 100)}%",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (75, 65, 55),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, final_img)