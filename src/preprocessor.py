import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps
from skimage.morphology import skeletonize


def _load_grayscale(input_path: str) -> np.ndarray:
    """Load a raster image (respecting phone EXIF orientation) or render a PDF page."""
    if input_path.lower().endswith(".pdf"):
        doc = pymupdf.open(input_path)
        if len(doc) == 0:
            raise ValueError(f"PDF file has no pages: {input_path}")
        pix = doc[0].get_pixmap(dpi=200, colorspace=pymupdf.csGRAY, alpha=False)
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)

    with Image.open(input_path) as img:
        oriented = ImageOps.exif_transpose(img).convert("L")
        return np.array(oriented, dtype=np.uint8)


def _apply_rotation_and_crop(
    gray: np.ndarray,
    rotate_deg: int = 0,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Rotate image by 90-degree increments and trim outer margins (top, bottom, left, right)."""
    rot = rotate_deg % 360
    if rot == 90:
        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        gray = cv2.rotate(gray, cv2.ROTATE_180)
    elif rot == 270:
        gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

    top_f, bottom_f, left_f, right_f = crop_margins
    # Clamp margins so at least 15% of width and height always remain
    if top_f + bottom_f > 0.85:
        scale = 0.85 / (top_f + bottom_f)
        top_f *= scale
        bottom_f *= scale
    if left_f + right_f > 0.85:
        scale = 0.85 / (left_f + right_f)
        left_f *= scale
        right_f *= scale

    h, w = gray.shape
    y0 = int(round(h * top_f))
    y1 = max(y0 + 10, int(round(h * (1.0 - bottom_f))))
    x0 = int(round(w * left_f))
    x1 = max(x0 + 10, int(round(w * (1.0 - right_f))))
    return gray[y0:y1, x0:x1]


def _normalize_paper_lighting(gray: np.ndarray) -> np.ndarray:
    """Remove uneven shadows and paper grain via background illumination division."""
    sigma = max(gray.shape) / 16.0
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    flattened = cv2.divide(gray, background, scale=255)
    return cv2.medianBlur(flattened, 3)


def _keep_only_main_artwork(binary: np.ndarray, min_speckle_area: int = 20) -> np.ndarray:
    """Keep the largest connected drawing and any strokes inside its filled silhouette."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_idx = int(np.argmax(areas)) + 1
    main_comp = (labels == main_idx).astype(np.uint8) * 255

    closed_main = cv2.morphologyEx(
        main_comp,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    padded = cv2.copyMakeBorder(closed_main, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 128)
    silhouette = np.where(flood[2:-2, 2:-2] == 128, 0, 255).astype(np.uint8)
    silhouette = cv2.dilate(
        silhouette, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    cleaned = main_comp.copy()
    h, w = binary.shape
    for label_id in range(1, num_labels):
        if label_id == main_idx:
            continue
        x, y, cw, ch, area = stats[label_id]
        if area < min_speckle_area:
            continue
        cx = min(max(int(round(x + cw / 2.0)), 0), w - 1)
        cy = min(max(int(round(y + ch / 2.0)), 0), h - 1)
        if silhouette[cy, cx] > 0:
            cleaned[labels == label_id] = 255

    return cleaned


def _fill_tiny_holes(mask: np.ndarray, max_hole_area: int = 200) -> np.ndarray:
    """Fill narrow enclosed gaps inside double-walled stems so they skeletonize cleanly."""
    inv = cv2.bitwise_not(mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    filled = mask.copy()
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] <= max_hole_area:
            filled[labels == label_id] = 255
    return filled


def preprocess_input_image(
    image_path: str,
    max_dim: int = 900,
    input_mode: str = "digital",
    rotate_deg: int = 0,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ink_sensitivity: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (prepared_grayscale, 1px_skeleton) for either digital art or phone sketch photos."""
    gray = _load_grayscale(image_path)
    gray = _apply_rotation_and_crop(gray, rotate_deg=rotate_deg, crop_margins=crop_margins)

    h, w = gray.shape
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    if input_mode == "photo":
        prepared = _normalize_paper_lighting(gray)
        block_size = 31
        c_val = int(ink_sensitivity)
        min_speckle = 35
    else:
        prepared = gray
        block_size = 25
        c_val = 12
        min_speckle = 20

    binary = cv2.adaptiveThreshold(
        prepared,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block_size,
        C=c_val,
    )

    artwork = _keep_only_main_artwork(binary, min_speckle_area=min_speckle)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bridged = cv2.morphologyEx(artwork, cv2.MORPH_CLOSE, close_kernel)
    solid = _fill_tiny_holes(bridged)

    skeleton_bool = skeletonize(solid > 0)
    skeleton = (skeleton_bool.astype(np.uint8)) * 255
    return prepared, skeleton


def load_and_skeletonize(
    image_path: str,
    max_dim: int = 900,
    input_mode: str = "digital",
    rotate_deg: int = 0,
    crop_margins: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ink_sensitivity: int = 12,
) -> np.ndarray:
    """Load an image/PDF and extract its 1-pixel morphological skeleton."""
    _, skeleton = preprocess_input_image(
        image_path=image_path,
        max_dim=max_dim,
        input_mode=input_mode,
        rotate_deg=rotate_deg,
        crop_margins=crop_margins,
        ink_sensitivity=ink_sensitivity,
    )
    return skeleton