from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ISO/IEC 7810 ID-1 card nominal dimensions (mm)
ID1_CARD_LONG_MM = 85.60
ID1_CARD_SHORT_MM = 53.98

# (label, value_egp, nominal_mm, min_mm, max_mm, BGR color)
DENOMINATION_BINS: List[Tuple[str, float, float, float, float, Tuple[int, int, int]]] = [
    ("25 PT", 0.25, 21.0, 19.8, 22.0, (255, 180, 0)),
    ("50 PT", 0.50, 23.0, 22.0, 24.0, (0, 165, 255)),
    ("1 EGP", 1.00, 25.0, 24.0, 26.5, (40, 200, 40)),
]

LEGACY_50PT_COLOR = (0, 220, 255)
UNKNOWN_COLOR = (160, 160, 160)


@dataclass
class CoinResult:
    x: float
    y: float
    r: float
    diameter_mm: float
    label: str
    value_egp: float
    color: Tuple[int, int, int]
    sat_delta: Optional[float] = None
    is_ref: bool = False


def resize_for_processing(
    image: np.ndarray, max_dim: int = 1200
) -> Tuple[np.ndarray, float]:
    """Downscale large phone photos so Hough parameters stay predictable and fast."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy(), 1.0
    scale = max_dim / float(largest)
    resized = cv2.resize(
        image,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _find_card_in_mask(
    mask: np.ndarray,
    img_area: float,
    expected_ratio: float,
    card_long_mm: float,
    card_short_mm: float,
    aspect_tol: float = 0.20,
    min_rect: float = 0.84,
) -> Tuple[Optional[float], Optional[np.ndarray], float]:
    """Score valid card-shaped external contours in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    best_score = float("inf")
    best_px_per_mm: Optional[float] = None
    best_box: Optional[np.ndarray] = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.02 * img_area or area > 0.70 * img_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if min(rw, rh) <= 0:
            continue

        long_px, short_px = max(rw, rh), min(rw, rh)
        rectangularity = area / (long_px * short_px)
        # Reject circles (pi/4 ~= 0.785) and irregular blobs
        if rectangularity < min_rect:
            continue

        ratio = long_px / short_px
        ratio_err = abs(ratio - expected_ratio) / expected_ratio
        if ratio_err > aspect_tol:
            continue

        score = ratio_err + 0.5 * (1.0 - rectangularity)
        if score < best_score:
            best_score = score
            best_px_per_mm = 0.5 * (
                (long_px / max(card_long_mm, card_short_mm))
                + (short_px / min(card_long_mm, card_short_mm))
            )
            best_box = np.int32(cv2.boxPoints(rect))

    return best_px_per_mm, best_box, best_score


def detect_reference_card(
    image_bgr: np.ndarray,
    card_long_mm: float = ID1_CARD_LONG_MM,
    card_short_mm: float = ID1_CARD_SHORT_MM,
    aspect_tol: float = 0.20,
    debug: bool = True,
) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Find a flat ID-1 card using Otsu thresholding first, then Canny fallbacks."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    expected_ratio = max(card_long_mm, card_short_mm) / min(card_long_mm, card_short_mm)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur7 = cv2.GaussianBlur(gray, (7, 7), 0)
    blur9 = cv2.GaussianBlur(gray, (9, 9), 0)

    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    # 1) Otsu binary (light card on dark mat) — avoids woven texture & Canny edge gaps
    _, otsu = cv2.threshold(blur7, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_clean = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k5, iterations=1)
    otsu_clean = cv2.morphologyEx(otsu_clean, cv2.MORPH_CLOSE, k9, iterations=2)

    # 2) Inverted Otsu (dark card on light table)
    otsu_inv = cv2.morphologyEx(cv2.bitwise_not(otsu), cv2.MORPH_OPEN, k5, iterations=1)
    otsu_inv = cv2.morphologyEx(otsu_inv, cv2.MORPH_CLOSE, k9, iterations=2)

    # 3) Canny fallbacks for low-contrast backgrounds
    canny_std = cv2.morphologyEx(cv2.Canny(blur7, 50, 150), cv2.MORPH_CLOSE, k5, iterations=2)
    canny_soft = cv2.morphologyEx(cv2.Canny(blur9, 30, 100), cv2.MORPH_CLOSE, k5, iterations=3)

    candidates = [
        ("otsu", otsu_clean),
        ("otsu_inv", otsu_inv),
        ("canny_std", canny_std),
        ("canny_soft", canny_soft),
    ]

    for method_name, mask in candidates:
        px_per_mm, box, _ = _find_card_in_mask(
            mask,
            img_area=img_area,
            expected_ratio=expected_ratio,
            card_long_mm=card_long_mm,
            card_short_mm=card_short_mm,
            aspect_tol=aspect_tol,
        )
        if px_per_mm is not None and box is not None:
            if debug:
                print(f"  [card] detected via {method_name} ({px_per_mm:.2f} px/mm)")
            return float(px_per_mm), box

    if debug:
        contours, _ = cv2.findContours(otsu_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        top = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        print("  [card] top Otsu candidates rejected:")
        for i, cnt in enumerate(top, start=1):
            area = cv2.contourArea(cnt)
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            long_px, short_px = max(rw, rh), min(rw, rh)
            rect_val = area / (long_px * short_px) if short_px > 0 else 0.0
            ratio_val = long_px / short_px if short_px > 0 else 0.0
            print(
                f"    #{i}: area={area/img_area:.3f}  rect={rect_val:.3f}  "
                f"ratio={ratio_val:.2f} (target {expected_ratio:.2f})"
            )

    return None, None


def build_coin_mask(
    shape: Tuple[int, ...],
    card_box: Optional[np.ndarray] = None,
    pad_px: int = 8,
) -> np.ndarray:
    """Return a uint8 mask (255 = search region, 0 = excluded reference card)."""
    mask = np.full(shape[:2], 255, dtype=np.uint8)
    if card_box is not None:
        cv2.fillPoly(mask, [card_box], 0)
        cv2.polylines(mask, [card_box], isClosed=True, color=0, thickness=pad_px * 2)
    return mask


def detect_circles(
    image_bgr: np.ndarray,
    blur_kernel: int = 9,
    param1: int = 100,
    param2: int = 42,
    min_radius: int = 25,
    max_radius: int = 130,
    min_dist: int = 50,
    mask: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[float, float, float]], np.ndarray]:
    """Run Gaussian blur + HoughCircles on blurred grayscale (never pre-Canny)."""
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 2)

    if mask is not None:
        valid_pixels = blurred[mask > 0]
        if valid_pixels.size > 0:
            bg_val = int(np.median(valid_pixels))
            blurred_masked = blurred.copy()
            blurred_masked[mask == 0] = bg_val
        else:
            blurred_masked = blurred
    else:
        blurred_masked = blurred

    raw = cv2.HoughCircles(
        blurred_masked,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, int(min_dist)),
        param1=param1,
        param2=param2,
        minRadius=max(5, int(min_radius)),
        maxRadius=max(10, int(max_radius)),
    )

    if raw is None or raw.size == 0:
        return [], blurred_masked

    # Normalize wrapped array output to (N, 3) across OpenCV 4.x and 5.x
    raw_circles = np.asarray(raw, dtype=np.float32).reshape(-1, 3)

    h, w = image_bgr.shape[:2]
    circles: List[Tuple[float, float, float]] = []
    for x, y, r in raw_circles:
        if r <= 0:
            continue
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= iy < h and 0 <= ix < w):
            continue
        if mask is not None and mask[iy, ix] == 0:
            continue
        circles.append((float(x), float(y), float(r)))

    return circles, blurred_masked


def suppress_nested_circles(
    circles: List[Tuple[float, float, float]],
    overlap_factor: float = 0.85,
) -> List[Tuple[float, float, float]]:
    """Keep largest circle if inner rings (e.g., 1 EGP core) trigger duplicate hits."""
    ordered = sorted(circles, key=lambda c: c[2], reverse=True)
    kept: List[Tuple[float, float, float]] = []
    for x, y, r in ordered:
        if any(np.hypot(x - kx, y - ky) < overlap_factor * kr for kx, ky, kr in kept):
            continue
        kept.append((x, y, r))
    return kept


def check_bimetallic_sat_delta(
    hsv_image: np.ndarray, x: float, y: float, r: float
) -> float:
    """Measure median saturation difference (brass center minus nickel outer ring)."""
    h, w = hsv_image.shape[:2]
    x0 = max(0, int(np.floor(x - r)))
    y0 = max(0, int(np.floor(y - r)))
    x1 = min(w, int(np.ceil(x + r)) + 1)
    y1 = min(h, int(np.ceil(y + r)) + 1)

    roi_s = hsv_image[y0:y1, x0:x1, 1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

    core_mask = dist <= (0.45 * r)
    ring_mask = (dist >= 0.68 * r) & (dist <= 0.88 * r)

    if not np.any(core_mask) or not np.any(ring_mask):
        return 0.0

    return float(np.median(roi_s[core_mask])) - float(np.median(roi_s[ring_mask]))


def classify_coin(
    diameter_mm: float,
    sat_delta: Optional[float] = None,
    color_check: bool = False,
    bimetallic_thresh: float = 18.0,
) -> Tuple[str, float, Tuple[int, int, int]]:
    """Bin a coin by calibrated diameter (mm), with optional 25 mm color check."""
    for label, value, _, min_mm, max_mm, color in DENOMINATION_BINS:
        if min_mm <= diameter_mm < max_mm or (
            label == "1 EGP" and min_mm <= diameter_mm <= max_mm
        ):
            if (
                label == "1 EGP"
                and color_check
                and sat_delta is not None
                and sat_delta < bimetallic_thresh
            ):
                return "50 PT (2005)", 0.50, LEGACY_50PT_COLOR
            return label, value, color
    return "Unknown", 0.0, UNKNOWN_COLOR


def draw_annotations(
    image_bgr: np.ndarray,
    results: List[CoinResult],
    px_per_mm: float,
    card_box: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render reference box, coin labels, diameters, and total banner onto a copy."""
    canvas = image_bgr.copy()

    if card_box is not None:
        cv2.polylines(canvas, [card_box], isClosed=True, color=(255, 0, 255), thickness=3)
        cx = int(np.mean(card_box[:, 0]))
        cy = int(np.mean(card_box[:, 1]))
        cv2.putText(
            canvas,
            f"REF CARD ({px_per_mm:.2f} px/mm)",
            (max(10, cx - 100), cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

    for coin in results:
        center = (int(round(coin.x)), int(round(coin.y)))
        radius = int(round(coin.r))
        cv2.circle(canvas, center, radius, coin.color, 3)
        cv2.circle(canvas, center, 3, (0, 0, 255), -1)

        tag = f"{coin.label} ({coin.diameter_mm:.1f}mm)"
        if coin.is_ref:
            tag += " [REF]"
        tx = max(8, center[0] - radius)
        ty = max(62, center[1] - radius - 8)
        cv2.putText(
            canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            coin.color,
            1,
            cv2.LINE_AA,
        )

    total = sum(c.value_egp for c in results)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 48), (25, 25, 25), -1)
    banner = (
        f"Coins: {len(results)}  |  Total: {total:.2f} EGP  |  "
        f"Scale: {px_per_mm:.2f} px/mm"
    )
    cv2.putText(
        canvas,
        banner,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_debug_panel(
    blurred_gray: np.ndarray, annotated_bgr: np.ndarray, out_path: str
) -> None:
    """Save side-by-side grayscale input to HoughCircles and final annotated result."""
    left = cv2.cvtColor(blurred_gray, cv2.COLOR_GRAY2BGR)
    cv2.putText(
        left,
        "Blurred Gray (Hough input)",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    panel = np.hstack([left, annotated_bgr])
    cv2.imwrite(out_path, panel)
