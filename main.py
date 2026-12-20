import argparse
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from utils import (
    ID1_CARD_LONG_MM,
    ID1_CARD_SHORT_MM,
    CoinResult,
    build_coin_mask,
    check_bimetallic_sat_delta,
    classify_coin,
    detect_circles,
    detect_reference_card,
    draw_annotations,
    resize_for_processing,
    save_debug_panel,
    suppress_nested_circles,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count and classify scattered Egyptian coins from an overhead photo."
    )
    parser.add_argument("--image", required=True, help="Path to input coin photo.")
    parser.add_argument(
        "--mode",
        choices=["card", "coin", "manual"],
        default="card",
        help="Calibration mode: ID-1 card (default), reference coin, or manual px/mm.",
    )
    parser.add_argument(
        "--ref-card-long", type=float, default=ID1_CARD_LONG_MM, help="Card long side (mm)."
    )
    parser.add_argument(
        "--ref-card-short", type=float, default=ID1_CARD_SHORT_MM, help="Card short side (mm)."
    )
    parser.add_argument(
        "--ref-coin-mm",
        type=float,
        default=25.0,
        help="Reference coin diameter in mm for --mode coin (default: 25.0 for 1 EGP).",
    )
    parser.add_argument(
        "--ref-select",
        choices=["left", "right", "largest"],
        default="left",
        help="Which detected coin acts as reference in --mode coin.",
    )
    parser.add_argument(
        "--px-per-mm", type=float, default=None, help="Scale used in --mode manual."
    )
    parser.add_argument(
        "--color-check",
        action="store_true",
        help="Enable HSV ring-vs-core saturation check to separate 1 EGP vs 2005 50 PT.",
    )
    parser.add_argument(
        "--bimetallic-thresh",
        type=float,
        default=18.0,
        help="Min (center - ring) HSV saturation delta to classify a 25mm coin as 1 EGP.",
    )
    parser.add_argument("--blur", type=int, default=9, help="Gaussian blur kernel size (odd).")
    parser.add_argument(
        "--param1", type=int, default=100, help="HoughCircles upper Canny threshold."
    )
    parser.add_argument(
        "--param2", type=int, default=42, help="HoughCircles center accumulator threshold."
    )
    parser.add_argument(
        "--min-radius", type=int, default=25, help="Initial min radius (px) for coin/manual modes."
    )
    parser.add_argument(
        "--max-radius", type=int, default=130, help="Initial max radius (px) for coin/manual modes."
    )
    parser.add_argument(
        "--max-dim", type=int, default=1200, help="Resize image longest side to this max px."
    )
    parser.add_argument("--out-dir", default="outputs", help="Folder for annotated outputs.")
    return parser.parse_args()


def pick_ref_coin_index(
    circles: List[Tuple[float, float, float]], rule: str
) -> int:
    if rule == "left":
        return min(range(len(circles)), key=lambda i: circles[i][0])
    if rule == "right":
        return max(range(len(circles)), key=lambda i: circles[i][0])
    return max(range(len(circles)), key=lambda i: circles[i][2])


def main() -> None:
    args = parse_args()
    img_path = Path(args.image)
    raw = cv2.imread(str(img_path))
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    img, _ = resize_for_processing(raw, max_dim=args.max_dim)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    card_box = None
    ref_idx: Optional[int] = None

    if args.mode == "card":
        px_per_mm, card_box = detect_reference_card(
            img,
            card_long_mm=args.ref_card_long,
            card_short_mm=args.ref_card_short,
        )
        if px_per_mm is None:
            raise RuntimeError(
                "Reference card not detected. Ensure high contrast against a plain "
                "matte background and shoot straight overhead, or retry with --mode coin."
            )
        mask = build_coin_mask(img.shape, card_box=card_box)
        min_r = max(10, int(0.5 * 19.2 * px_per_mm))
        max_r = int(0.5 * 29.0 * px_per_mm)
        min_d = int(16.0 * px_per_mm)
        circles, blurred = detect_circles(
            img,
            blur_kernel=args.blur,
            param1=args.param1,
            param2=args.param2,
            min_radius=min_r,
            max_radius=max_r,
            min_dist=min_d,
            mask=mask,
        )
        circles = suppress_nested_circles(circles)

    elif args.mode == "coin":
        circles, blurred = detect_circles(
            img,
            blur_kernel=args.blur,
            param1=args.param1,
            param2=args.param2,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            min_dist=max(20, int(args.min_radius * 1.4)),
        )
        circles = suppress_nested_circles(circles)
        if not circles:
            debug_path = out_dir / f"{img_path.stem}_debug.jpg"
            save_debug_panel(blurred, img.copy(), str(debug_path))
            print(f"No coins detected. Check {debug_path} and try lowering --param2.")
            return
        ref_idx = pick_ref_coin_index(circles, args.ref_select)
        px_per_mm = (2.0 * circles[ref_idx][2]) / args.ref_coin_mm

    else:
        if args.px_per_mm is None or args.px_per_mm <= 0:
            raise ValueError("--px-per-mm must be a positive number in --mode manual.")
        px_per_mm = args.px_per_mm
        min_r = max(10, int(0.5 * 19.2 * px_per_mm))
        max_r = int(0.5 * 29.0 * px_per_mm)
        min_d = int(16.0 * px_per_mm)
        circles, blurred = detect_circles(
            img,
            blur_kernel=args.blur,
            param1=args.param1,
            param2=args.param2,
            min_radius=min_r,
            max_radius=max_r,
            min_dist=min_d,
        )
        circles = suppress_nested_circles(circles)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if args.color_check else None
    results: List[CoinResult] = []
    for idx, (x, y, r) in enumerate(circles):
        diameter_mm = (2.0 * r) / px_per_mm
        sat_delta = check_bimetallic_sat_delta(hsv, x, y, r) if hsv is not None else None
        label, value, color = classify_coin(
            diameter_mm,
            sat_delta=sat_delta,
            color_check=args.color_check,
            bimetallic_thresh=args.bimetallic_thresh,
        )
        results.append(
            CoinResult(
                x=x,
                y=y,
                r=r,
                diameter_mm=diameter_mm,
                label=label,
                value_egp=value,
                color=color,
                sat_delta=sat_delta,
                is_ref=(idx == ref_idx),
            )
        )

    annotated = draw_annotations(img, results, px_per_mm, card_box=card_box)
    annotated_path = out_dir / f"{img_path.stem}_annotated.jpg"
    debug_path = out_dir / f"{img_path.stem}_debug.jpg"
    cv2.imwrite(str(annotated_path), annotated)
    save_debug_panel(blurred, annotated, str(debug_path))

    counts = Counter(c.label for c in results)
    total = sum(c.value_egp for c in results)

    print(f"\nCalibration: {px_per_mm:.2f} px/mm ({args.mode} mode)")
    print(f"Detected coins: {len(results)} | Total value: {total:.2f} EGP")
    for label, count in sorted(counts.items()):
        print(f"  - {label}: {count}")

    if args.color_check and results:
        print("\nPer-coin diagnostics:")
        for i, c in enumerate(results, start=1):
            print(
                f"  #{i}: {c.label:<12} d={c.diameter_mm:5.2f} mm  "
                f"sat_delta={c.sat_delta:+6.1f}"
            )

    print(f"\nSaved: {annotated_path}")
    print(f"Debug: {debug_path}")


if __name__ == "__main__":
    main()
