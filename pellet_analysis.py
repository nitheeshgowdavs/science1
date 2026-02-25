#!/usr/bin/env python3
"""Pellet analysis pipeline.

Detects pellets in an image, estimates diameters, and classifies damaged vs non-damaged.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class PelletMetrics:
    pellet_id: int
    centroid_x: float
    centroid_y: float
    area_px: float
    perimeter_px: float
    equiv_diameter_px: float
    equiv_diameter_units: float
    circularity: float
    solidity: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    damaged: bool


def load_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def segment_pellets(image: np.ndarray, invert: bool = False) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    threshold_flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blur, 0, 255, threshold_flag + cv2.THRESH_OTSU)

    # Clean small holes/noise.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def split_touching_pellets(mask: np.ndarray) -> np.ndarray:
    # Distance transform + watershed to split touching pellets.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    sure_bg = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color, markers)

    separated = np.zeros_like(mask)
    separated[markers > 1] = 255
    return separated


def contour_metrics(
    contour: np.ndarray,
    pellet_id: int,
    pixel_size: float,
    circularity_threshold: float,
    solidity_threshold: float,
) -> PelletMetrics | None:
    area = cv2.contourArea(contour)
    if area < 30:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return None

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    equiv_diameter_px = float(np.sqrt(4 * area / np.pi))
    equiv_diameter_units = equiv_diameter_px * pixel_size

    circularity = float((4 * np.pi * area) / (perimeter * perimeter))

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area / hull_area) if hull_area > 0 else 0.0

    x, y, w, h = cv2.boundingRect(contour)

    damaged = circularity < circularity_threshold or solidity < solidity_threshold

    return PelletMetrics(
        pellet_id=pellet_id,
        centroid_x=float(cx),
        centroid_y=float(cy),
        area_px=float(area),
        perimeter_px=float(perimeter),
        equiv_diameter_px=equiv_diameter_px,
        equiv_diameter_units=equiv_diameter_units,
        circularity=circularity,
        solidity=solidity,
        bbox_x=int(x),
        bbox_y=int(y),
        bbox_w=int(w),
        bbox_h=int(h),
        damaged=bool(damaged),
    )


def analyze_image(
    image: np.ndarray,
    pixel_size: float,
    invert: bool,
    separate_touching: bool,
    circularity_threshold: float,
    solidity_threshold: float,
) -> tuple[list[PelletMetrics], np.ndarray, np.ndarray]:
    mask = segment_pellets(image, invert=invert)
    if separate_touching:
        mask = split_touching_pellets(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    metrics: list[PelletMetrics] = []
    annotated = image.copy()

    for i, contour in enumerate(contours, start=1):
        m = contour_metrics(
            contour,
            i,
            pixel_size,
            circularity_threshold,
            solidity_threshold,
        )
        if m is None:
            continue
        metrics.append(m)

        color = (0, 255, 0) if not m.damaged else (0, 0, 255)
        cv2.drawContours(annotated, [contour], -1, color, 2)
        cv2.putText(
            annotated,
            f"#{m.pellet_id} {m.equiv_diameter_units:.2f}",
            (m.bbox_x, max(15, m.bbox_y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    return metrics, mask, annotated


def save_csv(metrics: Iterable[PelletMetrics], output_csv: str) -> None:
    rows = [m.__dict__ for m in metrics]
    if not rows:
        Path(output_csv).write_text("", encoding="utf-8")
        return

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze pellets in an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--output-dir", default="outputs", help="Folder for outputs.")
    parser.add_argument(
        "--pixel-size",
        type=float,
        default=1.0,
        help="Physical size per pixel (e.g., mm/pixel). Default 1.0.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Set if pellets are darker than the background.",
    )
    parser.add_argument(
        "--separate-touching",
        action="store_true",
        help="Use watershed splitting for touching pellets.",
    )
    parser.add_argument(
        "--circularity-threshold",
        type=float,
        default=0.82,
        help="Below this circularity, pellet is marked damaged.",
    )
    parser.add_argument(
        "--solidity-threshold",
        type=float,
        default=0.95,
        help="Below this solidity, pellet is marked damaged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image = load_image(args.image)
    metrics, mask, annotated = analyze_image(
        image=image,
        pixel_size=args.pixel_size,
        invert=args.invert,
        separate_touching=args.separate_touching,
        circularity_threshold=args.circularity_threshold,
        solidity_threshold=args.solidity_threshold,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "pellet_metrics.csv"
    mask_path = output_dir / "mask.png"
    annotated_path = output_dir / "annotated.png"

    save_csv(metrics, str(csv_path))
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(annotated_path), annotated)

    damaged_count = sum(1 for m in metrics if m.damaged)
    healthy_count = len(metrics) - damaged_count

    print(f"Total pellets: {len(metrics)}")
    print(f"Damaged pellets: {damaged_count}")
    print(f"Non-damaged pellets: {healthy_count}")
    print(f"CSV: {csv_path}")
    print(f"Mask image: {mask_path}")
    print(f"Annotated image: {annotated_path}")


if __name__ == "__main__":
    main()
