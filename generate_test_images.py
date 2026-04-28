#!/usr/bin/env python3
"""
Generate synthetic test images by cropping overlapping patches from a single
wide source image.  Run this to verify the stitching pipeline before using
real photos.

Usage:
    python generate_test_images.py          # creates test_images/ directory
    python image_stitching.py test_images/img_*.jpg -o result.jpg
"""

import cv2
import numpy as np
import os


def make_source(w=1600, h=600):
    """Create a colourful synthetic panoramic source image."""
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient
    for x in range(w):
        t = x / w
        img[:h//2, x] = (
            int(135 * (1 - t) + 200 * t),
            int(180 * (1 - t) + 220 * t),
            int(230 * (1 - t) + 180 * t),
        )

    # Ground
    img[h//2:] = (50, 100, 50)

    # Random circles (landmarks)
    rng = np.random.default_rng(42)
    for _ in range(40):
        cx = int(rng.integers(50, w - 50))
        cy = int(rng.integers(50, h - 50))
        r  = int(rng.integers(10, 50))
        color = tuple(int(c) for c in rng.integers(60, 256, 3))
        cv2.circle(img, (cx, cy), r, color, -1)
        cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)

    # Random rectangles
    for _ in range(15):
        x1 = int(rng.integers(0, w - 80))
        y1 = int(rng.integers(0, h - 60))
        x2 = x1 + int(rng.integers(30, 80))
        y2 = y1 + int(rng.integers(20, 60))
        color = tuple(int(c) for c in rng.integers(60, 256, 3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    # Grid lines for easy visual verification
    for x in range(0, w, 100):
        cv2.line(img, (x, 0), (x, h), (200, 200, 200), 1)
    for y in range(0, h, 100):
        cv2.line(img, (0, y), (w, y), (200, 200, 200), 1)

    return img


def slice_images(source, n=4, overlap=0.4, out_dir='test_images'):
    """Crop n overlapping strips from source and save them."""
    os.makedirs(out_dir, exist_ok=True)
    H, W = source.shape[:2]
    strip_w = int(W / (n - (n - 1) * overlap))
    step    = int(strip_w * (1 - overlap))

    paths = []
    for i in range(n):
        x1 = i * step
        x2 = min(x1 + strip_w, W)
        patch = source[:, x1:x2]
        path = os.path.join(out_dir, f'img_{i:02d}.jpg')
        cv2.imwrite(path, patch)
        paths.append(path)
        print(f"  {path}  ({patch.shape[1]}×{patch.shape[0]})  x=[{x1},{x2}]")

    return paths


if __name__ == '__main__':
    print("Creating synthetic source image...")
    src = make_source()
    cv2.imwrite('test_images/source.jpg', src) if os.path.exists('test_images') \
        else None

    print("Slicing into overlapping test images...")
    os.makedirs('test_images', exist_ok=True)
    cv2.imwrite('test_images/source.jpg', src)
    paths = slice_images(src, n=4, overlap=0.35)

    print(f"\nDone.  Stitch with:")
    print(f"  python image_stitching.py {' '.join(paths)} -o result.jpg")
