#!/usr/bin/env python3
"""
WideFrame - Automatic Image Stitching

Pipeline:
  1. SIFT feature detection
  2. FLANN matching + Lowe's ratio test
  3. RANSAC homography estimation  (auto ref selection)  <-- extra feature
  4. Auto exposure/color correction                      <-- extra feature
  5. Perspective warping onto shared canvas
  6. Multi-band (Laplacian pyramid) blending             <-- extra feature
  7. Interior gap inpainting
  8. Auto crop                                           <-- extra feature
  9. Optional cylindrical projection                     <-- extra feature
"""

import cv2
import numpy as np
import sys
import argparse


# ---------------------------------------------------------------------------
# Feature detection & matching
# ---------------------------------------------------------------------------

def detect_and_match(gray1, gray2, ratio_thresh=0.75):
    """SIFT + FLANN + Lowe's ratio test."""
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return [], [], []

    flann = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=5),
        dict(checks=50)
    )
    raw = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw if m.distance < ratio_thresh * n.distance]
    return kp1, kp2, good


def find_homography(kp1, kp2, matches, ransac_thresh=5.0):
    """RANSAC homography: maps points in img1 -> img2."""
    if len(matches) < 4:
        return None, None
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    return H, mask


# ---------------------------------------------------------------------------
# Extra feature 1: cylindrical projection
# ---------------------------------------------------------------------------

def cylindrical_warp(img, focal):
    """
    Project planar image onto a cylinder.
    Reduces distortion for wide-angle panoramas.
    focal: estimated focal length in pixels (try image_width * 1.2 as default).
    """
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Build destination pixel grid (offsets from center)
    xs = (np.arange(w, dtype=np.float32) - cx)
    ys = (np.arange(h, dtype=np.float32) - cy)
    xs, ys = np.meshgrid(xs, ys)

    # Inverse map: cylindrical (xd,yd) -> planar source (xs_src, ys_src)
    theta = xs / focal
    src_x = focal * np.tan(theta) + cx
    src_y = ys / np.cos(theta) + cy

    valid = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    map_x = np.where(valid, src_x, -1).astype(np.float32)
    map_y = np.where(valid, src_y, -1).astype(np.float32)

    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---------------------------------------------------------------------------
# Extra feature 2: multi-band blending
# ---------------------------------------------------------------------------

def _mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    return m


def _gauss_pyr(arr, levels):
    """Gaussian pyramid of a 2-D or 3-D float array."""
    pyr = [arr]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(arr, levels):
    """Laplacian pyramid of a float array."""
    gpyr = _gauss_pyr(arr, levels)
    lpyr = []
    for i in range(levels - 1):
        up = cv2.pyrUp(gpyr[i + 1],
                       dstsize=(gpyr[i].shape[1], gpyr[i].shape[0]))
        lpyr.append(gpyr[i] - up)
    lpyr.append(gpyr[-1])
    return lpyr


def _collapse(lpyr):
    img = lpyr[-1].copy()
    for lap in reversed(lpyr[:-1]):
        img = cv2.pyrUp(img, dstsize=(lap.shape[1], lap.shape[0])) + lap
    return img


def multiband_blend(warped_list, num_levels=6):
    """
    Multi-band (Laplacian pyramid) blending.
    Blends each frequency band separately using Gaussian weight pyramids,
    producing seamless seams without ghosting.
    """
    # Build distance-transform weight maps
    weights = []
    for img in warped_list:
        m = _mask(img)
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float64)
        weights.append(d)

    wsum = sum(weights)
    wsum[wsum == 0] = 1.0
    weights = [w / wsum for w in weights]

    blended_lpyr = None
    for img, wmap in zip(warped_list, weights):
        img_lpyr = _lap_pyr(img.astype(np.float64), num_levels)
        wmap_gpyr = _gauss_pyr(wmap, num_levels)

        if blended_lpyr is None:
            blended_lpyr = [np.zeros_like(L) for L in img_lpyr]

        for k in range(num_levels):
            wk = wmap_gpyr[k]
            if wk.shape[:2] != img_lpyr[k].shape[:2]:
                wk = cv2.resize(wk, (img_lpyr[k].shape[1], img_lpyr[k].shape[0]))
            blended_lpyr[k] += img_lpyr[k] * wk[:, :, None]

    result = _collapse(blended_lpyr)
    return result.clip(0, 255).astype(np.uint8)


def linear_blend(warped_list):
    """Distance-transform weighted alpha blending (simpler fallback)."""
    h, w = warped_list[0].shape[:2]
    acc = np.zeros((h, w, 3), np.float64)
    wgt = np.zeros((h, w), np.float64)

    for img in warped_list:
        m = _mask(img)
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float64)
        acc += img.astype(np.float64) * d[:, :, None]
        wgt += d

    wgt = np.where(wgt > 0, wgt, 1.0)
    return (acc / wgt[:, :, None]).clip(0, 255).astype(np.uint8)


def simple_blend(warped_list):
    """Simple overlay: last image on top."""
    result = np.zeros_like(warped_list[0])
    for img in warped_list:
        m = _mask(img)
        result[m > 0] = img[m > 0]
    return result


def fill_interior_gaps(img, gap_thresh=3, inpaint_radius=5):
    """
    Inpaint black gaps that are fully surrounded by valid content.
    Border-connected black regions (expected padding) are left untouched.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    black_mask = (gray < gap_thresh).astype(np.uint8)

    h, w = black_mask.shape
    num_labels, labels = cv2.connectedComponents(black_mask)

    border_labels = set()
    border_labels.update(labels[0, :].tolist())
    border_labels.update(labels[h - 1, :].tolist())
    border_labels.update(labels[:, 0].tolist())
    border_labels.update(labels[:, w - 1].tolist())

    interior_mask = np.zeros((h, w), np.uint8)
    for label in range(1, num_labels):
        if label not in border_labels:
            interior_mask[labels == label] = 255

    if interior_mask.sum() == 0:
        return img

    print(f"  Inpainting {int(interior_mask.sum() / 255)} gap pixels...")
    return cv2.inpaint(img, interior_mask, inpaint_radius, cv2.INPAINT_TELEA)


# ---------------------------------------------------------------------------
# Extra feature: auto exposure / color correction
# ---------------------------------------------------------------------------

def color_correct(images, ref_idx):
    """
    Match each image's brightness and color to the reference image.
    Corrects all channels (L, A, B) in LAB space.
    """
    ref_lab = cv2.cvtColor(images[ref_idx], cv2.COLOR_BGR2LAB).astype(np.float32)
    r_mean = [ref_lab[:, :, c].mean() for c in range(3)]
    r_std  = [ref_lab[:, :, c].std() for c in range(3)]

    corrected = []
    for i, img in enumerate(images):
        if i == ref_idx:
            corrected.append(img)
            continue
        src_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        out = src_lab.copy()
        for c in range(3):
            s_mean, s_std = src_lab[:, :, c].mean(), src_lab[:, :, c].std()
            if s_std > 0:
                ratio = np.clip(r_std[c] / s_std, 0.5, 2.0)
                out[:, :, c] = (src_lab[:, :, c] - s_mean) * ratio + r_mean[c]
        out = np.clip(out, 0, 255).astype(np.uint8)
        corrected.append(cv2.cvtColor(out, cv2.COLOR_LAB2BGR))
        print(f"  색상/밝기 보정 완료: 이미지 {i} → 기준 {ref_idx}")
    return corrected


# ---------------------------------------------------------------------------
# Extra feature: auto crop
# ---------------------------------------------------------------------------

def auto_crop(img, thresh=3):
    """
    Remove black border padding by heuristically shrinking the bounding box
    until all edge pixels are valid.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return img
        
    left, top, right, bottom = x, y, x + w, y + h

    while left < right and top < bottom:
        top_black = np.count_nonzero(mask[top, left:right] == 0)
        bottom_black = np.count_nonzero(mask[bottom-1, left:right] == 0)
        left_black = np.count_nonzero(mask[top:bottom, left] == 0)
        right_black = np.count_nonzero(mask[top:bottom, right-1] == 0)
        
        if top_black == 0 and bottom_black == 0 and left_black == 0 and right_black == 0:
            break
            
        max_black = max(top_black, bottom_black, left_black, right_black)
        if max_black == top_black:
            top += 1
        elif max_black == bottom_black:
            bottom -= 1
        elif max_black == left_black:
            left += 1
        else:
            right -= 1

    if left >= right or top >= bottom:
        return img

    print(f"Auto-crop: ({left},{top}) → ({right},{bottom})")
    return img[top:bottom, left:right]


# ---------------------------------------------------------------------------
# Homography chain
# ---------------------------------------------------------------------------

def compute_pairwise_H(images):
    """Compute H[i]: points in image i -> i+1. Returns (pair_H, inlier_counts)."""
    pair_H, inlier_counts = [], []
    for i in range(len(images) - 1):
        g1 = cv2.cvtColor(images[i],     cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(images[i + 1], cv2.COLOR_BGR2GRAY)
        kp1, kp2, matches = detect_and_match(g1, g2)
        print(f"  [{i}↔{i+1}] {len(matches)} matches", end='')

        H, mask = find_homography(kp1, kp2, matches)
        if H is None:
            print(" → FAILED (identity fallback)")
            H = np.eye(3, dtype=np.float64)
            inlier_counts.append(0)
        else:
            n_inliers = int(mask.sum())
            print(f" → {n_inliers} inliers")
            inlier_counts.append(n_inliers)
        pair_H.append(H)
    return pair_H, inlier_counts


def select_reference(n, inlier_counts):
    """
    Auto-select the reference image: pick the one with the most
    total inliers summed across all its adjacent pairs.
    """
    scores = [0] * n
    for i, cnt in enumerate(inlier_counts):
        scores[i]     += cnt
        scores[i + 1] += cnt
    ref_idx = int(np.argmax(scores))
    print(f"Auto-selected reference: image {ref_idx}  (scores: {scores})")
    return ref_idx


def compute_cumulative_H(pair_H, ref_idx):
    """
    H_cumul[i] maps image i to the reference frame.

    pair_H[i] maps i -> i+1, so:
      right of ref: H_cumul[i+1] = H_cumul[i] @ inv(pair_H[i])
      left of ref:  H_cumul[i]   = H_cumul[i+1] @ pair_H[i]
    """
    n = len(pair_H) + 1
    H_cumul = [None] * n
    H_cumul[ref_idx] = np.eye(3, dtype=np.float64)

    for i in range(ref_idx, n - 1):
        H_cumul[i + 1] = H_cumul[i] @ np.linalg.inv(pair_H[i])

    for i in range(ref_idx - 1, -1, -1):
        H_cumul[i] = H_cumul[i + 1] @ pair_H[i]

    return H_cumul


# ---------------------------------------------------------------------------
# Main stitching
# ---------------------------------------------------------------------------

def stitch(images, blend_mode='multiband', cylindrical=False, focal=None,
           do_color_correct=True, do_crop=True):
    """
    Stitch a list of images (ordered left-to-right) into a panorama.

    Parameters
    ----------
    images           : list of BGR numpy arrays
    blend_mode       : 'simple' | 'linear' | 'multiband'
    cylindrical      : apply cylindrical projection first
    focal            : focal length in pixels for cylindrical projection
    do_color_correct : match exposure/color of all images to the reference
    do_crop          : auto-crop black borders from the result
    """
    n = len(images)
    assert n >= 2, "Need at least 2 images"

    if cylindrical:
        f = focal if focal else images[0].shape[1] * 1.2
        print(f"Cylindrical projection  focal={f:.1f} px")
        images = [cylindrical_warp(img, f) for img in images]

    print("Matching features...")
    pair_H, inlier_counts = compute_pairwise_H(images)

    ref_idx = select_reference(n, inlier_counts)
    H_cumul = compute_cumulative_H(pair_H, ref_idx)

    if do_color_correct:
        print("Color correcting...")
        images = color_correct(images, ref_idx)

    # Canvas bounds
    all_corners = []
    for img, H in zip(images, H_cumul):
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(corners, H))

    pts = np.concatenate(all_corners)
    min_x = int(np.floor(pts[:, 0, 0].min()))
    min_y = int(np.floor(pts[:, 0, 1].min()))
    max_x = int(np.ceil (pts[:, 0, 0].max()))
    max_y = int(np.ceil (pts[:, 0, 1].max()))

    W = max_x - min_x
    H_canvas = max_y - min_y
    print(f"Canvas: {W}×{H_canvas}  offset: ({-min_x}, {-min_y})")

    T = np.array([[1, 0, -min_x],
                  [0, 1, -min_y],
                  [0, 0,      1]], dtype=np.float64)

    print("Warping images...")
    warped = [cv2.warpPerspective(img, T @ H, (W, H_canvas))
              for img, H in zip(images, H_cumul)]

    print(f"Blending  mode={blend_mode}")
    if blend_mode == 'multiband':
        blended = multiband_blend(warped)
    elif blend_mode == 'linear':
        blended = linear_blend(warped)
    else:
        blended = simple_blend(warped)

    result = fill_interior_gaps(blended)

    if do_crop:
        print("Auto-cropping...")
        result = auto_crop(result)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description='WideFrame – stitch overlapping images into a panorama')
    ap.add_argument('images', nargs='+',
                    help='Input images ordered left to right')
    ap.add_argument('-o', '--output', default='panorama.jpg',
                    help='Output file (default: panorama.jpg)')
    ap.add_argument('--blend',
                    choices=['simple', 'linear', 'multiband'],
                    default='multiband',
                    help='Blending mode (default: multiband)')
    ap.add_argument('--cylindrical', action='store_true',
                    help='Apply cylindrical projection (good for wide panoramas)')
    ap.add_argument('--focal', type=float, default=None,
                    help='Focal length in pixels for cylindrical mode')
    ap.add_argument('--no-display', action='store_true',
                    help='Skip result window')
    ap.add_argument('--no-color-correct', action='store_true',
                    help='Skip auto exposure/color correction')
    ap.add_argument('--no-crop', action='store_true',
                    help='Skip auto-crop of black borders')
    ap.add_argument('--ptz', action='store_true',
                    help='Also generate a 360° PTZ viewer HTML after stitching')
    ap.add_argument('--ptz-output', default='viewer.html',
                    help='Output path for PTZ viewer (default: viewer.html)')
    args = ap.parse_args()

    imgs = []
    for p in args.images:
        img = cv2.imread(p)
        if img is None:
            sys.exit(f"Cannot read: {p}")
        
        # Resize to prevent MemoryError on huge images
        max_dim = 1600
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            
        imgs.append(img)
        print(f"Loaded  {p}  ({img.shape[1]}×{img.shape[0]})")

    if len(imgs) < 2:
        sys.exit("Need at least 2 images")

    result = stitch(imgs,
                    blend_mode=args.blend,
                    cylindrical=args.cylindrical,
                    focal=args.focal,
                    do_color_correct=not args.no_color_correct,
                    do_crop=not args.no_crop)

    cv2.imwrite(args.output, result)
    print(f"\nSaved → {args.output}")

    if args.ptz:
        from ptz_viewer import generate_viewer
        print("\nGenerating 360° PTZ viewer...")
        generate_viewer(args.output, args.ptz_output)
        print(f"Open {args.ptz_output} in a browser to view the 360° panorama.")

    if not args.no_display:
        h, w = result.shape[:2]
        scale = min(1.0, 1400 / max(h, w))
        disp = cv2.resize(result, (int(w * scale), int(h * scale)))
        cv2.imshow('WideFrame', disp)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
