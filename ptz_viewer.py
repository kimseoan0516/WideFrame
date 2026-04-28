#!/usr/bin/env python3
"""
ptz_viewer.py - Generate a self-contained 360° PTZ Viewer HTML from a panorama image.

The panorama is padded to 2:1 equirectangular format, JPEG-encoded, embedded
as base64 inside a single HTML file that runs entirely in the browser with no
server required.

Usage:
    python ptz_viewer.py panorama.jpg             # → viewer.html
    python ptz_viewer.py panorama.jpg -o tour.html
    python ptz_viewer.py panorama.jpg --width 4096 --quality 90
"""

import cv2
import numpy as np
import base64
import argparse
import os
import sys


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def make_equirectangular(img, target_w=2048):
    """
    Pad/resize image to 2:1 equirectangular aspect ratio.
    The original panorama is centered; unused regions are black.
    """
    h, w = img.shape[:2]
    target_h = target_w // 2

    # Downscale only if image is larger than target canvas
    scale = min(target_w / w, target_h / h, 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        h, w = new_h, new_w

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - h) // 2
    x0 = (target_w - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return canvas


def to_base64_jpeg(img, quality=88):
    """Encode BGR image to base64 JPEG data URI payload."""
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode('utf-8')


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>360° PTZ Viewer – WideFrame</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #000; overflow: hidden; }
  canvas { display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #ui {
    position: absolute; top: 14px; left: 50%;
    transform: translateX(-50%);
    color: rgba(255,255,255,0.75);
    font: 13px/1.7 system-ui, sans-serif;
    background: rgba(0,0,0,0.5);
    padding: 5px 16px;
    border-radius: 999px;
    pointer-events: none;
    user-select: none;
    white-space: nowrap;
  }
  #fov-label {
    position: absolute; bottom: 14px; right: 16px;
    color: rgba(255,255,255,0.45);
    font: 11px monospace;
    pointer-events: none;
  }
</style>
</head>
<body>
<div id="ui">Drag to look &nbsp;·&nbsp; Scroll / pinch to zoom</div>
<div id="fov-label">FOV: 75°</div>

<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
// ── Renderer ──────────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

// ── Scene / Camera ────────────────────────────────────────────────────────────
const scene  = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  75, window.innerWidth / window.innerHeight, 0.1, 2000
);
camera.position.set(0, 0, 0);

// ── Sphere (inside-out so we see the inner surface) ───────────────────────────
const geo = new THREE.SphereGeometry(500, 60, 40);
geo.scale(-1, 1, 1);   // flip X → normals face inward → visible from inside

const tex = new THREE.TextureLoader().load('data:image/jpeg;base64,__BASE64__');
tex.colorSpace = THREE.SRGBColorSpace;

const sphere = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex }));
scene.add(sphere);

// ── View state ────────────────────────────────────────────────────────────────
let lon = 0, lat = 0;       // camera direction in degrees
let velLon = 0, velLat = 0; // inertia velocities (deg/frame)
const INERTIA  = 0.89;      // damping factor applied each frame after release
const DRAG_SPD = 0.25;      // degrees moved per pixel dragged
const FOV_MIN  = 10;
const FOV_MAX  = 100;

let pointerDown = false;
let prevX = 0, prevY = 0;
const fovLabel = document.getElementById('fov-label');

// ── Helpers ───────────────────────────────────────────────────────────────────
function getXY(e) {
  const src = e.touches ? e.touches[0] : e;
  return { x: src.clientX, y: src.clientY };
}

function clampLat(v) { return Math.max(-85, Math.min(85, v)); }

function setFov(fov) {
  camera.fov = Math.max(FOV_MIN, Math.min(FOV_MAX, fov));
  camera.updateProjectionMatrix();
  fovLabel.textContent = `FOV: ${Math.round(camera.fov)}°`;
}

// ── Pointer / touch drag ──────────────────────────────────────────────────────
renderer.domElement.addEventListener('mousedown', e => {
  pointerDown = true;
  ({ x: prevX, y: prevY } = getXY(e));
  velLon = velLat = 0;
});

renderer.domElement.addEventListener('touchstart', e => {
  if (e.touches.length === 1) {
    pointerDown = true;
    ({ x: prevX, y: prevY } = getXY(e));
    velLon = velLat = 0;
  }
}, { passive: true });

window.addEventListener('mousemove', e => {
  if (!pointerDown) return;
  const { x, y } = getXY(e);
  velLon = -(x - prevX) * DRAG_SPD;
  velLat = -(y - prevY) * DRAG_SPD;
  lon += velLon;
  lat  = clampLat(lat + velLat);
  prevX = x; prevY = y;
});

renderer.domElement.addEventListener('touchmove', e => {
  if (!pointerDown || e.touches.length !== 1) return;
  const { x, y } = getXY(e);
  velLon = -(x - prevX) * DRAG_SPD;
  velLat = -(y - prevY) * DRAG_SPD;
  lon += velLon;
  lat  = clampLat(lat + velLat);
  prevX = x; prevY = y;
}, { passive: true });

window.addEventListener('mouseup',    () => { pointerDown = false; });
window.addEventListener('touchend',   () => { pointerDown = false; });

// ── Scroll zoom ───────────────────────────────────────────────────────────────
renderer.domElement.addEventListener('wheel', e => {
  setFov(camera.fov + e.deltaY * 0.05);
}, { passive: true });

// Pinch zoom
let lastPinchDist = null;
renderer.domElement.addEventListener('touchmove', e => {
  if (e.touches.length !== 2) { lastPinchDist = null; return; }
  const dx = e.touches[0].clientX - e.touches[1].clientX;
  const dy = e.touches[0].clientY - e.touches[1].clientY;
  const dist = Math.hypot(dx, dy);
  if (lastPinchDist !== null) {
    setFov(camera.fov - (dist - lastPinchDist) * 0.1);
  }
  lastPinchDist = dist;
}, { passive: true });

renderer.domElement.addEventListener('touchend', () => { lastPinchDist = null; });

// ── Resize ────────────────────────────────────────────────────────────────────
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ── Render loop ───────────────────────────────────────────────────────────────
const _target = new THREE.Vector3();

function animate() {
  requestAnimationFrame(animate);

  // Apply inertia when pointer is up
  if (!pointerDown) {
    velLon *= INERTIA;
    velLat *= INERTIA;
    lon += velLon;
    lat  = clampLat(lat + velLat);
  }

  // Spherical coords → Cartesian look-at target
  // phi from +Y axis, theta around Y axis (standard Three.js convention)
  const phi   = THREE.MathUtils.degToRad(90 - lat);
  const theta = THREE.MathUtils.degToRad(lon);

  _target.set(
    500 * Math.sin(phi) * Math.cos(theta),
    500 * Math.cos(phi),
    500 * Math.sin(phi) * Math.sin(theta)
  );
  camera.lookAt(_target);
  renderer.render(scene, camera);
}
animate();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_viewer(panorama_path: str,
                    output_path: str = 'viewer.html',
                    eq_width: int = 2048,
                    quality: int = 88) -> None:
    img = cv2.imread(panorama_path)
    if img is None:
        sys.exit(f"Cannot read: {panorama_path}")

    print(f"Input    {panorama_path}  ({img.shape[1]}×{img.shape[0]})")

    eq = make_equirectangular(img, target_w=eq_width)
    print(f"Equirect {eq.shape[1]}×{eq.shape[0]}")

    b64 = to_base64_jpeg(eq, quality=quality)
    print(f"Base64   {len(b64) / 1024:.0f} KB")

    html = _HTML.replace('__BASE64__', b64)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"Saved  → {output_path}  ({size_kb:.0f} KB)")


def main():
    ap = argparse.ArgumentParser(
        description='360° PTZ Viewer generator – wraps a panorama in a standalone HTML')
    ap.add_argument('panorama',
                    help='Input panorama image (e.g. panorama.jpg)')
    ap.add_argument('-o', '--output', default='viewer.html',
                    help='Output HTML path (default: viewer.html)')
    ap.add_argument('--width', type=int, default=2048,
                    help='Equirectangular canvas width in pixels (default: 2048)')
    ap.add_argument('--quality', type=int, default=88,
                    help='JPEG compression quality 1-100 (default: 88)')
    args = ap.parse_args()

    generate_viewer(args.panorama, args.output, args.width, args.quality)


if __name__ == '__main__':
    main()
