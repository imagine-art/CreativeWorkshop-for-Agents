"""Guess the relief of a flat texture photo and write it as the maps that 3D programs use for light."""
import os

import numpy as np
from PIL import Image
from scipy import ndimage

LUMA = (0.2126, 0.7152, 0.0722)
REACH = (1, 2, 4, 8)        # how far a hollow is shaded, in steps of a 512 pixel texture


def _height(rgb, detail, smooth, edges):
    """Brightness as height, without the broad light and shadow of the photo, which is not relief."""
    gray = rgb @ np.array(LUMA)
    if smooth:
        gray = ndimage.gaussian_filter(gray, smooth, mode=edges)
    broad = max(gray.shape) / 4 * (1 - detail) + 4
    height = gray - ndimage.gaussian_filter(gray, broad, mode=edges)
    spread = np.percentile(np.abs(height), 99)
    if spread < 1e-3:
        return None
    return np.clip(0.5 + height / spread / 2, 0, 1)


def _normals(height, strength, edges):
    """The direction each point faces: x to the right, y up, z out of the picture."""
    # A texture of any size gets the same slopes: moving by one pixel is a smaller step in a larger picture.
    slope = strength * max(height.shape) / 64
    right = ndimage.sobel(height, axis=1, mode=edges) / 8 * slope
    down = ndimage.sobel(height, axis=0, mode=edges) / 8 * slope
    faces = np.dstack([-right, down, np.ones_like(height)])
    return faces / np.linalg.norm(faces, axis=2, keepdims=True)


def _hollows(height, edges):
    """How much light reaches each point: less where the surroundings are higher."""
    shade, step = np.zeros_like(height), max(height.shape) / 512
    for reach in REACH:
        shade += np.maximum(ndimage.gaussian_filter(height, reach * step + 0.5, mode=edges) - height, 0)
    return np.clip(1 - shade * 6 / len(REACH), 0, 1)


def _save(values, out_dir, name):
    path = os.path.join(out_dir, f"{name}.png")
    if values.ndim == 2 and name == "height":           # 256 steps would show as terraces on a large surface
        Image.fromarray(np.rint(values * 65535).astype(np.uint16)).save(path)
    else:
        Image.fromarray(np.rint(values * 255).astype(np.uint8)).save(path)
    return {"path": path, "format": "png", "props": {"width": int(values.shape[1]), "height": int(values.shape[0]),
                                                     "format": "png"}}


def write(rgb, s, out_dir):
    if min(rgb.shape[:2]) < 8:
        raise ValueError("the texture is smaller than 8 x 8 pixels")
    edges = "wrap" if s.get("tileable", True) else "nearest"
    height = _height(rgb, float(s.get("detail", 0.5)), float(s.get("smooth", 0.5)), edges)
    if height is None:
        raise ValueError("the picture has one even brightness, so there is no relief to find in it")
    if s.get("invert", False):
        height = 1 - height
    normal = _normals(height, float(s.get("strength", 1)), edges)
    if str(s.get("green", "up")) == "down":
        normal = normal * (1, -1, 1)
    return {"normal": _save((normal + 1) / 2, out_dir, "normal"), "height": _save(height, out_dir, "height"),
            "occlusion": _save(_hollows(height, edges), out_dir, "occlusion")}
