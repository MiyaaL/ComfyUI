"""Hairline-seamless joint-inpaint masking & resolution-adaptive shot windowing for Wan 2.2 Animate.

Self-contained module (zero extra pip dependencies, no ComfyUI runtime dependency at import time)
designed to be imported by ``wan_animate_prep/__init__.py`` and tested standalone.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch


_COMFY_ROOT = Path(__file__).resolve().parent.parent.parent

# Verified yakhyo BiSeNet ResNet-34 (CelebAMask-HQ 19-class) class layout:
# 0:bg, 1:skin, 2:l_brow, 3:r_brow, 4:l_eye, 5:r_eye, 6:eye_g,
# 7:l_ear, 8:r_ear, 9:ear_r, 10:nose, 11:mouth, 12:u_lip, 13:l_lip,
# 14:neck, 15:neck_l, 16:cloth, 17:hair, 18:hat
BISENET_FACE_FG: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
BISENET_HAIR: tuple[int, ...] = (17,)
BISENET_STRICT_KEEPOUT: tuple[int, ...] = (7, 8, 9, 14, 15, 16, 18)

BISENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
BISENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# DeepFaceLab whole-face 5-pt canonical template (normalized -> scaled to 256x256)
XSEG_DFL_WHOLE_256 = (
    np.array(
        [
            [0.35342266, 0.39285716],
            [0.62797622, 0.39285716],
            [0.48660713, 0.54017860],
            [0.38839287, 0.68750011],
            [0.59821427, 0.68750011],
        ],
        dtype=np.float32,
    )
    * 256.0
)

ONNX_LOCK = threading.Lock()
_ONNX_NET_CACHE: dict[str, cv2.dnn.Net] = {}


def find_model_file(env_var: str, filename: str) -> Path | None:
    """Locate a local ONNX model via env override or standard ComfyUI/sibling paths."""
    candidates: list[Path] = []
    env_val = os.environ.get(env_var)
    if env_val:
        candidates.append(Path(env_val))
    candidates.extend(
        [
            _COMFY_ROOT / "models" / "facefusion" / filename,
            _COMFY_ROOT / "models" / "face_parsing" / filename,
            _COMFY_ROOT / "models" / "onnx" / filename,
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    return None


def get_cached_onnx_net(env_var: str, filename: str) -> cv2.dnn.Net | None:
    """Thread-safe cached cv2.dnn ONNX model loader."""
    path = find_model_file(env_var, filename)
    if path is None:
        return None
    key = str(path.resolve())
    with ONNX_LOCK:
        net = _ONNX_NET_CACHE.get(key)
        if net is None:
            try:
                net = cv2.dnn.readNetFromONNX(key)
                _ONNX_NET_CACHE[key] = net
                logging.info("wan_animate_prep.masking: loaded ONNX model %s", key)
            except Exception as exc:
                logging.warning("wan_animate_prep.masking: failed to load %s (%s)", key, exc)
                return None
        return net


def kp_xy(kp, w: int, h: int) -> tuple[float, float] | None:
    """Convert a DWPose keypoint (normalized or pixel coordinates) to pixel (x, y)."""
    if kp is None:
        return None
    x, y = float(kp.x), float(kp.y)
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return x * w, y * h
    return x, y


def extract_face_lm5(pose, w: int, h: int) -> np.ndarray | None:
    """Extract 5-point facial landmarks (L-eye, R-eye, nose, L-mouth, R-mouth) from DWPose."""
    if pose is None or not pose.face or len(pose.face) < 55:
        return None

    def _avg(indices) -> np.ndarray | None:
        pts = [kp_xy(pose.face[k], w, h) for k in indices]
        pts = [p for p in pts if p is not None]
        if not pts:
            return None
        return np.mean(np.asarray(pts, dtype=np.float32), axis=0)

    le = _avg(range(36, 42))
    re = _avg(range(42, 48))
    nose = kp_xy(pose.face[30], w, h)
    lm = kp_xy(pose.face[48], w, h)
    rm = kp_xy(pose.face[54], w, h)
    if any(v is None for v in (le, re, nose, lm, rm)):
        return None
    lm5 = np.array([le, re, nose, lm, rm], dtype=np.float32)
    if np.linalg.norm(lm5[1] - lm5[0]) < 4.0:
        return None
    return lm5


def crop_face_square_with_coords(
    frame_rgb: np.ndarray,
    box: np.ndarray,
    out_size: int = 512,
    pad_scale: float = 1.35,
    cy_shift_ratio: float = -0.06,
) -> tuple[np.ndarray, tuple[int, int, int, int, int, int, int, int, int]]:
    """Crop a padded square around the face box and return (crop, projection_coords)."""
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) + cy_shift_ratio * fh
    crop_side = max(16, int(round(max(fw, fh) * pad_scale)))
    half = crop_side * 0.5

    sx1 = int(round(cx - half))
    sy1 = int(round(cy - half))
    sx2 = sx1 + crop_side
    sy2 = sy1 + crop_side

    pad_l, pad_t = max(0, -sx1), max(0, -sy1)
    pad_r, pad_b = max(0, sx2 - w), max(0, sy2 - h)
    cx1, cy1, cx2, cy2 = max(0, sx1), max(0, sy1), min(w, sx2), min(h, sy2)

    if cx2 <= cx1 or cy2 <= cy1:
        resized = cv2.resize(frame_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
        return resized, (0, 0, max(w, h), 0, 0, 0, 0, w, h)

    crop = frame_rgb[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if crop.shape[0] >= out_size else cv2.INTER_LANCZOS4
    resized = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return resized, (sx1, sy1, crop_side, pad_l, pad_t, cx1, cy1, cx2, cy2)


def crop_face_square(
    frame_rgb: np.ndarray,
    box: np.ndarray,
    out_size: int = 512,
    pad_scale: float = 1.35,
) -> np.ndarray:
    """Crop a padded square face image (for Wan Animate expression driving)."""
    crop, _ = crop_face_square_with_coords(
        frame_rgb, box, out_size=out_size, pad_scale=pad_scale, cy_shift_ratio=-0.06
    )
    return crop


def project_crop_to_frame(
    crop_map: np.ndarray,
    h: int,
    w: int,
    coords: tuple[int, int, int, int, int, int, int, int, int],
) -> np.ndarray:
    """Project a 2D map from square crop coordinates back into full-frame (h, w)."""
    sx1, sy1, crop_side, _pad_l, _pad_t, cx1, cy1, cx2, cy2 = coords
    interp = cv2.INTER_AREA if crop_map.shape[0] >= crop_side else cv2.INTER_LINEAR
    scaled = cv2.resize(crop_map.astype(np.float32), (crop_side, crop_side), interpolation=interp)
    out = np.zeros((h, w), dtype=np.float32)
    ox1, oy1 = cx1 - sx1, cy1 - sy1
    ox2, oy2 = cx2 - sx1, cy2 - sy1
    if cx2 > cx1 and cy2 > cy1 and ox2 <= crop_side and oy2 <= crop_side and ox1 >= 0 and oy1 >= 0:
        out[cy1:cy2, cx1:cx2] = scaled[oy1:oy2, ox1:ox2]
    return out


def blockify_mask(mask_u8: np.ndarray, block: int = 32) -> np.ndarray:
    """Max-pool align a uint8 binary mask to a ``block x block`` spatial grid (e.g. 8x8 VAE)."""
    if block <= 1:
        return mask_u8
    h, w = mask_u8.shape
    bh = max(1, (h + block - 1) // block)
    bw = max(1, (w + block - 1) // block)
    padded = np.zeros((bh * block, bw * block), dtype=np.uint8)
    padded[:h, :w] = mask_u8
    blocks = padded.reshape(bh, block, bw, block).max(axis=(1, 3))
    out = np.repeat(np.repeat(blocks, block, axis=0), block, axis=1)
    return out[:h, :w]


def blockify_mask_occlusion_aware(
    mask_u8: np.ndarray,
    occluder_f32: np.ndarray | None = None,
    block: int = 8,
    face_scale: float = 160.0,
) -> np.ndarray:
    """Block-align a replacement mask while keeping large foreground occluder cores visible in bg.

    Thin occluders (fingers, hair strands, cables) and the outer ~3-5px rim of large occluders
    stay inside the generation mask so Stage 2 paints the swapped face cleanly underneath their
    boundary (eliminating old-face halos), while the interior core of large occluders is kept
    at 0 (visible in ``background_video``) so Wan 2.2 renders coherent contact shadows and lighting.
    Stage 3 then composites the full crisp HD occluder matte cleanly on top.
    """
    if occluder_f32 is None or not np.any(occluder_f32 > 0.35):
        return blockify_mask(mask_u8, block=block)

    h, w = mask_u8.shape
    occ = occluder_f32
    if occ.shape[0] != h or occ.shape[1] != w:
        occ = cv2.resize(occ.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # Erode the occluder slightly so Stage 2 paints ~3-5px underneath the occluder edge.
    erode_r = max(2, min(6, int(round(0.028 * max(float(face_scale), 32.0)))))
    occ_bin = (occ >= 0.45).astype(np.uint8) * 255
    eker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
    core_occ = cv2.erode(occ_bin, eker)

    # Start from standard blockified mask over the unoccluded face (with rim under occluder).
    work = mask_u8.copy()
    work[core_occ > 127] = 0
    if block <= 1:
        return work

    bh = max(1, (h + block - 1) // block)
    bw = max(1, (w + block - 1) // block)
    pad_w = np.zeros((bh * block, bw * block), dtype=np.uint8)
    pad_w[:h, :w] = work
    pad_c = np.zeros((bh * block, bw * block), dtype=np.uint8)
    pad_c[:h, :w] = core_occ

    w_blocks = pad_w.reshape(bh, block, bw, block)
    c_blocks = pad_c.reshape(bh, block, bw, block)
    max_w = w_blocks.max(axis=(1, 3))
    mean_c = c_blocks.mean(axis=(1, 3))
    # Any block dominated by the occluder core stays 0 (visible in background_video).
    out_blocks = np.where(mean_c >= 110.0, np.uint8(0), max_w)
    out = np.repeat(np.repeat(out_blocks, block, axis=0), block, axis=1)
    return out[:h, :w]


def resolve_block_size(mode: str, mask_block_size: str) -> int:
    """Resolve VAE mask alignment block size for a given replacement mode."""
    if mask_block_size in ("8", "16", "32"):
        return int(mask_block_size)
    if mode == "face":
        return 8
    if mode == "head":
        return 16
    return 32


def build_landmark_face_fallback(h: int, w: int, box: np.ndarray, pose) -> np.ndarray:
    """Tight facial landmark polygon (+ proportional forehead, NO neck bar) for ONNX fallback."""
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)

    if pose is not None and pose.face and len(pose.face) >= 27:
        jaw = [kp_xy(pose.face[k], w, h) for k in range(0, 17)]
        jaw = [p for p in jaw if p is not None]
        brows = [kp_xy(pose.face[k], w, h) for k in range(17, 27)]
        brows = [p for p in brows if p is not None]
        if len(jaw) >= 8 and len(brows) >= 4:
            jaw_arr = np.asarray(jaw, dtype=np.float32)
            brow_arr = np.asarray(brows, dtype=np.float32)
            chin = jaw_arr[len(jaw_arr) // 2]
            brow_center = brow_arr.mean(axis=0)
            up_vec = brow_center - chin
            up_norm = float(np.linalg.norm(up_vec))
            if up_norm > 4.0:
                up_unit = up_vec / up_norm
            else:
                up_unit = np.array([0.0, -1.0], dtype=np.float32)
            forehead = brow_arr + up_unit[None, :] * (0.34 * max(up_norm, fh * 0.75))
            pts = np.concatenate([jaw_arr, brow_arr, forehead], axis=0)
            hull = cv2.convexHull(np.round(pts).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
            return mask

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) - 0.08 * fh
    rx = max(int(round(fw * 0.50)), 6)
    ry = max(int(round(fh * 0.58)), 6)
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def filter_primary_face_components(fg_u8: np.ndarray, box: np.ndarray, h: int, w: int) -> np.ndarray:
    """Keep only connected components belonging to the primary tracked face box."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels <= 2:
        return fg_u8

    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 0.08 * fh
    scale = max(fw, fh)

    zx1 = max(0, int(math.floor(x1 - 0.18 * fw)))
    zy1 = max(0, int(math.floor(y1 - 0.42 * fh)))
    zx2 = min(w, int(math.ceil(x2 + 0.18 * fw)))
    zy2 = min(h, int(math.ceil(y2 + 0.12 * fh)))

    out = np.zeros((h, w), dtype=np.uint8)
    best_lbl = -1
    best_score = -1e18

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        comp_mask = labels == lbl
        in_zone = int(comp_mask[zy1:zy2, zx1:zx2].sum()) if (zx2 > zx1 and zy2 > zy1) else 0
        dist = math.hypot(float(centroids[lbl, 0]) - cx, float(centroids[lbl, 1]) - cy)
        score = in_zone - dist * 2.0
        if score > best_score:
            best_score = score
            best_lbl = lbl
        if in_zone > 0 and (in_zone >= 0.25 * area or dist <= 0.65 * scale):
            out[comp_mask] = 255

    if not out.any() and best_lbl > 0:
        out[labels == best_lbl] = 255
    return out


def estimate_xseg_affine(pose, box: np.ndarray, w: int, h: int) -> np.ndarray:
    """Estimate affine transform into DeepFaceLab 256x256 whole-face coordinates."""
    lm5 = extract_face_lm5(pose, w, h)
    if lm5 is not None:
        M, _ = cv2.estimateAffinePartial2D(
            lm5,
            XSEG_DFL_WHOLE_256,
            method=cv2.RANSAC,
            ransacReprojThreshold=100,
        )
        if M is not None and np.all(np.isfinite(M)):
            scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
            if 0.05 <= scale <= 25.0:
                return M.astype(np.float32)

    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) - 0.05 * fh
    side = max(fw, fh) * 1.48
    half = side * 0.5
    src_pts = np.array(
        [[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]],
        dtype=np.float32,
    )
    dst_pts = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
    return cv2.getAffineTransform(src_pts, dst_pts).astype(np.float32)


def _build_asymmetric_hairline_kernel(rx: int, ry_up: int, ry_down: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Build an upward/sideways-biased elliptical dilation kernel for cv2.dilate.

    For OpenCV cv2.dilate(src, K, anchor=(ax, ay)):
        dst(x, y) = max_{K[ky, kx] != 0} src(x + kx - ax, y + ky - ay)
    A source pixel at (x0, y0) propagates to (x, y) with:
        dx = x - x0 = -(kx - ax), dy = y - y0 = -(ky - ay).
    Thus upward expansion (dy < 0, toward forehead) corresponds to ky > ay (bottom of K),
    and downward expansion (dy > 0, toward chin) corresponds to ky < ay (top of K).
    """
    rx = max(1, int(rx))
    ry_up = max(1, int(ry_up))
    ry_down = max(1, int(ry_down))
    kh = ry_up + ry_down + 1
    kw = 2 * rx + 1
    ax, ay = rx, ry_down

    yy, xx = np.mgrid[0:kh, 0:kw]
    dx = -(xx - ax).astype(np.float32)
    dy = -(yy - ay).astype(np.float32)

    ry_eff = np.where(dy <= 0.0, float(ry_up), float(ry_down))
    inside = (dx / float(rx)) ** 2 + (dy / ry_eff) ** 2 <= 1.0 + 1e-6
    kernel = inside.astype(np.uint8)
    kernel[ay, ax] = 1
    return kernel, (ax, ay)


def _keep_components_touching_seed(mask_u8: np.ndarray, seed_u8: np.ndarray) -> np.ndarray:
    """Keep only connected components of ``mask_u8`` that overlap ``seed_u8``."""
    num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8
    seed_labels = np.unique(labels[seed_u8 > 0])
    seed_labels = seed_labels[seed_labels > 0]
    if seed_labels.size == 0:
        return mask_u8
    keep = np.isin(labels, seed_labels)
    return (keep.astype(np.uint8)) * 255


def run_xseg_frame(
    frame_rgb: np.ndarray,
    box: np.ndarray,
    pose,
    xseg: cv2.dnn.Net,
    timings: dict[str, list[float]] | None = None,
    blur_sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run DeepFaceLab ``xseg_3`` on a single RGB frame and warp back to full-frame coordinates.

    Returns ``(xmask_clean_full, xmask_raw_full)`` in ``[0, 1]`` where ``1.0`` is visible
    unoccluded face skin and ``0.0`` is occluded / non-face (with ``borderValue=1.0`` outside
    the 256x256 affine crop so pixels outside the crop are never falsely marked occluded).
    """
    h, w = frame_rgb.shape[:2]
    M = estimate_xseg_affine(pose, box, w, h)
    frame_bgr = frame_rgb[:, :, ::-1]
    xseg_crop = cv2.warpAffine(
        frame_bgr, M, (256, 256), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA
    )
    xblob = np.ascontiguousarray((xseg_crop.astype(np.float32) * (1.0 / 255.0))[None, ...], dtype=np.float32)
    t0 = time.perf_counter()
    with ONNX_LOCK:
        xseg.setInput(xblob)
        xout = xseg.forward()
    if timings is not None:
        timings.setdefault("xseg", []).append((time.perf_counter() - t0) * 1000.0)

    xmask = np.squeeze(xout)
    if xmask.ndim != 2 or not np.all(np.isfinite(xmask)):
        ones = np.ones((h, w), dtype=np.float32)
        return ones, ones
    xmask = np.clip(xmask.astype(np.float32), 0.0, 1.0)
    # Match FaceFusion's proven erosion-cleanup: pulls visible face slightly back from
    # occluder boundaries instead of dilating face over fingers/props.
    if blur_sigma > 0.0:
        xmask_clean = np.clip((cv2.GaussianBlur(xmask, (0, 0), float(blur_sigma)) - 0.5) * 2.0, 0.0, 1.0)
    else:
        xmask_clean = xmask

    inv_M = cv2.invertAffineTransform(M)
    xmask_clean_full = cv2.warpAffine(
        xmask_clean, inv_M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0
    )
    xmask_raw_full = cv2.warpAffine(
        xmask, inv_M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0
    )
    return np.clip(xmask_clean_full, 0.0, 1.0), np.clip(xmask_raw_full, 0.0, 1.0)


def build_face_convex_hull(
    h: int,
    w: int,
    fg_u8: np.ndarray | None,
    box: np.ndarray,
    pose,
) -> np.ndarray:
    """Build a convex face-interior region bridging across any foreground occluder."""
    hull_u8 = build_landmark_face_fallback(h, w, box, pose)
    if fg_u8 is not None and fg_u8.any():
        nz = cv2.findNonZero(fg_u8)
        if nz is not None and len(nz) >= 3:
            fg_hull = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(fg_hull, cv2.convexHull(nz), 255)
            hull_u8 = np.maximum(hull_u8, fg_hull)
    return hull_u8


def extract_xseg_occluder_mask(
    fg_u8: np.ndarray,
    hair_u8: np.ndarray,
    face_hull_u8: np.ndarray,
    xmask_full: np.ndarray,
    face_scale: float,
) -> np.ndarray:
    """Extract a high-recall, low-false-positive occluder probability map in ``[0, 1]``.

    Combines two complementary cues:
    1. Skin-toned / general occluders inside ``fg_u8`` (hands, fingers, arms, props) where
       ``xmask_full < 0.50``, keeping connected components touching the eroded inner face
       so outer-jaw perimeter jitter does not false-trigger.
    2. Non-skin foreign occluders (mics, phones, cups, sleeves, dark bars) cutting inside
       the eroded ``face_hull_u8`` where ``fg_u8 == 0`` and ``hair_u8 == 0`` and ``xmask_full < 0.60``.
    """
    h, w = fg_u8.shape[:2]
    fscale = max(float(face_scale), 24.0)

    occ_bin = np.zeros((h, w), dtype=np.uint8)

    # Cue 1: occluders overlapping parsed face skin (crucial for skin-toned hands/fingers)
    if fg_u8.any():
        r_in = max(2, min(8, int(round(0.022 * fscale))))
        eker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
        fg_inner = cv2.erode(fg_u8, eker)
        raw_skin_occ = ((fg_u8 > 0) & (xmask_full < 0.50)).astype(np.uint8) * 255
        if raw_skin_occ.any():
            if fg_inner.any():
                skin_occ = _keep_components_touching_seed(raw_skin_occ, fg_inner)
            else:
                skin_occ = raw_skin_occ
            occ_bin = np.maximum(occ_bin, skin_occ)

    # Cue 2: non-skin objects cutting inside the face convex hull (mics, cups, dark bars, cloth)
    if face_hull_u8.any():
        r_hull = max(2, min(10, int(round(0.030 * fscale))))
        hker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hull + 1, 2 * r_hull + 1))
        hull_inner = cv2.erode(face_hull_u8, hker)
        nonskin_occ = (
            (hull_inner > 0) & (fg_u8 == 0) & (hair_u8 == 0) & (xmask_full < 0.60)
        ).astype(np.uint8) * 255
        if nonskin_occ.any():
            # Grow slightly back to full face_hull boundary inside non-face/non-hair pixels
            expand_zone = ((face_hull_u8 > 0) & (fg_u8 == 0) & (hair_u8 == 0) & (xmask_full < 0.60)).astype(np.uint8) * 255
            nonskin_full = _keep_components_touching_seed(expand_zone, nonskin_occ)
            occ_bin = np.maximum(occ_bin, nonskin_full)

    if not occ_bin.any():
        return np.zeros((h, w), dtype=np.float32)

    # Remove tiny isolated speckle noise (< ~0.08% of face area, minimum 16px)
    min_area = max(16, int(round(0.0008 * fscale * fscale)))
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(occ_bin, connectivity=8)
    clean_u8 = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            clean_u8[labels == lbl] = 255
    if not clean_u8.any():
        return np.zeros((h, w), dtype=np.float32)

    # Soft probability ramp aligned to XSeg confidence inside a small 3px support around clean_u8
    support = cv2.dilate(clean_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    prob = np.clip((0.58 - xmask_full) / 0.36, 0.0, 1.0).astype(np.float32)
    prob[clean_u8 > 0] = np.maximum(prob[clean_u8 > 0], 0.85)
    prob[support == 0] = 0.0
    return np.clip(prob, 0.0, 1.0)


def segment_face_frame_seamless(
    frame_rgb: np.ndarray,
    box: np.ndarray,
    pose,
    bisenet: cv2.dnn.Net | None,
    xseg: cv2.dnn.Net | None,
    exclude_occluders: bool,
    mask_pad: float,
    hairline_inpaint_px: int = 16,
    timings: dict[str, list[float]] | None = None,
    debug_out: dict[str, np.ndarray] | None = None,
    parsed_maps: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    xmask_full: np.ndarray | None = None,
    external_occluder: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hairline-seamless ``(seamless_fg_float, strict_keepout_float)`` in ``[0, 1]``.

    When ``hairline_inpaint_px > 0``, pushes the mask boundary away from the high-contrast
    hair-meets-skin contact line into the adjacent hair interior (including enclosed
    forehead bangs/wisps) so diffusion regenerates the hairline as one unified spatiotemporal
    surface, while strictly excluding ears, earrings, neck, necklace, shirt collar, hat, and
    foreground occluders (from XSeg / SAM 2.1). When ``hairline_inpaint_px <= 0``, produces
    the exact strict face-only mask.
    """
    h, w = frame_rgb.shape[:2]
    fw = max(float(box[2] - box[0]), 16.0)
    fh = max(float(box[3] - box[1]), 16.0)
    face_scale = max(fw, fh)

    strict_ko_full = np.zeros((h, w), dtype=np.float32)
    hair_full = np.zeros((h, w), dtype=np.float32)
    fg_u8: np.ndarray | None = None

    if parsed_maps is not None:
        fg_proj, hair_full, strict_ko_full = parsed_maps
        fg_cand = (fg_proj >= 0.5).astype(np.uint8) * 255
        if int((fg_cand > 0).sum()) >= 32:
            fg_u8 = filter_primary_face_components(fg_cand, box, h, w)
    elif bisenet is not None:
        crop512, coords = crop_face_square_with_coords(
            frame_rgb, box, out_size=512, pad_scale=1.75, cy_shift_ratio=-0.10
        )
        inp = (crop512.astype(np.float32) * (1.0 / 255.0) - BISENET_MEAN) / BISENET_STD
        blob = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        t0 = time.perf_counter()
        with ONNX_LOCK:
            bisenet.setInput(blob)
            out = bisenet.forward()
        if timings is not None:
            timings.setdefault("bisenet", []).append((time.perf_counter() - t0) * 1000.0)

        cls_map = out[0].argmax(axis=0).astype(np.uint8)
        fg_512 = np.isin(cls_map, BISENET_FACE_FG).astype(np.uint8)
        hair_512 = np.isin(cls_map, BISENET_HAIR).astype(np.uint8)
        strict_ko_512 = np.isin(cls_map, BISENET_STRICT_KEEPOUT).astype(np.uint8)

        # Heal tiny 1-2px gaps between skin and brow/eye/lip without bleeding into keepout or hair
        if fg_512.any():
            close_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_512 = cv2.morphologyEx(fg_512, cv2.MORPH_CLOSE, close_ker)
            fg_512[(strict_ko_512 > 0) | (hair_512 > 0)] = 0

        fg_proj = project_crop_to_frame(fg_512, h, w, coords)
        hair_full = project_crop_to_frame(hair_512, h, w, coords)
        strict_ko_full = project_crop_to_frame(strict_ko_512, h, w, coords)

        fg_cand = (fg_proj >= 0.5).astype(np.uint8) * 255
        if int((fg_cand > 0).sum()) >= 32:
            fg_u8 = filter_primary_face_components(fg_cand, box, h, w)

    strict_ko_u8 = (strict_ko_full >= 0.5).astype(np.uint8)
    hair_u8 = ((hair_full >= 0.5) & (strict_ko_u8 == 0)).astype(np.uint8)

    if fg_u8 is None or not fg_u8.any():
        fg_u8 = build_landmark_face_fallback(h, w, box, pose)
        fg_u8[(strict_ko_u8 > 0) | (hair_u8 > 0)] = 0

    face_hull_u8 = build_face_convex_hull(h, w, fg_u8, box, pose)

    # Save unoccluded face core for optional Dual-Layer Stage 3 outer-boundary compositing.
    fg_before_occ_u8 = fg_u8.copy()
    occ_prob = np.zeros((h, w), dtype=np.float32)

    # Foreground occluder exclusion (hands, fingers, cups, microphones, another person's body, etc.)
    if exclude_occluders:
        if xmask_full is None and xseg is not None:
            xmask_full, _ = run_xseg_frame(frame_rgb, box, pose, xseg, timings=timings)
        if xmask_full is not None:
            occ_prob = extract_xseg_occluder_mask(fg_u8, hair_u8, face_hull_u8, xmask_full, face_scale)
        if external_occluder is not None:
            ext = external_occluder.astype(np.float32)
            if ext.shape[0] != h or ext.shape[1] != w:
                ext = cv2.resize(ext, (w, h), interpolation=cv2.INTER_LINEAR)
            occ_prob = np.maximum(occ_prob, np.clip(ext, 0.0, 1.0))

        occluded = occ_prob >= 0.45
        if occluded.any():
            fg_u8 = fg_u8.copy()
            fg_u8[occluded] = 0
            strict_ko_u8 = strict_ko_u8.copy()
            strict_ko_u8[occluded] = 1
            hair_u8 = hair_u8.copy()
            hair_u8[occluded] = 0

    face_core_u8 = fg_u8.copy()

    # Step 4: Base tight face mask (small jaw/cheek margin scaled by mask_pad),
    # strictly subtracting (strict_keepout | hair_mask).
    pad_factor = max(0.0, (float(mask_pad) - 0.5) / 0.55)
    dilate_r = int(round(max(2.0, min(8.0, 0.032 * face_scale)) * pad_factor))
    base_face = face_core_u8.copy()
    if dilate_r > 0 and base_face.any():
        dker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
        base_face = cv2.dilate(base_face, dker)
        base_face[(strict_ko_u8 > 0) | (hair_u8 > 0)] = 0

    # Step 5: Hairline Transition Band inside hair pixels adjacent to the face.
    hair_transition = np.zeros((h, w), dtype=np.uint8)
    seamless_u8 = base_face.copy()

    # Build helper for seamless hairline expansion (also used for outer unoccluded boundary)
    if int(hairline_inpaint_px) > 0 and face_core_u8.any() and hair_u8.any():
        res_scale = min(h, w) / 480.0
        r_hair_raw = int(round(float(hairline_inpaint_px) * res_scale))
        r_hair_cap = max(2, int(round(0.28 * face_scale)))
        r_hair = max(1, min(r_hair_raw, r_hair_cap))

        rx = max(1, int(round(0.90 * r_hair)))
        ry_up = r_hair
        ry_down = max(1, int(round(0.35 * r_hair)))
        asym_ker, asym_anchor = _build_asymmetric_hairline_kernel(rx, ry_up, ry_down)

        ys = np.where(face_core_u8 > 0)[0]
        y_jaw_bottom = int(ys.max())

        reach_zone = cv2.dilate(face_core_u8, asym_ker, anchor=asym_anchor)
        if y_jaw_bottom + 1 < h:
            reach_zone[y_jaw_bottom + 1 :, :] = 0

        # Include stray bangs / wisps enclosed within the forehead/face convex hull
        # (bounded to <= 1.35 * r_hair from face skin and strictly above chin bottom).
        nz = cv2.findNonZero(face_core_u8)
        if nz is not None and len(nz) >= 3:
            hull_mask = np.zeros((h, w), dtype=np.uint8)
            hull = cv2.convexHull(nz)
            cv2.fillConvexPoly(hull_mask, hull, 255)
            wisp_r = max(2, int(round(1.35 * r_hair)))
            wisp_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wisp_r + 1, 2 * wisp_r + 1))
            wisp_bound = cv2.dilate(face_core_u8, wisp_ker)
            enclosed = (hull_mask > 0) & (wisp_bound > 0)
            if y_jaw_bottom + 1 < h:
                enclosed[y_jaw_bottom + 1 :, :] = 0
            reach_zone[enclosed] = 255

        hair_transition = ((reach_zone > 0) & (hair_u8 > 0) & (strict_ko_u8 == 0)).astype(np.uint8) * 255
        seamless_u8 = np.maximum(base_face, hair_transition)
        seamless_u8[strict_ko_u8 > 0] = 0

        # Smooth face-to-hairline transition curve and remove any disconnected hair islands
        # (e.g. hair sitting behind an ear separated by strict_keepout).
        smooth_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        seamless_u8 = cv2.morphologyEx(seamless_u8, cv2.MORPH_CLOSE, smooth_ker)
        seamless_u8[strict_ko_u8 > 0] = 0
        seamless_u8 = _keep_components_touching_seed(seamless_u8, base_face)
        # Recompute final connected hair_transition for diagnostics
        hair_transition = ((seamless_u8 > 0) & (base_face == 0) & (hair_u8 > 0)).astype(np.uint8) * 255

    if debug_out is not None:
        # Outer seamless face mask BEFORE punching sharp interior occluder holes so Stage 3
        # can apply soft outer-boundary feathering + razor-sharp HD occluder paste-back.
        outer_u8 = np.maximum(seamless_u8, (face_hull_u8 & (occ_prob >= 0.45).astype(np.uint8) * 255))
        outer_u8 = np.maximum(outer_u8, fg_before_occ_u8)
        # Still respect static non-occluder keepouts (ears, neck, collar, hat)
        static_ko = (strict_ko_full >= 0.5)
        outer_u8[static_ko] = 0
        debug_out["face_core"] = (face_core_u8 > 127).astype(np.float32)
        debug_out["base_face"] = (base_face > 127).astype(np.float32)
        debug_out["hair_mask"] = hair_u8.astype(np.float32)
        debug_out["hair_transition"] = (hair_transition > 127).astype(np.float32)
        debug_out["strict_keepout"] = strict_ko_u8.astype(np.float32)
        debug_out["occluder_prob"] = occ_prob
        debug_out["outer_unoccluded_face"] = (outer_u8 > 127).astype(np.float32)

    return (seamless_u8 > 127).astype(np.float32), strict_ko_u8.astype(np.float32)


def temporal_smooth_masks_by_shot(
    raw_masks: list[np.ndarray],
    keepouts: list[np.ndarray | None],
    has_person: list[bool],
    smooth_boxes: np.ndarray,
    shots: list[tuple[int, int]] | None = None,
) -> list[np.ndarray]:
    """Shot-aware 5-frame Gaussian temporal smoothing ``[0.10, 0.20, 0.40, 0.20, 0.10]``.

    Never bleeds across shot cuts, applies a spatial-jump guard to avoid lagging rapid head
    turns, and re-subtracts the current frame's ``strict_keepout`` after smoothing.
    """
    n = len(raw_masks)
    if n == 0:
        return []
    if n == 1:
        cur = raw_masks[0].astype(np.float32).copy() if has_person[0] else np.zeros_like(raw_masks[0], dtype=np.float32)
        if keepouts[0] is not None:
            cur[keepouts[0] >= 0.5] = 0.0
        return [np.clip(cur, 0.0, 1.0)]

    boxes = np.asarray(smooth_boxes, dtype=np.float32)
    centers = np.column_stack([0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])])
    scales = np.maximum(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]), 16.0)

    if not shots:
        norm_shots = [(0, n)]
    else:
        norm_shots = []
        for s, e in shots:
            s_c = max(0, min(n, int(s)))
            e_c = max(0, min(n, int(e)))
            if e_c > s_c:
                norm_shots.append((s_c, e_c))
        if not norm_shots:
            norm_shots = [(0, n)]

    smoothed: list[np.ndarray | None] = [None] * n

    def _neighbor_ok(i: int, j: int, shot_start: int, shot_end: int) -> bool:
        if j < shot_start or j >= shot_end:
            return False
        if not has_person[j]:
            return False
        dist = float(np.linalg.norm(centers[j] - centers[i]))
        if dist > 0.35 * float(scales[i]):
            return False
        s_max = max(float(scales[i]), float(scales[j]))
        s_min = min(float(scales[i]), float(scales[j]))
        if s_max / max(s_min, 1e-3) > 1.35:
            return False
        return True

    for shot_start, shot_end in norm_shots:
        for i in range(shot_start, shot_end):
            if not has_person[i]:
                smoothed[i] = np.zeros_like(raw_masks[i], dtype=np.float32)
                continue

            acc = raw_masks[i].astype(np.float32) * 0.40
            w_sum = 0.40

            ok_m1 = _neighbor_ok(i, i - 1, shot_start, shot_end)
            if ok_m1:
                acc = acc + raw_masks[i - 1].astype(np.float32) * 0.20
                w_sum += 0.20
                if _neighbor_ok(i, i - 2, shot_start, shot_end):
                    acc = acc + raw_masks[i - 2].astype(np.float32) * 0.10
                    w_sum += 0.10

            ok_p1 = _neighbor_ok(i, i + 1, shot_start, shot_end)
            if ok_p1:
                acc = acc + raw_masks[i + 1].astype(np.float32) * 0.20
                w_sum += 0.20
                if _neighbor_ok(i, i + 2, shot_start, shot_end):
                    acc = acc + raw_masks[i + 2].astype(np.float32) * 0.10
                    w_sum += 0.10

            cur = acc / w_sum
            ko = keepouts[i]
            if ko is not None:
                cur[ko >= 0.5] = 0.0
            smoothed[i] = np.clip(cur, 0.0, 1.0)

    # Defensive fallback for any frame index omitted from custom shot lists
    out: list[np.ndarray] = []
    for i in range(n):
        if smoothed[i] is not None:
            out.append(smoothed[i])
        else:
            cur = raw_masks[i].astype(np.float32).copy() if has_person[i] else np.zeros_like(raw_masks[i], dtype=np.float32)
            if keepouts[i] is not None:
                cur[keepouts[i] >= 0.5] = 0.0
            out.append(np.clip(cur, 0.0, 1.0))
    return out


def compute_feathered_alpha(
    mask_2d: np.ndarray,
    blend_feather: int,
    dilate_px: int = 0,
    hairline_inpaint_px: int | None = None,
) -> np.ndarray:
    """Compute an inward-tapered C1-smooth compositing alpha map in ``[0, 1]``.

    Guarantees:
    - ``alpha == 0.0`` strictly outside the (optionally dilated) mask support, yielding
      0.000 pixel diff on outer hair silhouette, ears, neck, shirt collar, hands, and background.
    - Smooth raised-cosine ``0.0 -> 1.0`` taper strictly inside the outer ring of width
      ``eff_feather`` (sitting harmlessly inside the uniform hair transition band).
    - ``alpha == 1.0`` across 100% of the interior face and the entire hair-skin contact line
      (zero two-layer ghosting at the hairline).
    """
    m = np.clip(mask_2d.astype(np.float32), 0.0, 1.0)
    h, w = m.shape[:2]

    if int(dilate_px) > 0 and np.any(m > 1e-4):
        d = int(dilate_px)
        dker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        m = cv2.dilate(m, dker)

    feather = int(blend_feather)
    if feather <= 0 or not np.any(m > 1e-4):
        return m

    if hairline_inpaint_px is not None and int(hairline_inpaint_px) > 0:
        scaled_hair = max(6, int(round(float(hairline_inpaint_px) * (min(h, w) / 480.0))))
        feather = min(feather, scaled_hair)

    support = (m >= 0.5).astype(np.uint8)
    if not support.any():
        return np.zeros_like(m, dtype=np.float32)

    dist_in = cv2.distanceTransform(support, cv2.DIST_L2, 5)
    max_dist = float(dist_in.max())
    eff_w = min(float(feather), max(2.0, 0.22 * max_dist))

    # Sub-pixel continuous inward distance: strictly 0 where m == 0, >= eff_w inside interior
    d_sub = np.where(support > 0, np.maximum(dist_in - 1.0, 0.0) + m, m)
    d_sub = np.where(m > 1e-4, d_sub, 0.0)
    t = np.clip(d_sub / max(eff_w, 1.0), 0.0, 1.0)
    alpha = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    alpha[m <= 1e-4] = 0.0
    return np.clip(alpha, 0.0, 1.0)


def _slice_pad_tensor(tensor: torch.Tensor, start: int, length: int) -> torch.Tensor:
    chunk = tensor[start : start + length]
    if chunk.shape[0] < length:
        pad_n = length - chunk.shape[0]
        tail = chunk[-1:].repeat((pad_n,) + (1,) * (chunk.ndim - 1))
        chunk = torch.cat([chunk, tail], dim=0)
    return chunk


def composite_preserve_outside(
    generated_video: torch.Tensor,
    source_video: torch.Tensor,
    soft_mask: torch.Tensor,
    width: int,
    height: int,
    blend_feather: int,
    dilate_px: int = 0,
    hairline_inpaint_px: int | None = None,
) -> torch.Tensor:
    """Composite generated video over source video using outer-ring inward-feathered soft_mask.

    Keeps ``alpha == 1.0`` across the face and hair-skin contact line (when ``soft_mask``
    includes the hairline transition band) and ``alpha == 0.0`` strictly on outer hair
    silhouette, ears, neck, shirt collar, foreground occluders, and background.
    """
    total_frames = int(generated_video.shape[0])
    gen_np = generated_video.detach().to("cpu", dtype=torch.float32).numpy()

    src_t = source_video
    if src_t.ndim == 3:
        src_t = src_t.unsqueeze(0)
    src_t = _slice_pad_tensor(src_t, 0, total_frames)
    src_np = src_t[:, :, :, :3].detach().to("cpu", dtype=torch.float32).numpy()

    msk_t = soft_mask
    if msk_t.ndim == 2:
        msk_t = msk_t.unsqueeze(0)
    msk_t = _slice_pad_tensor(msk_t, 0, total_frames)
    msk_np = msk_t.detach().to("cpu", dtype=torch.float32).numpy()

    out_np = np.empty_like(gen_np, dtype=np.float32)

    for idx in range(total_frames):
        src_f = src_np[idx]
        if src_f.shape[1] != width or src_f.shape[0] != height:
            interp = cv2.INTER_AREA if src_f.shape[1] >= width else cv2.INTER_LANCZOS4
            src_f = cv2.resize(src_f, (width, height), interpolation=interp)

        m = msk_np[idx]
        if m.shape[1] != width or m.shape[0] != height:
            m = cv2.resize(m, (width, height), interpolation=cv2.INTER_LINEAR)

        alpha = compute_feathered_alpha(
            m,
            blend_feather=int(blend_feather),
            dilate_px=int(dilate_px),
            hairline_inpaint_px=hairline_inpaint_px,
        )
        a = alpha[..., None]
        out_np[idx] = np.clip(a * gen_np[idx] + (1.0 - a) * src_f, 0.0, 1.0)

    return torch.from_numpy(out_np)


def recommended_window_frames(
    width: int,
    height: int,
    max_window_frames: int = 77,
    auto_window_by_res: bool = True,
) -> int:
    """Return a VRAM-safe Wan 2.2 ``4k+1`` (>=17) window length for ``(width, height)``."""
    aligned_max = max(17, ((int(max_window_frames) - 1) // 4) * 4 + 1)
    if not auto_window_by_res:
        return aligned_max

    pixels = int(width) * int(height)
    if pixels <= 480 * 896:
        cap = 77
    elif pixels <= 576 * 1088:
        cap = 57
    elif pixels <= 720 * 1280:
        cap = 41
    else:
        cap = 29
    return max(17, min(aligned_max, cap))


def plan_shot_windows(
    shot_start: int,
    shot_end: int,
    window_frames: int,
    overlap_frames: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Plan sliding Wan 2.2 windows strictly inside ``[shot_start, shot_end)``.

    Returns ``(windows, aligned_overlap)`` where each window tuple is
    ``(global_start, padded_wan_len, valid_out_len)`` with ``padded_wan_len`` always
    ``4k+1 >= 17`` and ``global_start + valid_out_len <= shot_end`` (zero cross-shot overlap).
    """
    shot_start = int(shot_start)
    shot_end = int(shot_end)
    shot_len = shot_end - shot_start

    win_len = max(17, ((int(window_frames) - 1) // 4) * 4 + 1)
    overlap = max(5, ((int(overlap_frames) - 1) // 4) * 4 + 1)
    if overlap >= win_len:
        overlap = 5
    stride = max(4, win_len - overlap)

    if shot_len <= 0:
        return [], overlap

    if shot_len <= win_len:
        padded = max(17, ((shot_len - 1 + 3) // 4) * 4 + 1)
        return [(shot_start, padded, shot_len)], overlap

    windows: list[tuple[int, int, int]] = []
    pos = 0
    while pos < shot_len:
        rem = shot_len - pos
        if rem <= win_len:
            tail_padded = max(17, ((rem - 1 + 3) // 4) * 4 + 1)
            windows.append((shot_start + pos, tail_padded, rem))
            break
        windows.append((shot_start + pos, win_len, win_len))
        pos += stride

    return windows, overlap


def slice_pad_within_shot(
    tensor: torch.Tensor,
    global_start: int,
    padded_wan_len: int,
    valid_out_len: int,
) -> torch.Tensor:
    """Slice ``[global_start : global_start + valid_out_len]`` and repeat its last frame to ``padded_wan_len``.

    Prevents any frames from an adjacent shot from ever leaking into a padded tail window.
    """
    chunk = tensor[global_start : global_start + valid_out_len]
    if chunk.shape[0] < padded_wan_len:
        pad_n = padded_wan_len - chunk.shape[0]
        tail = chunk[-1:].repeat((pad_n,) + (1,) * (chunk.ndim - 1))
        chunk = torch.cat([chunk, tail], dim=0)
    return chunk


def build_head_mask(
    h: int, w: int, box: np.ndarray, pose, pad_scale: float = 1.05, full_neck: bool = False
) -> np.ndarray:
    """Geometric head-with-hair mask (stops ~35% below chin unless ``full_neck=True``)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 20.0), max(y2 - y1, 20.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    rx = int(round(fw * 0.90 * pad_scale))
    ry_top = int(round(fh * 1.12 * pad_scale))
    ry_bot = int(round(fh * 0.74 * pad_scale))
    cy_shift = int(round(cy - 0.14 * fh))
    ry = int(round(0.5 * (ry_top + ry_bot)))
    cv2.ellipse(mask, (int(round(cx)), cy_shift), (max(rx, 8), max(ry, 8)), 0, 0, 360, 255, -1)

    if pose is not None and pose.body and len(pose.body.keypoints) > 1:
        neck = kp_xy(pose.body.keypoints[1], w, h)
        if neck is not None:
            if full_neck:
                tx, ty = neck[0], neck[1]
                thick = max(int(round(fw * 0.72 * pad_scale)), 12)
            else:
                tx = cx + 0.35 * (neck[0] - cx)
                ty = y2 + 0.35 * (neck[1] - y2)
                thick = max(int(round(fw * 0.58 * pad_scale)), 10)
            cv2.line(mask, (int(round(cx)), int(round(y2))), (int(round(tx)), int(round(ty))), 255, thick)

    return mask


def build_body_mask(h: int, w: int, box: np.ndarray, pose, pad_scale: float = 1.05) -> np.ndarray:
    """Geometric full-body character mask built from DWPose body and hand keypoints."""
    mask = build_head_mask(h, w, box, pose, pad_scale=pad_scale, full_neck=True)
    if pose is None:
        return mask

    fw = max(float(box[2] - box[0]), 24.0)
    limb_thick = max(int(round(fw * 0.85 * pad_scale)), 24)
    hand_r = max(int(round(fw * 0.45 * pad_scale)), 16)

    body = pose.body.keypoints if pose.body else []
    pts = {i: kp_xy(body[i], w, h) for i in range(len(body))}

    torso = [pts.get(i) for i in (2, 5, 11, 8) if pts.get(i) is not None]
    if len(torso) >= 3:
        poly = np.asarray(torso, dtype=np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        cv2.polylines(mask, [poly], True, 255, limb_thick)

    limbs = [
        (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (8, 11),
    ]
    for a, b in limbs:
        pa, pb = pts.get(a), pts.get(b)
        if pa is not None and pb is not None:
            cv2.line(
                mask,
                (int(round(pa[0])), int(round(pa[1]))),
                (int(round(pb[0])), int(round(pb[1]))),
                255,
                limb_thick,
            )

    for hand in (pose.left_hand, pose.right_hand):
        if not hand:
            continue
        for kp in hand:
            xy = kp_xy(kp, w, h)
            if xy is not None:
                cv2.circle(mask, (int(round(xy[0])), int(round(xy[1]))), hand_r, 255, -1)

    return mask
