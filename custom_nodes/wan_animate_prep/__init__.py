"""Wan 2.2 Animate automatic preprocessing and shot-aware seamless full-video replacement nodes for ComfyUI.

Zero extra pip dependencies:
- CUDA TorchScript DWPose (from comfyui_controlnet_aux, unloaded off GPU before diffusion)
- Shot detection + ArcFace multi-person identity lock + per-shot HyperSwap/GPEN same-source keyframe anchoring (shot_identity.py)
- Hairline-seamless BiSeNet/XSeg masking + 8x8 VAE alignment + 5-frame shot-bounded smoothing + resolution-adaptive windowing (masking.py)
"""

from __future__ import annotations

import logging
import math
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

import comfy.model_management as model_management
import comfy.samplers
import comfy.utils
import nodes
from comfy_extras.nodes_wan import WanAnimateToVideo

from .masking import (
    blockify_mask,
    build_body_mask,
    build_head_mask,
    composite_preserve_outside,
    crop_face_square,
    get_cached_onnx_net,
    plan_shot_windows,
    recommended_window_frames,
    resolve_block_size,
    segment_face_frame_seamless,
    slice_pad_within_shot,
    temporal_smooth_masks_by_shot,
)
from .shot_identity import (
    ArcFaceMatcher,
    PerShotAnchorSwapper,
    build_shot_segments,
    detect_shots,
    extract_face_box_from_pose,
)

_AUX_SRC = Path(__file__).resolve().parent.parent / "comfyui_controlnet_aux" / "src"


def _round16(val: float) -> int:
    return max(64, int(round(val / 16.0)) * 16)


def _choose_dimensions(src_w: int, src_h: int, short_side: int) -> tuple[int, int]:
    aspect = src_w / max(src_h, 1)
    if src_w >= src_h:
        h = _round16(short_side)
        w = _round16(h * aspect)
    else:
        w = _round16(short_side)
        h = _round16(w / aspect)
    return w, h


def _resize_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.shape[1] == width and img.shape[0] == height:
        return img
    interp = cv2.INTER_AREA if img.shape[1] >= width else cv2.INTER_LANCZOS4
    return cv2.resize(img, (width, height), interpolation=interp)


def _load_dwpose(device):
    if str(_AUX_SRC) not in sys.path:
        sys.path.insert(0, str(_AUX_SRC))
    # Legacy CMU OpenPose hand.py (unused by DWPose TorchScript) imports skimage.measure.label.
    if "skimage" not in sys.modules:
        try:
            import skimage.measure  # noqa: F401
        except ImportError:
            sk = types.ModuleType("skimage")
            sk_m = types.ModuleType("skimage.measure")
            sk_m.label = None
            sk.measure = sk_m
            sys.modules["skimage"] = sk
            sys.modules["skimage.measure"] = sk_m

    from custom_controlnet_aux.dwpose import DwposeDetector, draw_poses

    det = DwposeDetector.from_pretrained(
        "hr16/DWPose-TorchScript-BatchSize5",
        "hr16/yolox-onnx",
        det_filename="yolox_l.torchscript.pt",
        pose_filename="dw-ll_ucoco_384_bs5.torchscript.pt",
        torchscript_device=device,
    )
    return det, draw_poses


def _select_primary_pose_spatial(poses, w: int, h: int, prev_center: tuple[float, float] | None):
    if not poses:
        return None
    if len(poses) == 1:
        return poses[0]
    best = None
    best_score = -1e18
    diag = math.hypot(w, h)
    for p in poses:
        fbox = extract_face_box_from_pose(p, w, h)
        if fbox is not None:
            cx = 0.5 * (fbox[0] + fbox[2])
            cy = 0.5 * (fbox[1] + fbox[3])
            area = (fbox[2] - fbox[0]) * (fbox[3] - fbox[1])
        else:
            area = 100.0
            cx, cy = w * 0.5, h * 0.4
        score = math.sqrt(max(area, 1.0)) / max(diag, 1.0)
        if getattr(p, "body", None) is not None:
            score += float(getattr(p.body, "total_score", 0.0)) * 0.05
        if prev_center is not None:
            dist = math.hypot(cx - prev_center[0], cy - prev_center[1]) / max(diag, 1.0)
            score -= dist * 2.5
        if score > best_score:
            best_score = score
            best = p
    return best


def _interpolate_and_smooth_boxes_segment(
    boxes: list[tuple[float, float, float, float] | None], w: int, h: int, sigma: float = 2.0
) -> np.ndarray:
    """Interpolate and zero-lag Gaussian-smooth boxes strictly inside a single shot."""
    n = len(boxes)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    valid = [i for i, b in enumerate(boxes) if b is not None]
    if not valid:
        s = min(w, h) * 0.4
        return np.tile(
            np.array([w * 0.5 - s * 0.5, h * 0.25, w * 0.5 + s * 0.5, h * 0.25 + s], dtype=np.float32),
            (n, 1),
        )

    arr = np.zeros((n, 4), dtype=np.float32)
    for i in valid:
        arr[i] = boxes[i]

    first, last = valid[0], valid[-1]
    for i in range(0, first):
        arr[i] = arr[first]
    for i in range(last + 1, n):
        arr[i] = arr[last]
    for a, b in zip(valid[:-1], valid[1:]):
        if b - a > 1:
            for k in range(a + 1, b):
                t = (k - a) / float(b - a)
                arr[k] = (1.0 - t) * arr[a] + t * arr[b]

    if sigma > 0 and n >= 5:
        rad = max(2, int(round(sigma * 3)))
        xs = np.arange(-rad, rad + 1, dtype=np.float32)
        ker = np.exp(-0.5 * (xs / sigma) ** 2)
        ker /= ker.sum()
        padded = np.pad(arr, ((rad, rad), (0, 0)), mode="edge")
        smoothed = np.zeros_like(arr)
        for c in range(4):
            smoothed[:, c] = np.convolve(padded[:, c], ker, mode="valid")
        arr = smoothed
    return arr


def _fit_reference_rgb(rgb: np.ndarray, target_w: int, target_h: int, poses=None) -> np.ndarray:
    sh, sw = rgb.shape[:2]
    target_aspect = target_w / float(target_h)
    src_aspect = sw / float(sh)

    fbox = extract_face_box_from_pose(poses[0], sw, sh) if poses else None

    ratio_diff = max(target_aspect / src_aspect, src_aspect / target_aspect)
    if ratio_diff <= 1.55:
        if src_aspect > target_aspect:
            crop_w, crop_h = int(round(sh * target_aspect)), sh
        else:
            crop_w, crop_h = sw, int(round(sw / target_aspect))

        if fbox is not None:
            fcx = 0.5 * (fbox[0] + fbox[2])
            fcy = fbox[1] + 0.35 * (fbox[3] - fbox[1])
            x1 = int(round(fcx - crop_w * 0.5))
            y1 = int(round(fcy - crop_h * 0.30))
        else:
            x1 = (sw - crop_w) // 2
            y1 = (sh - crop_h) // 4

        x1 = max(0, min(sw - crop_w, x1))
        y1 = max(0, min(sh - crop_h, y1))
        crop = rgb[y1 : y1 + crop_h, x1 : x1 + crop_w]
        return cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    scale = min(target_w / float(sw), target_h / float(sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    fg = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    bg = cv2.GaussianBlur(cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA), (0, 0), 35)
    ox, oy = (target_w - nw) // 2, (target_h - nh) // 2
    bg[oy : oy + nh, ox : ox + nw] = fg
    return bg


def _has_nearby_person(valid_idxs: list[int], frame_idx: int, max_gap: int = 12) -> bool:
    if not valid_idxs:
        return False
    lo, hi = 0, len(valid_idxs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if valid_idxs[mid] < frame_idx:
            lo = mid + 1
        else:
            hi = mid
    d = abs(valid_idxs[lo] - frame_idx)
    if lo > 0:
        d = min(d, abs(valid_idxs[lo - 1] - frame_idx))
    return d <= max_gap


class WanAnimateAutoPreprocess:
    """Shot-aware, multi-person-locked, hairline-seamless Wan 2.2 Animate preprocessor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_frames": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "mode": (
                    ["face", "head", "body"],
                    {
                        "default": "face",
                        "tooltip": "face=纯换脸无感模式（BiSeNet+XSeg+发际线过渡带，保原发型/耳朵/脖子/衣领/前景手）；head=换整头含发型；body=全身替换",
                    },
                ),
                "short_side": (
                    "INT",
                    {
                        "default": 480,
                        "min": 256,
                        "max": 1088,
                        "step": 16,
                        "tooltip": "输出短边像素（16 的倍数）：480 极速，576/720 发丝和五官更细腻（自动缩窗防 12GB 爆显存）",
                    },
                ),
                "mask_pad": (
                    "FLOAT",
                    {
                        "default": 1.05,
                        "min": 0.5,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "遮罩微调扩张系数（face 模式严守脖子/衣领/耳朵禁区；head/body 整体缩放）",
                    },
                ),
                "face_crop_scale": (
                    "FLOAT",
                    {
                        "default": 1.35,
                        "min": 1.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "驱动表情 512x512 裁切倍率（官方默认 1.3）",
                    },
                ),
            },
            "optional": {
                "target_person_image": (
                    "IMAGE",
                    {
                        "tooltip": "【多人物选填】上传原视频中需要被替换的那一个人的脸照；不连则自动锁定主人物，确保配角/空镜头绝不误换",
                    },
                ),
                "mask_block_size": (
                    ["auto", "8", "16", "32"],
                    {
                        "default": "auto",
                        "tooltip": "遮罩对齐块大小：auto（face=8px 对齐 Wan 3D VAE，head=16px，body=32px）",
                    },
                ),
                "exclude_occluders": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "face 模式下叠加 XSeg 排除前景遮挡物（手/杯子/麦克风等），并始终严格反扣耳朵/脖子/衣领",
                    },
                ),
                "hairline_inpaint_px": (
                    "INT",
                    {
                        "default": 16,
                        "min": 0,
                        "max": 48,
                        "step": 4,
                        "tooltip": "发际线/鬓角向头发内部外扩联合重绘像素：12~20 让发丝接触点由 Wan 2.2 一体生成彻底消除漂移；0=严格发际线硬切",
                    },
                ),
                "per_shot_ref": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "开启后自动切镜，并为每个镜头/妆造段自动生成同源定妆参考图（锁死当下发型/衣领/光照，完美适配长视频换装）",
                    },
                ),
                "auto_lock_identity": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "开启后用 ArcFace 锁定目标人物身份（未接 target_person_image 时自动锁定出现最多的主角，防止多人视频串人）",
                    },
                ),
                "id_threshold": (
                    "FLOAT",
                    {
                        "default": 0.32,
                        "min": 0.10,
                        "max": 0.75,
                        "step": 0.02,
                        "tooltip": "ArcFace 身份匹配阈值（越大越严格，推荐 0.30~0.38）",
                    },
                ),
                "shot_cut_threshold": (
                    "FLOAT",
                    {
                        "default": 0.42,
                        "min": 0.15,
                        "max": 0.85,
                        "step": 0.02,
                        "tooltip": "自动切镜/换光检测阈值（越小越敏感，默认 0.42）",
                    },
                ),
                "gen_plan": (
                    "WAN_GEN_PLAN",
                    {
                        "tooltip": "【黄金组合】接入 Stage 1 (Qwen-Image 2.1) 的 gen_plan：直接复用切镜、目标锁定与 1024px 写实换脸定妆锚点，跳过传统 GAN 换脸",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "INT", "INT", "INT", "MASK", "WAN_SHOT_PLAN")
    RETURN_NAMES = (
        "ref_image",
        "pose_video",
        "face_video",
        "background_video",
        "character_mask",
        "width",
        "height",
        "frame_count",
        "soft_mask",
        "shot_plan",
    )
    FUNCTION = "process"
    CATEGORY = "Wan2.2 Animate"

    def process(
        self,
        video_frames,
        reference_image,
        mode,
        short_side,
        mask_pad,
        face_crop_scale,
        target_person_image=None,
        mask_block_size="auto",
        exclude_occluders=True,
        hairline_inpaint_px=16,
        per_shot_ref=True,
        auto_lock_identity=True,
        id_threshold=0.32,
        shot_cut_threshold=0.42,
        gen_plan=None,
    ):
        n_frames, src_h, src_w, _ = video_frames.shape
        gen_segments = None
        if (
            gen_plan is not None
            and isinstance(gen_plan, dict)
            and gen_plan.get("segments")
            and int(gen_plan.get("frame_count", n_frames)) == n_frames
        ):
            gen_segments = gen_plan["segments"]
            if gen_plan.get("width") and gen_plan.get("height"):
                width, height = int(gen_plan["width"]), int(gen_plan["height"])
            else:
                width, height = _choose_dimensions(src_w, src_h, int(short_side))
        else:
            width, height = _choose_dimensions(src_w, src_h, int(short_side))

        run_pose_frame = [True] * n_frames
        if gen_segments is not None:
            run_pose_frame = [False] * n_frames
            for gseg in gen_segments:
                if bool(gseg.get("has_target", True)):
                    gs = max(0, int(gseg["start"]))
                    ge = min(n_frames, int(gseg["end"]))
                    for fi in range(gs, ge):
                        run_pose_frame[fi] = True

        resolved_block = resolve_block_size(mode, str(mask_block_size))
        eff_hairline_px = int(hairline_inpaint_px) if mode == "face" else 0

        device = model_management.get_torch_device()
        detector, draw_poses = _load_dwpose(device=device)
        pbar = comfy.utils.ProgressBar(n_frames + 2)

        try:
            ref_np = np.clip((reference_image[0, :, :, :3].detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            ref_poses = detector.detect_poses(ref_np)
            ref_pose = ref_poses[0] if ref_poses else None
            fitted_ref = _fit_reference_rgb(ref_np, width, height, poses=ref_poses)
            pbar.update(1)

            target_person_np = None
            target_person_pose = None
            if target_person_image is not None:
                target_person_np = np.clip(
                    (target_person_image[0, :, :, :3].detach().cpu().numpy() * 255.0), 0, 255
                ).astype(np.uint8)
                tp_poses = detector.detect_poses(target_person_np)
                target_person_pose = tp_poses[0] if tp_poses else None
            pbar.update(1)

            frames_rgb: list[np.ndarray] = []
            all_poses_per_frame: list[list] = []
            for idx in range(n_frames):
                model_management.throw_exception_if_processing_interrupted()
                f_np = np.clip((video_frames[idx, :, :, :3].detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
                f_np = _resize_rgb(f_np, width, height)
                frames_rgb.append(f_np)
                if run_pose_frame[idx]:
                    all_poses_per_frame.append(detector.detect_poses(f_np) or [])
                else:
                    all_poses_per_frame.append([])
                pbar.update(1)
        finally:
            # Release TorchScript DWPose weights off CUDA before diffusion runs
            try:
                wb = detector.dw_pose_estimation
                if getattr(wb, "det", None) is not None and hasattr(wb.det, "to"):
                    wb.det.to("cpu")
                if getattr(wb, "pose", None) is not None and hasattr(wb.pose, "to"):
                    wb.pose.to("cpu")
                wb.det = None
                wb.pose = None
                wb.det_filename = None
                wb.pose_filename = None
            except Exception:
                pass
            del detector
            model_management.soft_empty_cache()

        # 1. Automatic shot & lighting/costume boundary detection (or reuse Stage 1 gen_plan)
        if gen_segments is not None:
            shots = [(max(0, int(g["start"])), min(n_frames, int(g["end"]))) for g in gen_segments]
            logging.info(
                "WanAnimateAutoPreprocess: reusing %d shot(s) from Stage 1 gen_plan across %d frames (%dx%d): %s",
                len(shots),
                n_frames,
                width,
                height,
                shots,
            )
        else:
            shots = detect_shots(frames_rgb, cut_threshold=float(shot_cut_threshold), min_shot_frames=6)
            logging.info(
                "WanAnimateAutoPreprocess: detected %d shot(s) across %d frames (%dx%d): %s",
                len(shots),
                n_frames,
                width,
                height,
                shots,
            )

        # 2. Multi-person ArcFace identity locking & per-frame target pose selection
        use_identity = (target_person_np is not None) or bool(auto_lock_identity)
        if use_identity and gen_segments is not None:
            # Stage 1 gen_plan already ran shot detection + ArcFace target locking.
            # Skip redundant per-frame ArcFace on single-person target shots (max_poses <= 1),
            # and run ArcFace tracking ONLY on multi-person target shots (max_poses > 1).
            primary_poses = [None] * n_frames
            raw_boxes = [None] * n_frames
            selected_sims = [-1.0] * n_frames

            single_person_shots: list[tuple[int, int]] = []
            single_person_frames = 0
            single_person_anchor_cand: tuple[int, int] | None = None  # (shot_len, anchor_idx)
            multi_person_shots: list[tuple[int, int]] = []
            multi_person_frames = 0
            non_target_shots = 0

            for (s, e), gseg in zip(shots, gen_segments):
                if not bool(gseg.get("has_target", True)):
                    non_target_shots += 1
                    continue
                max_poses = max((len(all_poses_per_frame[i]) for i in range(s, e)), default=0)
                if max_poses <= 1:
                    single_person_shots.append((s, e))
                    single_person_frames += max(0, e - s)
                    for idx in range(s, e):
                        poses_i = all_poses_per_frame[idx]
                        if poses_i:
                            chosen = poses_i[0]
                            primary_poses[idx] = chosen
                            raw_boxes[idx] = extract_face_box_from_pose(chosen, width, height)
                            selected_sims[idx] = 1.0
                    anc_idx = int(gseg.get("anchor_idx", -1))
                    if s <= anc_idx < e and all_poses_per_frame[anc_idx]:
                        s_len = e - s
                        if single_person_anchor_cand is None or s_len > single_person_anchor_cand[0]:
                            single_person_anchor_cand = (s_len, anc_idx)
                else:
                    multi_person_shots.append((s, e))
                    multi_person_frames += max(0, e - s)

            cluster_count = 0
            if multi_person_shots:
                eff_target_rgb = target_person_np
                eff_target_pose = target_person_pose
                if eff_target_rgb is None and single_person_anchor_cand is not None:
                    ref_idx = single_person_anchor_cand[1]
                    eff_target_rgb = frames_rgb[ref_idx]
                    eff_target_pose = all_poses_per_frame[ref_idx][0]
                matcher = ArcFaceMatcher()
                mp_poses, mp_boxes, mp_sims, _target_emb, cluster_count = matcher.track_target_person(
                    frames_rgb,
                    all_poses_per_frame,
                    multi_person_shots,
                    target_person_rgb=eff_target_rgb,
                    target_person_pose=eff_target_pose,
                    id_threshold=float(id_threshold),
                    auto_lock_identity=bool(auto_lock_identity),
                )
                for s, e in multi_person_shots:
                    for idx in range(s, e):
                        primary_poses[idx] = mp_poses[idx]
                        raw_boxes[idx] = mp_boxes[idx]
                        selected_sims[idx] = mp_sims[idx]

            logging.info(
                "WanAnimateAutoPreprocess: gen_plan identity fast-path — "
                "%d single-person shot(s) (%d frames, ArcFace skipped), "
                "%d multi-person shot(s) (%d frames, ArcFace %s, clusters=%d), "
                "%d non-target shot(s) skipped (matched=%d/%d frames)",
                len(single_person_shots),
                single_person_frames,
                len(multi_person_shots),
                multi_person_frames,
                ("explicit target_person" if target_person_np is not None else "auto-lock")
                if multi_person_shots
                else "not needed",
                cluster_count,
                non_target_shots,
                sum(1 for p in primary_poses if p is not None),
                n_frames,
            )
        elif use_identity:
            matcher = ArcFaceMatcher()
            primary_poses, raw_boxes, selected_sims, _target_emb, cluster_count = matcher.track_target_person(
                frames_rgb,
                all_poses_per_frame,
                shots,
                target_person_rgb=target_person_np,
                target_person_pose=target_person_pose,
                id_threshold=float(id_threshold),
                auto_lock_identity=bool(auto_lock_identity),
            )
            logging.info(
                "WanAnimateAutoPreprocess: ArcFace tracking (%s, clusters=%d, matched=%d/%d frames)",
                "explicit target_person" if target_person_np is not None else "auto-lock",
                cluster_count,
                sum(1 for p in primary_poses if p is not None),
                n_frames,
            )
        else:
            primary_poses = [None] * n_frames
            raw_boxes = [None] * n_frames
            selected_sims = [0.0] * n_frames
            for s, e in shots:
                prev_center = None
                for idx in range(s, e):
                    chosen = _select_primary_pose_spatial(all_poses_per_frame[idx], width, height, prev_center)
                    primary_poses[idx] = chosen
                    fbox = extract_face_box_from_pose(chosen, width, height) if chosen is not None else None
                    raw_boxes[idx] = fbox
                    if fbox is not None:
                        prev_center = (0.5 * (fbox[0] + fbox[2]), 0.5 * (fbox[1] + fbox[3]))
                        selected_sims[idx] = 1.0

        # 3. Build shot segments (best frontal/sharp anchor per shot + target presence flag)
        segments = build_shot_segments(
            frames_rgb,
            shots,
            primary_poses,
            raw_boxes,
            selected_sims,
            extract_box_fn=extract_face_box_from_pose,
        )

        # 4. Per-shot box smoothing & per-shot cutaway protection (never bleeds across shot cuts!)
        smooth_boxes = np.zeros((n_frames, 4), dtype=np.float32)
        has_person = [False] * n_frames
        for seg in segments:
            seg_len = seg.end - seg.start
            if not seg.has_target:
                s_side = min(width, height) * 0.4
                smooth_boxes[seg.start : seg.end] = np.array(
                    [width * 0.5 - s_side * 0.5, height * 0.25, width * 0.5 + s_side * 0.5, height * 0.25 + s_side],
                    dtype=np.float32,
                )
                continue
            seg_boxes = raw_boxes[seg.start : seg.end]
            smooth_boxes[seg.start : seg.end] = _interpolate_and_smooth_boxes_segment(
                seg_boxes, width, height, sigma=2.0
            )
            local_valid = [k for k in range(seg_len) if primary_poses[seg.start + k] is not None]
            for k in range(seg_len):
                has_person[seg.start + k] = _has_nearby_person(local_valid, k, max_gap=12)

        # 5. Per-shot keyframe anchor generation (prefer Stage 1 Qwen-Image 2.1 gen_plan when provided)
        use_gen_anchors = gen_segments is not None and len(gen_segments) == len(segments)
        swapper = (
            None
            if use_gen_anchors
            else (PerShotAnchorSwapper() if (bool(per_shot_ref) and mode in ("face", "head")) else None)
        )
        shot_plan_entries = []
        primary_shot_ref_rgb = fitted_ref
        found_primary_ref = False

        for seg_idx, seg in enumerate(segments):
            shot_ref_rgb = fitted_ref
            seg_has_target = bool(seg.has_target)
            seg_anchor_frame = int(seg.anchor_frame)

            if use_gen_anchors:
                gseg = gen_segments[seg_idx]
                if not bool(gseg.get("has_target", True)):
                    seg_has_target = False
                    for fi in range(seg.start, seg.end):
                        has_person[fi] = False
                elif gseg.get("anchor_image") is not None:
                    anc_t = gseg["anchor_image"]
                    anc_np = np.clip(anc_t[0, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                    shot_ref_rgb = _resize_rgb(anc_np, width, height)
                    seg_anchor_frame = int(gseg.get("anchor_idx", seg_anchor_frame))
                    logging.info(
                        "WanAnimateAutoPreprocess: Shot %d [%d..%d) anchor=f%d -> using Stage 1 Qwen-Image 2.1 photorealistic anchor",
                        seg.shot_index,
                        seg.start,
                        seg.end,
                        seg_anchor_frame,
                    )
            elif swapper is not None and seg_has_target and seg_anchor_frame >= 0:
                ai = seg_anchor_frame
                try:
                    swapped_anchor = swapper.swap_anchor_frame(
                        frames_rgb[ai],
                        primary_poses[ai],
                        smooth_boxes[ai],
                        ref_np,
                        source_ref_pose=ref_pose,
                        enhance_blend=0.72,
                    )
                    shot_ref_rgb = _resize_rgb(swapped_anchor, width, height)
                    logging.info(
                        "WanAnimateAutoPreprocess: Shot %d [%d..%d) anchor=f%d -> generated same-source keyframe ref",
                        seg.shot_index,
                        seg.start,
                        seg.end,
                        ai,
                    )
                except Exception as exc:
                    logging.warning(
                        "WanAnimateAutoPreprocess: Shot %d anchor swap failed (%s); falling back to fitted ref.",
                        seg.shot_index,
                        exc,
                    )
                    shot_ref_rgb = fitted_ref

            if seg_has_target and not found_primary_ref:
                primary_shot_ref_rgb = shot_ref_rgb
                found_primary_ref = True

            shot_ref_tensor = torch.from_numpy(shot_ref_rgb.astype(np.float32) * (1.0 / 255.0)).unsqueeze(0)
            shot_plan_entries.append(
                {
                    "shot_index": seg.shot_index,
                    "start": seg.start,
                    "end": seg.end,
                    "has_target": seg_has_target,
                    "anchor_frame": seg_anchor_frame,
                    "valid_frames": seg.valid_frames if seg_has_target else 0,
                    "ref_image": shot_ref_tensor,
                }
            )

        # 6. Hairline-seamless face masking (strictly excluding neck/collar/ears/hands)
        bisenet = None
        xseg = None
        if mode == "face":
            bisenet = get_cached_onnx_net("WAN_ANIMATE_BISENET_ONNX", "bisenet_resnet_34.onnx")
            if bisenet is None:
                logging.warning(
                    "WanAnimateAutoPreprocess: bisenet_resnet_34.onnx not found; falling back to 68-pt facial polygon."
                )
            if exclude_occluders:
                xseg = get_cached_onnx_net("WAN_ANIMATE_XSEG_ONNX", "xseg_3.onnx")
                if xseg is None:
                    logging.warning(
                        "WanAnimateAutoPreprocess: xseg_3.onnx not found; proceeding with BiSeNet face parsing only."
                    )

        raw_masks: list[np.ndarray] = []
        keepouts: list[np.ndarray | None] = []
        timings: dict[str, list[float]] = {"bisenet": [], "xseg": []}

        prev_threads = cv2.getNumThreads()
        try:
            if mode == "face":
                cv2.setNumThreads(min(8, max(4, os.cpu_count() or 8)))
            for idx in range(n_frames):
                model_management.throw_exception_if_processing_interrupted()
                if not has_person[idx]:
                    raw_masks.append(np.zeros((height, width), dtype=np.float32))
                    keepouts.append(None)
                elif mode == "face":
                    fg_f, ko_f = segment_face_frame_seamless(
                        frames_rgb[idx],
                        smooth_boxes[idx],
                        primary_poses[idx],
                        bisenet,
                        xseg,
                        bool(exclude_occluders),
                        float(mask_pad),
                        hairline_inpaint_px=eff_hairline_px,
                        timings=timings,
                    )
                    raw_masks.append(fg_f)
                    keepouts.append(ko_f)
                elif mode == "body":
                    raw_u8 = build_body_mask(height, width, smooth_boxes[idx], primary_poses[idx], pad_scale=float(mask_pad))
                    raw_masks.append((raw_u8 > 127).astype(np.float32))
                    keepouts.append(None)
                else:
                    raw_u8 = build_head_mask(
                        height, width, smooth_boxes[idx], primary_poses[idx], pad_scale=float(mask_pad), full_neck=False
                    )
                    raw_masks.append((raw_u8 > 127).astype(np.float32))
                    keepouts.append(None)
        finally:
            cv2.setNumThreads(prev_threads)

        if mode == "face" and timings["bisenet"]:
            avg_b = float(np.mean(timings["bisenet"]))
            avg_x = float(np.mean(timings["xseg"])) if timings["xseg"] else 0.0
            logging.info(
                "WanAnimateAutoPreprocess(face, block=%d, hairline=%dpx): %d frames segmented — BiSeNet=%.1f ms/f, XSeg=%.1f ms/f",
                resolved_block,
                eff_hairline_px,
                len(timings["bisenet"]),
                avg_b,
                avg_x,
            )

        # 7. Shot-bounded 5-frame Gaussian temporal smoothing (zero cross-shot bleed!)
        smoothed_masks = temporal_smooth_masks_by_shot(
            raw_masks, keepouts, has_person, smooth_boxes, shots=shots
        )
        del raw_masks, keepouts

        # 8. Assemble output tensors (exact original frame count preserved).
        # Use float16 for long videos (> ~200f @ 480p) to halve host RAM (~15 GB -> ~7.5 GB on 1000f);
        # float16 has 10-bit mantissa (4x finer than 8-bit video pixels) and WanAnimateReplaceFullVideo
        # upcasts only the active 77f window to float32.
        use_compact_f16 = (n_frames * height * width) > 80_000_000
        out_np_dtype = np.float16 if use_compact_f16 else np.float32
        pose_out = np.empty((n_frames, height, width, 3), dtype=out_np_dtype)
        face_out = np.empty((n_frames, 512, 512, 3), dtype=out_np_dtype)
        bg_out = np.empty((n_frames, height, width, 3), dtype=out_np_dtype)
        mask_out = np.empty((n_frames, height, width), dtype=out_np_dtype)
        soft_mask_out = np.empty((n_frames, height, width), dtype=out_np_dtype)

        for idx in range(n_frames):
            frame = frames_rgb[idx]
            frames_rgb[idx] = None
            pose = primary_poses[idx]
            box = smooth_boxes[idx]

            pose_rgb = (
                draw_poses([pose], height, width, draw_body=True, draw_hand=True, draw_face=False)
                if pose is not None
                else np.zeros((height, width, 3), dtype=np.uint8)
            )
            face_rgb = crop_face_square(frame, box, out_size=512, pad_scale=float(face_crop_scale))

            sm = smoothed_masks[idx]
            smoothed_masks[idx] = None
            if not has_person[idx] or not np.any(sm > 0.01):
                mask_u8 = np.zeros((height, width), dtype=np.uint8)
                soft_f = np.zeros((height, width), dtype=np.float32)
            else:
                bin_u8 = (sm >= 0.45).astype(np.uint8) * 255
                mask_u8 = blockify_mask(bin_u8, block=resolved_block)
                soft_f = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=1.2)
                soft_f = np.clip(soft_f, 0.0, 1.0)

            bg_rgb = np.where(mask_u8[..., None] > 127, 0, frame).astype(np.uint8)

            pose_out[idx] = pose_rgb * (1.0 / 255.0)
            face_out[idx] = face_rgb * (1.0 / 255.0)
            bg_out[idx] = bg_rgb * (1.0 / 255.0)
            mask_out[idx] = (mask_u8 > 127).astype(out_np_dtype)
            soft_mask_out[idx] = soft_f
        del frames_rgb, smoothed_masks

        ref_tensor = torch.from_numpy(primary_shot_ref_rgb.astype(np.float32) * (1.0 / 255.0)).unsqueeze(0)
        shot_plan = {
            "width": int(width),
            "height": int(height),
            "total_frames": int(n_frames),
            "hairline_inpaint_px": int(eff_hairline_px),
            "per_shot_ref": bool(per_shot_ref),
            "shots": shot_plan_entries,
        }

        return (
            ref_tensor,
            torch.from_numpy(pose_out),
            torch.from_numpy(face_out),
            torch.from_numpy(bg_out),
            torch.from_numpy(mask_out),
            int(width),
            int(height),
            int(n_frames),
            torch.from_numpy(soft_mask_out),
            shot_plan,
        )


def _resize_video_tensor_cpu(video_tensor: torch.Tensor, start: int, end: int, width: int, height: int) -> torch.Tensor:
    chunk = video_tensor[start:end, :, :, :3].detach().to("cpu", dtype=torch.float32)
    if chunk.shape[1] == height and chunk.shape[2] == width:
        return chunk.clone()
    src_np = chunk.numpy()
    out_np = np.empty((src_np.shape[0], height, width, 3), dtype=np.float32)
    interp = cv2.INTER_AREA if src_np.shape[2] >= width else cv2.INTER_LANCZOS4
    for i in range(src_np.shape[0]):
        out_np[i] = np.clip(cv2.resize(src_np[i], (width, height), interpolation=interp), 0.0, 1.0)
    return torch.from_numpy(out_np)


class WanAnimateReplaceFullVideo:
    """Shot-aware, resolution-adaptive full-video Wan 2.2 Animate replacement with per-shot keyframe refs & cutaway passthrough."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "clip_vision_output": ("CLIP_VISION_OUTPUT",),
                "reference_image": ("IMAGE",),
                "pose_video": ("IMAGE",),
                "face_video": ("IMAGE",),
                "background_video": ("IMAGE",),
                "character_mask": ("MASK",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "window_frames": ("INT", {"default": 77, "min": 17, "max": 121, "step": 4, "tooltip": "内部单窗最大推理帧数（开启自适应后 576p 自动≤57f、720p 自动≤41f 防爆显存）"}),
                "overlap_frames": ("INT", {"default": 5, "min": 5, "max": 17, "step": 4, "tooltip": "同镜头相邻窗口重叠锚定帧数（切镜处自动重置，绝不串帧）"}),
            },
            "optional": {
                "source_video": ("IMAGE",),
                "blend_mask": ("MASK",),
                "preserve_outside_mask": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "开启后仅在平滑外扩人脸过渡区内取生成结果，外圈头发/耳朵/脖子/衣领/背景 100% 保留原视频像素",
                    },
                ),
                "blend_feather": (
                    "INT",
                    {
                        "default": 10,
                        "min": 0,
                        "max": 64,
                        "step": 2,
                        "tooltip": "外圈羽化过渡像素半径（自动限幅在发际线过渡带内，确保头发×皮肤接触线 100% 无缝）",
                    },
                ),
                "shot_plan": (
                    "WAN_SHOT_PLAN",
                    {
                        "tooltip": "接 WanAnimateAutoPreprocess 的 shot_plan 输出：启用按镜头独立定妆、切镜重置与空镜头直通跳过",
                    },
                ),
                "clip_vision": (
                    "CLIP_VISION",
                    {
                        "tooltip": "接 CLIPVisionLoader 输出：多镜头换妆造时自动为每个镜头的同源定妆照实时编码专属 CLIP 特征",
                    },
                ),
                "auto_window_by_res": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "按分辨率自动收缩单窗帧数适配 12GB 显存（480p≤77f，576p≤57f，720p≤41f）",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "Wan2.2 Animate"

    def generate(
        self,
        model,
        positive,
        negative,
        vae,
        clip_vision_output,
        reference_image,
        pose_video,
        face_video,
        background_video,
        character_mask,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        window_frames,
        overlap_frames,
        source_video=None,
        blend_mask=None,
        preserve_outside_mask=True,
        blend_feather=10,
        shot_plan=None,
        clip_vision=None,
        auto_window_by_res=True,
    ):
        total_frames = int(background_video.shape[0])
        height = int(background_video.shape[1])
        width = int(background_video.shape[2])

        eff_window_frames = recommended_window_frames(
            width, height, max_window_frames=int(window_frames), auto_window_by_res=bool(auto_window_by_res)
        )

        if shot_plan is not None and isinstance(shot_plan, dict) and shot_plan.get("shots"):
            shots = shot_plan["shots"]
            hairline_px = shot_plan.get("hairline_inpaint_px", None)
        else:
            shots = [
                {
                    "shot_index": 0,
                    "start": 0,
                    "end": total_frames,
                    "has_target": True,
                    "anchor_frame": 0,
                    "valid_frames": total_frames,
                    "ref_image": reference_image,
                }
            ]
            hairline_px = None

        bypass_injs = model.get_injections("bypass_lora") or [] if hasattr(model, "get_injections") else []
        use_tiled_vae = min(width, height) >= 720
        logging.info(
            "WanAnimateReplaceFullVideo: %d frames (%dx%d), eff_window=%d (req=%d, auto=%s), %d shot(s), bypass_loras=%d, vae_tiled=%s",
            total_frames,
            width,
            height,
            eff_window_frames,
            int(window_frames),
            bool(auto_window_by_res),
            len(shots),
            len(bypass_injs),
            use_tiled_vae,
        )

        # Pre-encode per-shot CLIPVision outputs upfront BEFORE Wan 2.2 14B loads onto GPU,
        # avoiding repeated 1.2 GB CLIPVision <-> Wan2.2 / WanVAE VRAM eviction thrashing mid-loop.
        shot_clip_outputs: dict[int, object] = {}
        if clip_vision is not None:
            for idx_pos, s in enumerate(shots):
                if not bool(s.get("has_target", True)):
                    continue
                s_ref = s.get("ref_image", None)
                if s_ref is None:
                    s_ref = reference_image
                shot_clip_outputs[idx_pos] = clip_vision.encode_image(s_ref, crop=False)
            # Release CLIPVision off GPU before 14B diffusion starts so WanVAE & Wan2.2 get full VRAM
            try:
                patcher = getattr(clip_vision, "patcher", None)
                if patcher is not None:
                    for lm in list(model_management.current_loaded_models):
                        if lm.model is patcher:
                            lm.model_unload()
                            model_management.current_loaded_models.remove(lm)
                            break
                    model_management.soft_empty_cache()
            except Exception:
                pass

        decoder = nodes.VAEDecodeTiled() if use_tiled_vae else nodes.VAEDecode()
        out_cpu_dtype = torch.float16 if (total_frames * height * width) > 80_000_000 else torch.float32
        shot_outputs: list[torch.Tensor] = []
        global_window_counter = 0

        for idx_pos, s in enumerate(shots):
            model_management.throw_exception_if_processing_interrupted()
            s_idx = int(s.get("shot_index", 0))
            s_start = max(0, int(s["start"]))
            s_end = min(total_frames, int(s["end"]))
            s_len = s_end - s_start
            if s_len <= 0:
                continue

            if not bool(s.get("has_target", True)):
                logging.info(
                    "WanAnimateReplaceFullVideo: Shot %d [%d..%d) (%df) has no target person -> passthrough (skipped diffusion)",
                    s_idx,
                    s_start,
                    s_end,
                    s_len,
                )
                src_for_pass = source_video if source_video is not None else background_video
                shot_outputs.append(_resize_video_tensor_cpu(src_for_pass, s_start, s_end, width, height).to(dtype=out_cpu_dtype))
                continue

            shot_ref = s.get("ref_image", None)
            if shot_ref is None:
                shot_ref = reference_image

            shot_clip_out = shot_clip_outputs.get(idx_pos, clip_vision_output)

            windows, eff_overlap = plan_shot_windows(s_start, s_end, eff_window_frames, int(overlap_frames))
            logging.info(
                "WanAnimateReplaceFullVideo: Shot %d [%d..%d) (%df) -> %d window(s), overlap=%d, anchor=f%d",
                s_idx,
                s_start,
                s_end,
                s_len,
                len(windows),
                eff_overlap,
                int(s.get("anchor_frame", -1)),
            )

            shot_chunks: list[torch.Tensor] = []
            prev_tail: torch.Tensor | None = None  # ALWAYS reset at shot boundaries!

            for wi, (w_start, w_wan_len, w_valid_len) in enumerate(windows):
                model_management.throw_exception_if_processing_interrupted()
                logging.info(
                    "WanAnimateReplaceFullVideo: Shot %d window %d/%d (start=%d, wan_len=%d, valid=%d, continue=%s)",
                    s_idx,
                    wi + 1,
                    len(windows),
                    w_start,
                    w_wan_len,
                    w_valid_len,
                    prev_tail is not None,
                )

                pose_slice = slice_pad_within_shot(pose_video, w_start, w_wan_len, w_valid_len).to(dtype=torch.float32)
                face_slice = slice_pad_within_shot(face_video, w_start, w_wan_len, w_valid_len).to(dtype=torch.float32)
                bg_slice = slice_pad_within_shot(background_video, w_start, w_wan_len, w_valid_len).to(dtype=torch.float32)
                mask_slice = slice_pad_within_shot(character_mask, w_start, w_wan_len, w_valid_len).to(dtype=torch.float32)

                cond_out = WanAnimateToVideo.execute(
                    positive,
                    negative,
                    vae,
                    width,
                    height,
                    w_wan_len,
                    1,
                    eff_overlap,
                    0,
                    reference_image=shot_ref,
                    clip_vision_output=shot_clip_out,
                    face_video=face_slice,
                    pose_video=pose_slice,
                    continue_motion=prev_tail,
                    background_video=bg_slice,
                    character_mask=mask_slice,
                )
                w_pos, w_neg, w_latent, trim_latent, trim_image, _ = cond_out.result

                (sampled_latent,) = nodes.common_ksampler(
                    model,
                    int(seed) + global_window_counter,
                    int(steps),
                    float(cfg),
                    sampler_name,
                    scheduler,
                    w_pos,
                    w_neg,
                    w_latent,
                    denoise=1.0,
                )
                global_window_counter += 1

                trimmed = {"samples": sampled_latent["samples"][:, :, int(trim_latent) :]}
                if use_tiled_vae:
                    (decoded,) = decoder.decode(vae, trimmed, tile_size=512, overlap=64, temporal_size=32, temporal_overlap=8)
                else:
                    (decoded,) = decoder.decode(vae, trimmed)
                decoded_f32 = decoded[:w_valid_len].detach().to("cpu", dtype=torch.float32)
                prev_tail = decoded_f32[-eff_overlap:].clone()
                decoded_cpu = decoded_f32.to(dtype=out_cpu_dtype) if out_cpu_dtype != torch.float32 else decoded_f32

                if wi == 0:
                    shot_chunks.append(decoded_cpu)
                else:
                    blend_n = min(int(trim_image), int(shot_chunks[-1].shape[0]), int(decoded_cpu.shape[0]))
                    if blend_n > 0:
                        prev_chunk = shot_chunks[-1].clone()
                        for bi in range(blend_n):
                            alpha = (bi + 1) / float(blend_n + 1)
                            blended = (1.0 - alpha) * prev_chunk[-blend_n + bi].float() + alpha * decoded_f32[bi]
                            prev_chunk[-blend_n + bi].copy_(blended)
                        shot_chunks[-1] = prev_chunk
                        if decoded_cpu.shape[0] > blend_n:
                            shot_chunks.append(decoded_cpu[blend_n:])
                    else:
                        shot_chunks.append(decoded_cpu)

                del pose_slice, face_slice, bg_slice, mask_slice, cond_out, w_pos, w_neg, w_latent, sampled_latent, trimmed, decoded, decoded_f32

            shot_video = torch.cat(shot_chunks, dim=0)[:s_len]
            shot_outputs.append(shot_video)

        full_video = torch.cat(shot_outputs, dim=0)[:total_frames]
        if preserve_outside_mask and source_video is not None and blend_mask is not None:
            logging.info(
                "WanAnimateReplaceFullVideo: compositing outside-mask original pixels (feather=%dpx, hairline=%s)",
                int(blend_feather),
                str(hairline_px),
            )
            full_video = composite_preserve_outside(
                full_video,
                source_video,
                blend_mask,
                width,
                height,
                int(blend_feather),
                hairline_inpaint_px=hairline_px,
            )
        return (full_video,)


from .gen_faceswap import (
    WanGenShotPlanAndAnchors,
    WanRelayVSRUpscale,
)
from .streaming_faceswap import (
    WanStreamGoldenFaceSwap,
    WanStreamShotPlanAndAnchors,
)

NODE_CLASS_MAPPINGS = {
    "WanAnimateAutoPreprocess": WanAnimateAutoPreprocess,
    "WanAnimateReplaceFullVideo": WanAnimateReplaceFullVideo,
    "WanGenShotPlanAndAnchors": WanGenShotPlanAndAnchors,
    "WanRelayVSRUpscale": WanRelayVSRUpscale,
    "WanStreamShotPlanAndAnchors": WanStreamShotPlanAndAnchors,
    "WanStreamGoldenFaceSwap": WanStreamGoldenFaceSwap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanAnimateAutoPreprocess": "Wan 2.2 Animate 自动预处理 (切镜+身份锁定+定妆+发际线无感)",
    "WanAnimateReplaceFullVideo": "Wan 2.2 Animate 全视频自动滑窗替换",
    "WanGenShotPlanAndAnchors": "Stage 1 · Qwen-Image 2.1 分镜原位换脸锚点生成",
    "WanRelayVSRUpscale": "Stage 3 · RelayVSR 2x 电影级细节超分",
    "WanStreamShotPlanAndAnchors": "Stage 1 · 流式分镜扫描 + Qwen-Image 2.1 定妆锚点 (不限时长)",
    "WanStreamGoldenFaceSwap": "Stage 2+3 · 全自动流式分段 Wan 2.2 + RelayVSR 2x 直写 MP4",
}
