"""Stage 1 & Stage 3 generative video face replacement nodes for Golden Combo v3 (ComfyUI 0.46+).

Pipeline:
  Stage 1 (WanGenShotPlanAndAnchors):
    Shot detection + ArcFace multi-person identity locking (pure CPU, no DWPose needed)
    + Qwen-Image 2.1 multi-image photorealistic in-place face-swap anchor generation per shot.
  Stage 2 (WanAnimateAutoPreprocess + WanAnimateReplaceFullVideo in __init__.py):
    Full-power Wan 2.2 Animate 14B (512x512 face_encoder + 8x face_adapter + DWPose)
    with offline-merged Relight r128 + LightX2V r256 ConvRot INT8 weights (4-step euler shift=5.0).
  Stage 3 (WanRelayVSRUpscale):
    Chunked 1-step RelayVSR 2x video super-resolution (skin pores, hair strands, 960p-1152p)
    + mini-batched GPU 2x HD outside-mask original background preservation.
"""

from __future__ import annotations

import gc
import logging
import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as model_management
import comfy.utils
import node_helpers
import nodes
from comfy_extras import nodes_custom_sampler, nodes_qwen
from comfy_extras.nodes_wan import (
    RelayVSRConditioning,
    VSRDecode,
)

from .masking import compute_feathered_alpha
from .shot_identity import (
    ArcFaceMatcher,
    PerShotAnchorSwapper,
    _compute_face_sharpness,
    _compute_frontality_score,
    detect_faces_retinaface,
    detect_lm5_retinaface,
    detect_shots,
)

DEFAULT_QWEN21_SWAP_PROMPT = (
    "保留图1中人物的构图、身体姿态、头部角度、表情、服装、背景和脸部五官位置，严格按照图2人物的真实长相五官特征"
    "对图1人物脸部进行电影级真实化精修与自然重打光：彻底去除任何换脸塑料感、滤镜感与边缘模糊，"
    "重建真实细腻的皮肤毛孔纹理、自然睫毛眉丝与自然发际线碎发，并使脸部肤色、高光与阴影完全匹配图1原本的环境光线与色温，真实相机实拍质感。"
)

DEFAULT_QWEN21_PURE_PROMPT = (
    "完全替换图1中人物的脸部为图2人物的真实五官与长相特征（精确复刻图2的眉眼、鼻梁、嘴唇与下颌轮廓）。"
    "严格保持图1原有的构图、姿势、头部角度、表情、眼神方向、发型、服装、背景与景深不变；"
    "新脸部的肤色、皮肤毛孔质感、高光与阴影必须完全匹配图1原本的环境光线与色温，消除美颜白皙贴图感，真实相机实拍质感。"
)

QWEN21_TURBO_SIGMAS = "1.0, 0.933333, 0.857143, 0.769231, 0.666667, 0.545455, 0.4, 0.222222, 0"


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


def _resize_tensor_bhwc(frames: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if frames.shape[1] == height and frames.shape[2] == width:
        return frames[:, :, :, :3]
    s = frames[:, :, :, :3].movedim(-1, 1)
    mode = "area" if (s.shape[2] >= height and s.shape[3] >= width) else "bicubic"
    out = comfy.utils.common_upscale(s, width, height, mode, "disabled").movedim(1, -1)
    return out.clamp(0.0, 1.0)


def _crop_tight_face_tensor(img: torch.Tensor, scale: float = 1.75) -> torch.Tensor:
    """Crop reference portrait tightly around the detected face so Qwen-Image 2.1 allocates full tokens to facial geometry."""
    rgb = np.clip(img[0, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    dets = detect_faces_retinaface(rgb, score_thresh=0.40)
    if not dets:
        return img[:1, :, :, :3]
    x1, y1, x2, y2 = dets[0]["box"]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * float(scale)
    h, w = rgb.shape[:2]
    nx1 = max(0, int(round(cx - side * 0.50)))
    ny1 = max(0, int(round(cy - side * 0.55)))
    nx2 = min(w, int(round(cx + side * 0.50)))
    ny2 = min(h, int(round(cy + side * 0.45)))
    if nx2 - nx1 < 32 or ny2 - ny1 < 32:
        return img[:1, :, :, :3]
    crop = rgb[ny1:ny2, nx1:nx2]
    return torch.from_numpy(crop.astype(np.float32) / 255.0).unsqueeze(0)


def _release_gpu_memory() -> None:
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    gc.collect()


def _detect_shots_and_lock_target(
    video_frames: torch.Tensor,
    target_person_image: torch.Tensor | None,
    auto_lock_identity: bool,
    id_threshold: float,
    shot_cut_threshold: float,
) -> list[dict[str, Any]]:
    """Pure-CPU shot segmentation + RetinaFace/ArcFace multi-person locking (no DWPose needed)."""
    n_frames, src_h, src_w, _ = video_frames.shape
    # Downscale frames to <= 360p for super-fast shot detection
    det_w, det_h = _choose_dimensions(src_w, src_h, min(320, min(src_w, src_h)))
    small_frames: list[np.ndarray] = []
    for i in range(n_frames):
        rgb = np.clip(video_frames[i, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        if rgb.shape[1] != det_w or rgb.shape[0] != det_h:
            rgb = cv2.resize(rgb, (det_w, det_h), interpolation=cv2.INTER_AREA)
        small_frames.append(rgb)

    raw_shots = detect_shots(small_frames, cut_threshold=float(shot_cut_threshold), min_shot_frames=6)
    logging.info("WanGenShotPlanAndAnchors: detected %d shot(s) across %d frames: %s", len(raw_shots), n_frames, raw_shots)

    matcher = ArcFaceMatcher()
    use_id = bool(matcher.available) and ((target_person_image is not None) or bool(auto_lock_identity))

    target_emb: np.ndarray | None = None
    if use_id and target_person_image is not None:
        tp_rgb = np.clip(target_person_image[0, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        tp_lm5 = detect_lm5_retinaface(tp_rgb)
        if tp_lm5 is not None:
            target_emb = matcher.extract_embedding(tp_rgb, tp_lm5)

    # Sample up to 10 candidate frames per shot for face detection + ArcFace scoring
    shot_candidates: list[list[dict[str, Any]]] = []
    all_embs: list[np.ndarray] = []

    for s_start, s_end in raw_shots:
        s_len = s_end - s_start
        n_samples = min(s_len, 10)
        sample_idxs = sorted({int(round(s_start + k * (s_len - 1) / max(n_samples - 1, 1))) for k in range(n_samples)})
        cands: list[dict[str, Any]] = []
        for idx in sample_idxs:
            model_management.throw_exception_if_processing_interrupted()
            rgb = np.clip(video_frames[idx, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            faces = detect_faces_retinaface(rgb, score_thresh=0.45)
            for face in faces:
                lm5 = face.get("lm5")
                box = face.get("box")
                if lm5 is None or box is None:
                    continue
                emb = matcher.extract_embedding(rgb, lm5) if use_id else None
                if emb is not None:
                    all_embs.append(emb)
                front = _compute_frontality_score(lm5)
                sharp = _compute_face_sharpness(rgb, tuple(box))
                area = max(1.0, (box[2] - box[0]) * (box[3] - box[1])) / float(max(1, src_w * src_h))
                quality = front * 1.5 + math.sqrt(area) * 2.0 + min(sharp / 400.0, 1.5) * 0.5
                cands.append({
                    "frame_idx": idx,
                    "box": tuple(float(v) for v in box),
                    "lm5": lm5,
                    "emb": emb,
                    "quality": float(quality),
                })
        shot_candidates.append(cands)

    # If no explicit target_person_image, auto-cluster dominant identity across all sampled faces
    if use_id and target_emb is None and all_embs:
        clusters: list[dict[str, Any]] = []
        for emb in all_embs:
            best_c = None
            best_sim = -1.0
            for c in clusters:
                sim = ArcFaceMatcher.cosine_similarity(emb, c["center"])
                if sim > best_sim:
                    best_sim = sim
                    best_c = c
            if best_c is not None and best_sim >= max(0.30, float(id_threshold)):
                best_c["embs"].append(emb)
                mean_e = np.mean(best_c["embs"], axis=0)
                nrm = float(np.linalg.norm(mean_e))
                best_c["center"] = (mean_e / max(nrm, 1e-8)).astype(np.float32)
            else:
                clusters.append({"embs": [emb], "center": emb.copy()})
        clusters.sort(key=lambda c: len(c["embs"]), reverse=True)
        target_emb = clusters[0]["center"]
        logging.info(
            "WanGenShotPlanAndAnchors: auto-locked dominant identity (%d cluster(s), top=%d/%d faces)",
            len(clusters),
            len(clusters[0]["embs"]),
            len(all_embs),
        )

    segments: list[dict[str, Any]] = []
    for shot_id, ((s_start, s_end), cands) in enumerate(zip(raw_shots, shot_candidates)):
        if not cands:
            segments.append({
                "shot_id": shot_id,
                "start": int(s_start),
                "end": int(s_end),
                "has_target": False,
                "anchor_idx": int((s_start + s_end) // 2),
                "best_sim": 0.0,
                "anchor_image": None,
            })
            continue

        matched = []
        if use_id and target_emb is not None:
            for c in cands:
                sim = ArcFaceMatcher.cosine_similarity(target_emb, c["emb"])
                c["sim"] = sim
                if sim >= float(id_threshold):
                    matched.append(c)
        else:
            for c in cands:
                c["sim"] = 1.0
            matched = cands

        if not matched:
            segments.append({
                "shot_id": shot_id,
                "start": int(s_start),
                "end": int(s_end),
                "has_target": False,
                "anchor_idx": int((s_start + s_end) // 2),
                "best_sim": float(max((c.get("sim", 0.0) for c in cands), default=0.0)),
                "anchor_image": None,
            })
            continue

        # Pick sharpest & most frontal matched frame in the shot as Stage 1 Qwen-Image 2.1 anchor
        best = max(matched, key=lambda c: c["quality"] + c.get("sim", 0.0) * 0.5)
        segments.append({
            "shot_id": shot_id,
            "start": int(s_start),
            "end": int(s_end),
            "has_target": True,
            "anchor_idx": int(best["frame_idx"]),
            "best_sim": float(best.get("sim", 1.0)),
            "anchor_image": None,
        })

    return segments


def _encode_qwen21_shot(
    clip,
    prompt: str,
    negative_prompt: str,
    vae=None,
    resolution: int = 1024,
    images: dict[str, torch.Tensor] | None = None,
    skip_negative: bool = False,
):
    """Encode a Qwen-Image 2.1 multi-image shot.

    When ``skip_negative=True`` (used when ``cfg <= 1.0``), replicates
    ``nodes_qwen.TextEncodeQwenImage21.execute`` exactly for image resizing,
    VAE reference latent encoding, positive Qwen3-VL conditioning, and empty
    latent creation while skipping the unused negative Qwen3-VL forward pass
    and returning ``negative = positive``.
    """
    if not skip_negative:
        out = nodes_qwen.TextEncodeQwenImage21.execute(
            clip=clip,
            prompt=prompt,
            negative_prompt=negative_prompt,
            vae=vae,
            resolution=int(resolution),
            images=images,
        )
        return out[0], out[1], out[2]

    ref_latents = []
    images_vl = []
    images_dict = images or {}
    res = int(resolution)
    latent_w = latent_h = res or 1024
    for name in sorted(images_dict, key=lambda n: int(n.rsplit("_", 1)[-1])):
        image = images_dict[name]
        if image is None:
            continue
        # Same resize for the text encoder and the VAE, so every vision slot covers 2x2 latents.
        samples = image[:1].movedim(-1, 1)
        if res > 0:
            ratio = samples.shape[3] / samples.shape[2]
            width = round(math.sqrt(res * res * ratio) / 32) * 32
            height = round(math.sqrt(res * res / ratio) / 32) * 32
        else:
            width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
        width, height = max(32, width), max(32, height)
        if (width, height) == (samples.shape[3], samples.shape[2]):
            s = image[:1]
        else:
            s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
        if not images_vl:
            latent_w, latent_h = width, height
        rgb = s[:, :, :, :3]
        if s.shape[-1] > 3:
            rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
        images_vl.append(rgb)
        if vae is not None:
            ref_latents.append(vae.encode(s))

    keep_vision = len(ref_latents) == 0
    positive = clip.encode_from_tokens_scheduled(
        clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True)
    )
    if len(ref_latents) > 0:
        positive = node_helpers.conditioning_set_values(
            positive, {"reference_latents": ref_latents}, append=True
        )
    negative = positive
    latent = torch.zeros(
        [1, 64, latent_h // 16, latent_w // 16],
        device=model_management.intermediate_device(),
    )
    return positive, negative, {"samples": latent}


class WanGenShotPlanAndAnchors:
    """Stage 1: Shot-aware ArcFace target lock + Qwen-Image 2.1 photorealistic per-shot anchors."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_frames": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "qwen_model": ("MODEL",),
                "qwen_clip": ("CLIP",),
                "qwen_vae": ("VAE",),
                "short_side": (
                    "INT",
                    {
                        "default": 480,
                        "min": 256,
                        "max": 1088,
                        "step": 16,
                        "tooltip": "Stage 2 生成短边（480 配合 RelayVSR 2x 输出 960p；576 配合 2x 输出 1152p）",
                    },
                ),
                "anchor_resolution": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 512,
                        "max": 1536,
                        "step": 64,
                        "tooltip": "Qwen-Image 2.1 重绘每镜头锚点图的分辨率（默认 1024，画质与显存最平衡）",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_QWEN21_SWAP_PROMPT,
                        "multiline": True,
                        "tooltip": "图1=原视频镜头关键帧，图2=目标人脸参考图；指令描述如何自然融合原环境光与肤质",
                    },
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "use_turbo_sigmas": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "开启时使用 Qwen-Image 2.1 Turbo 官方 8 步 sigma 调度（需给 qwen_model 挂 turbo LoRA）",
                    },
                ),
                "steps": ("INT", {"default": 8, "min": 4, "max": 40, "step": 1}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
            },
            "optional": {
                "target_person_image": (
                    "IMAGE",
                    {
                        "tooltip": "【多人视频选填】指定原视频中要被替换的人脸；留空则自动锁定出现最多的主人物，配角镜头无损透传",
                    },
                ),
                "anchor_mode": (
                    ["hybrid_relight", "pure_qwen21"],
                    {
                        "default": "hybrid_relight",
                        "tooltip": "hybrid_relight=先做五官几何锁定再由Qwen2.1重绘真皮肤毛孔与自然环境光(相似度高且绝不发白发平)；pure_qwen21=纯Qwen2.1多图紧裁切重绘",
                    },
                ),
                "auto_lock_identity": ("BOOLEAN", {"default": True}),
                "id_threshold": ("FLOAT", {"default": 0.32, "min": 0.10, "max": 0.75, "step": 0.02}),
                "shot_cut_threshold": ("FLOAT", {"default": 0.42, "min": 0.15, "max": 0.85, "step": 0.02}),
                "qwen_cache_device": (
                    ["cpu", "off"],
                    {
                        "default": "cpu",
                        "tooltip": "12GB 显存 + aimdo 务必用 cpu（或 off），避免 GPU KV Cache 与动态显存冲突",
                    },
                ),
                "qwen_cache_dtype": (["int8", "default", "int4"], {"default": "int8"}),
            },
        }

    RETURN_TYPES = ("WAN_GEN_PLAN", "IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("gen_plan", "anchor_preview", "width", "height", "frame_count")
    FUNCTION = "generate_anchors"
    CATEGORY = "Wan2.2 Animate/Generative"

    def generate_anchors(
        self,
        video_frames,
        reference_image,
        qwen_model,
        qwen_clip,
        qwen_vae,
        short_side,
        anchor_resolution,
        prompt,
        seed,
        use_turbo_sigmas,
        steps,
        cfg,
        target_person_image=None,
        anchor_mode="hybrid_relight",
        auto_lock_identity=True,
        id_threshold=0.32,
        shot_cut_threshold=0.42,
        qwen_cache_device="cpu",
        qwen_cache_dtype="int8",
    ):
        n_frames, src_h, src_w, _ = video_frames.shape
        width, height = _choose_dimensions(src_w, src_h, int(short_side))
        ref_face_raw = reference_image[:1, :, :, :3]
        ref_face_tight = _crop_tight_face_tensor(ref_face_raw, scale=1.75)
        ref_u8 = np.clip(ref_face_raw[0].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)

        # Phase 1A: CPU shot detection + ArcFace identity locking
        segments = _detect_shots_and_lock_target(
            video_frames=video_frames,
            target_person_image=target_person_image,
            auto_lock_identity=bool(auto_lock_identity),
            id_threshold=float(id_threshold),
            shot_cut_threshold=float(shot_cut_threshold),
        )
        target_shots = [s for s in segments if s["has_target"]]
        logging.info(
            "WanGenShotPlanAndAnchors: %d/%d shot(s) matched target person (%dx%d target gen size, anchor_mode=%s)",
            len(target_shots),
            len(segments),
            width,
            height,
            anchor_mode,
        )

        if not target_shots:
            preview = _resize_tensor_bhwc(video_frames[:1], width, height)
            plan = {
                "width": width,
                "height": height,
                "frame_count": int(n_frames),
                "segments": segments,
            }
            return (plan, preview, width, height, int(n_frames))

        pbar = comfy.utils.ProgressBar(len(target_shots) * 2)

        # Optional CPU identity-geometry seed for hybrid_relight mode (zero VRAM, ~2s/shot)
        swapper = PerShotAnchorSwapper() if str(anchor_mode) == "hybrid_relight" else None
        eff_prompt = prompt
        if str(anchor_mode) == "pure_qwen21" and prompt.strip() == DEFAULT_QWEN21_SWAP_PROMPT.strip():
            eff_prompt = DEFAULT_QWEN21_PURE_PROMPT

        # Phase 1B: Pre-encode ALL target shots with Qwen3-VL + Qwen-Image 2.1 VAE upfront
        # (prevents VBAR thrashing from ping-ponging 8B VL encoder and DiT across shots)
        skip_neg = float(cfg) <= 1.0
        encoded_items = []
        for seg in target_shots:
            model_management.throw_exception_if_processing_interrupted()
            anchor_src = video_frames[seg["anchor_idx"] : seg["anchor_idx"] + 1, :, :, :3]
            if swapper is not None:
                anc_u8 = np.clip(anchor_src[0].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                seeded_u8 = swapper.swap_anchor_frame(
                    anchor_rgb=anc_u8,
                    anchor_pose=None,
                    anchor_box=None,
                    source_ref_rgb=ref_u8,
                    source_ref_pose=None,
                )
                image_1 = torch.from_numpy(seeded_u8.astype(np.float32) / 255.0).unsqueeze(0)
            else:
                image_1 = anchor_src
            pos, neg, latent = _encode_qwen21_shot(
                clip=qwen_clip,
                prompt=eff_prompt,
                negative_prompt="",
                vae=qwen_vae,
                resolution=int(anchor_resolution),
                images={"image_1": image_1, "image_2": ref_face_tight},
                skip_negative=skip_neg,
            )
            encoded_items.append((seg, pos, neg, latent))
            pbar.update(1)

        # Release Qwen3-VL off GPU cleanly before Qwen-Image 2.1 DiT loads
        _release_gpu_memory()

        # Phase 1C: Sample photorealistic in-place face-swapped anchors via Qwen-Image 2.1
        cached_model = nodes_qwen.QwenImage21Cache.execute(
            qwen_model, str(qwen_cache_device), str(qwen_cache_dtype)
        )[0]
        sampler = nodes_custom_sampler.KSamplerSelect.execute("euler")[0]
        if use_turbo_sigmas:
            sigmas = nodes_custom_sampler.ManualSigmas.execute(QWEN21_TURBO_SIGMAS)[0]
        else:
            sigmas = nodes_custom_sampler.BasicScheduler.execute(
                cached_model, "simple", int(steps), 1.0
            )[0]

        decoder = nodes.VAEDecode()
        previews: list[torch.Tensor] = []

        for idx, (seg, pos, neg, latent) in enumerate(encoded_items):
            model_management.throw_exception_if_processing_interrupted()
            guider = nodes_custom_sampler.CFGGuider.execute(cached_model, pos, neg, float(cfg))[0]
            noise = nodes_custom_sampler.RandomNoise.execute(int(seed) + idx)[0]
            sampled = nodes_custom_sampler.SamplerCustomAdvanced.execute(
                noise, guider, sampler, sigmas, latent
            )[0]
            (decoded,) = decoder.decode(qwen_vae, sampled)
            anchor_rgb = decoded[:1, :, :, :3].detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0)
            seg["anchor_image"] = anchor_rgb
            previews.append(_resize_tensor_bhwc(anchor_rgb, width, height))
            del guider, noise, sampled, decoded
            pbar.update(1)

        # Explicitly free Stage 1 models off GPU so Stage 2 (14B Wan-Animate-2) starts clean
        del cached_model, encoded_items
        _release_gpu_memory()

        preview_batch = torch.cat(previews, dim=0)
        plan = {
            "width": width,
            "height": height,
            "frame_count": int(n_frames),
            "segments": segments,
        }
        return (plan, preview_batch, width, height, int(n_frames))


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, model_management.OOM_EXCEPTION):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _composite_batch_on_device(
    gen_chunk: torch.Tensor,
    src_chunk: torch.Tensor,
    alpha_work_b: torch.Tensor | None,
    mask_native_b: torch.Tensor | None,
    out_h: int,
    out_w: int,
    device: torch.device,
    occ_hd_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mini-batched resize + strict outside-mask & HD foreground occluder composite on ``device``."""
    with torch.no_grad():
        non_blocking = device.type == "cuda"
        src_nchw = src_chunk.to(device=device, dtype=torch.float32, non_blocking=non_blocking).permute(0, 3, 1, 2)
        if src_nchw.shape[2] != out_h or src_nchw.shape[3] != out_w:
            if src_nchw.shape[2] >= out_h and src_nchw.shape[3] >= out_w:
                src_nchw = F.interpolate(src_nchw, size=(out_h, out_w), mode="area")
            else:
                src_nchw = F.interpolate(
                    src_nchw, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True
                )
        src_bhwc = src_nchw.permute(0, 2, 3, 1).clamp_(0.0, 1.0)
        del src_nchw

        if alpha_work_b is None or mask_native_b is None:
            return src_bhwc.to("cpu", dtype=torch.float32)

        alpha_dev = alpha_work_b.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        if alpha_dev.shape[2] != out_h or alpha_dev.shape[3] != out_w:
            alpha_dev = F.interpolate(alpha_dev, size=(out_h, out_w), mode="bilinear", align_corners=False)
        alpha_dev.clamp_(0.0, 1.0)

        mask_dev = mask_native_b.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        if mask_dev.shape[2] != out_h or mask_dev.shape[3] != out_w:
            mask_dev = F.interpolate(mask_dev, size=(out_h, out_w), mode="bilinear", align_corners=False)
        outside = mask_dev <= 1e-4
        del mask_dev

        # Strict outside-mask zero guarantee: alpha == 0.0 wherever upsampled mask <= 1e-4
        alpha_dev.masked_fill_(outside, 0.0)

        # Dual-Layer HD foreground occluder composite: pastes razor-sharp original HD hands,
        # mics, props, hair strands, or other people's limbs directly on top of the swapped face
        # with a crisp anti-aliased edge (no 24px ghosting halo, no 8x8 latent block bleed).
        if occ_hd_b is not None:
            occ_dev = occ_hd_b.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
            if occ_dev.shape[2] != out_h or occ_dev.shape[3] != out_w:
                occ_dev = F.interpolate(occ_dev, size=(out_h, out_w), mode="bilinear", align_corners=False)
            occ_dev.clamp_(0.0, 1.0)
            alpha_dev.mul_(1.0 - occ_dev)
            outside = outside | (occ_dev >= 0.992)
            del occ_dev

        alpha_hw1 = alpha_dev.permute(0, 2, 3, 1)
        outside_hw1 = outside.permute(0, 2, 3, 1)
        del alpha_dev, outside

        gen_dev = gen_chunk.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        blended = torch.lerp(src_bhwc, gen_dev, alpha_hw1).clamp_(0.0, 1.0)
        del gen_dev
        out_dev = torch.where(outside_hw1 | (alpha_hw1 <= 0.0), src_bhwc, blended)
        del blended, alpha_hw1, outside_hw1, src_bhwc
        return out_dev.to("cpu", dtype=torch.float32)


def _composite_preserve_outside_inplace(
    video_bhwc: torch.Tensor,
    source_video: torch.Tensor,
    blend_mask: torch.Tensor,
    blend_feather: int,
    batch_size: int = 8,
    occluder_hd_list: list[np.ndarray | None] | None = None,
) -> torch.Tensor:
    """In-place HD outside-mask compositing with native-res feathering and mini-batched GPU blend.

    Preserves 0 extra full-video RAM and exact ``0.000000`` outside-mask preservation while
    automatically falling back to CPU when CUDA is unavailable or if a CUDA OOM occurs.
    When ``occluder_hd_list`` is provided (sparse per-frame uint8 ``[0..255]`` or float32
    ``[0..1]`` foreground occluder mattes), applies them directly at HD output resolution
    without wide inward feathering so foreground objects retain razor-sharp edges.
    """
    total, out_h, out_w, _ = video_bhwc.shape
    if total == 0:
        return video_bhwc

    src_t = source_video.unsqueeze(0) if source_video.ndim == 3 else source_video
    msk_t = blend_mask.unsqueeze(0) if blend_mask.ndim == 2 else blend_mask
    src_len = int(src_t.shape[0])
    msk_len = int(msk_t.shape[0])
    if src_len == 0 or msk_len == 0:
        return video_bhwc

    if video_bhwc.device.type != "cpu" or video_bhwc.dtype not in (torch.float32, torch.float16) or not video_bhwc.is_contiguous():
        target_dtype = video_bhwc.dtype if video_bhwc.dtype in (torch.float32, torch.float16) else torch.float32
        video_bhwc = video_bhwc.detach().to("cpu", dtype=target_dtype).contiguous()

    mh, mw = int(msk_t.shape[1]), int(msk_t.shape[2])
    feather_px = int(blend_feather)
    if feather_px > 0 and min(mh, mw) > 512:
        down_scale = 512.0 / float(min(mh, mw))
        work_h = max(1, int(round(mh * down_scale)))
        work_w = max(1, int(round(mw * down_scale)))
    else:
        work_h, work_w = mh, mw

    if feather_px > 0:
        eff_feather = max(
            1,
            int(round(float(feather_px) * (min(work_h, work_w) / float(max(1, min(out_h, out_w)))))),
        )
    else:
        eff_feather = 0

    try:
        work_device = model_management.get_torch_device()
    except Exception:
        work_device = torch.device("cpu")
    use_cuda = (work_device.type == "cuda") and torch.cuda.is_available()
    if not use_cuda:
        work_device = torch.device("cpu")
    used_cuda = False

    bs = max(1, int(batch_size))
    for s in range(0, total, bs):
        model_management.throw_exception_if_processing_interrupted()
        e = min(total, s + bs)
        b = e - s

        if e <= src_len:
            src_chunk = src_t[s:e, :, :, :3].detach()
        else:
            src_idxs = [min(i, src_len - 1) for i in range(s, e)]
            src_chunk = src_t[src_idxs, :, :, :3].detach()

        if e <= msk_len:
            msk_chunk_cpu = msk_t[s:e].detach().to("cpu", dtype=torch.float32).contiguous()
        else:
            msk_idxs = [min(i, msk_len - 1) for i in range(s, e)]
            msk_chunk_cpu = msk_t[msk_idxs].detach().to("cpu", dtype=torch.float32).contiguous()

        alpha_work_np = np.zeros((b, 1, work_h, work_w), dtype=np.float32)
        any_active = False
        for k in range(b):
            m_native = msk_chunk_cpu[k].numpy()
            if not np.any(m_native > 1e-4):
                continue
            any_active = True
            if eff_feather <= 0:
                alpha_work_np[k, 0] = np.clip(m_native, 0.0, 1.0)
            else:
                if work_h != mh or work_w != mw:
                    m_work = cv2.resize(m_native, (work_w, work_h), interpolation=cv2.INTER_AREA)
                else:
                    m_work = m_native
                alpha_work_np[k, 0] = compute_feathered_alpha(m_work, blend_feather=eff_feather)

        gen_chunk = video_bhwc[s:e, :, :, :3]
        alpha_work_b = torch.from_numpy(alpha_work_np) if any_active else None
        mask_native_b = msk_chunk_cpu.unsqueeze(1) if any_active else None

        occ_hd_b: torch.Tensor | None = None
        if any_active and occluder_hd_list is not None:
            occ_len = len(occluder_hd_list)
            batch_occs = [
                occluder_hd_list[min(s + k, occ_len - 1)] if occ_len > 0 else None for k in range(b)
            ]
            first_occ = next((o for o in batch_occs if o is not None), None)
            if first_occ is not None:
                oh, ow = int(first_occ.shape[0]), int(first_occ.shape[1])
                occ_arr = np.zeros((b, 1, oh, ow), dtype=np.float32)
                for k, o in enumerate(batch_occs):
                    if o is None:
                        continue
                    o_f = (o.astype(np.float32) * (1.0 / 255.0)) if o.dtype == np.uint8 else o.astype(np.float32)
                    if o_f.shape[0] != oh or o_f.shape[1] != ow:
                        o_f = cv2.resize(o_f, (ow, oh), interpolation=cv2.INTER_LINEAR)
                    occ_arr[k, 0] = np.clip(o_f, 0.0, 1.0)
                occ_hd_b = torch.from_numpy(occ_arr)

        try:
            out_cpu = _composite_batch_on_device(
                gen_chunk=gen_chunk,
                src_chunk=src_chunk,
                alpha_work_b=alpha_work_b,
                mask_native_b=mask_native_b,
                out_h=out_h,
                out_w=out_w,
                device=work_device,
                occ_hd_b=occ_hd_b,
            )
            if use_cuda:
                used_cuda = True
        except Exception as exc:
            if use_cuda and _is_cuda_oom(exc):
                logging.warning(
                    "WanRelayVSRUpscale: CUDA OOM during HD outside-mask compositing; falling back to CPU (%s)",
                    exc,
                )
                model_management.soft_empty_cache()
                use_cuda = False
                work_device = torch.device("cpu")
                out_cpu = _composite_batch_on_device(
                    gen_chunk=gen_chunk,
                    src_chunk=src_chunk,
                    alpha_work_b=alpha_work_b,
                    mask_native_b=mask_native_b,
                    out_h=out_h,
                    out_w=out_w,
                    device=work_device,
                    occ_hd_b=occ_hd_b,
                )
            else:
                raise

        video_bhwc[s:e, :, :, :3].copy_(out_cpu)
        del out_cpu, alpha_work_b, mask_native_b, occ_hd_b, msk_chunk_cpu, src_chunk

    if used_cuda:
        model_management.soft_empty_cache()

    return video_bhwc


class WanRelayVSRUpscale:
    """Stage 3: Safe chunked 1-step RelayVSR 2x video super-resolution + optional HD outside-mask compositing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "images": ("IMAGE",),
                "enable": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "开启时用 RelayVSR 1 步超分 2x 重建皮肤毛孔/睫毛/发丝；关闭则直通 Stage 2 输出方便快速预览",
                    },
                ),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "chunk_frames": (
                    "INT",
                    {
                        "default": 91,
                        "min": 16,
                        "max": 301,
                        "step": 15,
                        "tooltip": "分段超分帧数（默认 91 帧 = 6×15+1，防止长视频在 12GB 显存/32GB 内存 OOM）",
                    },
                ),
                "overlap_frames": ("INT", {"default": 4, "min": 0, "max": 16, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "source_video": (
                    "IMAGE",
                    {
                        "tooltip": "【黄金组合】接入原始高清视频：配合 blend_mask 在 2x 超分分辨率下 100% 保留遮罩外原始背景/衣物/手部锐度",
                    },
                ),
                "blend_mask": (
                    "MASK",
                    {
                        "tooltip": "【黄金组合】接入 WanAnimateAutoPreprocess 的 soft_mask 输出，仅在头部/人脸区域使用 RelayVSR 2x 生成像素",
                    },
                ),
                "preserve_outside_mask": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "开启且接了 source_video + blend_mask 时，在 2x 高清分辨率下保留遮罩外原画背景（零多窗模糊）",
                    },
                ),
                "blend_feather": (
                    "INT",
                    {
                        "default": 24,
                        "min": 0,
                        "max": 96,
                        "step": 2,
                        "tooltip": "2x 高清分辨率下的内向羽化过渡像素宽度（推荐 head 模式 20~32px，face 模式 12~20px）",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "Wan2.2 Animate/Generative"

    def upscale(
        self,
        model,
        vae,
        images,
        enable,
        detail,
        chunk_frames,
        overlap_frames,
        seed,
        source_video=None,
        blend_mask=None,
        preserve_outside_mask=False,
        blend_feather=24,
    ):
        total = int(images.shape[0])
        if total == 0:
            return (images,)

        if not enable:
            if preserve_outside_mask and source_video is not None and blend_mask is not None:
                out = images[:, :, :, :3].detach().to("cpu", dtype=torch.float32).clone().contiguous()
                _composite_preserve_outside_inplace(out, source_video, blend_mask, int(blend_feather))
                return (out,)
            return (images,)

        # Evict Stage 2 models cleanly off GPU before loading RelayVSR 2x on 12 GB GPUs
        _release_gpu_memory()

        chunk = max(16, int(chunk_frames))
        overlap = max(0, min(int(overlap_frames), chunk // 3))
        stride = max(1, chunk - overlap)

        spans: list[tuple[int, int]] = []
        pos = 0
        while pos < total:
            end = min(total, pos + chunk)
            spans.append((pos, end))
            if end >= total:
                break
            pos += stride

        ksampler = nodes.KSampler()
        pbar = comfy.utils.ProgressBar(len(spans))
        full_up: torch.Tensor | None = None
        written = 0

        for idx, (s, e) in enumerate(spans):
            model_management.throw_exception_if_processing_interrupted()
            sub = images[s:e, :, :, :3].to(dtype=torch.float32)
            pos_cond, empty_latent = RelayVSRConditioning.execute(model, sub)
            (sampled,) = ksampler.sample(
                model=model,
                seed=int(seed) + idx,
                steps=1,
                cfg=1.0,
                sampler_name="euler",
                scheduler="simple",
                positive=pos_cond,
                negative=pos_cond,
                latent_image=empty_latent,
                denoise=1.0,
            )
            (decoded,) = VSRDecode.execute(vae, sampled, sub, float(detail))
            dec_cpu = decoded.detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0)
            dec_n = min(int(dec_cpu.shape[0]), total - s)

            if full_up is None:
                out_h, out_w = int(dec_cpu.shape[1]), int(dec_cpu.shape[2])
                up_dtype = torch.float16 if (total * out_h * out_w) > 250_000_000 else torch.float32
                full_up = torch.empty((total, out_h, out_w, 3), dtype=up_dtype)

            ov = 0 if (idx == 0 or overlap == 0) else max(0, min(overlap, written - s, dec_n))
            if ov > 0:
                for bi in range(ov):
                    alpha = (bi + 1) / float(ov + 1)
                    blended = full_up[s + bi].float().mul_(1.0 - alpha).add_(dec_cpu[bi], alpha=alpha)
                    full_up[s + bi].copy_(blended)
            if dec_n > ov:
                full_up[s + ov : s + dec_n].copy_(dec_cpu[ov:dec_n])
            written = max(written, s + dec_n)

            del sub, pos_cond, empty_latent, sampled, decoded, dec_cpu
            model_management.soft_empty_cache()
            pbar.update(1)

        _release_gpu_memory()
        if full_up is None:
            return (images,)

        if preserve_outside_mask and source_video is not None and blend_mask is not None:
            logging.info(
                "WanRelayVSRUpscale: compositing outside-mask HD original pixels in-place (%dx%d, feather=%dpx)",
                int(full_up.shape[2]),
                int(full_up.shape[1]),
                int(blend_feather),
            )
            full_up = _composite_preserve_outside_inplace(
                full_up, source_video, blend_mask, int(blend_feather)
            )
        return (full_up,)
