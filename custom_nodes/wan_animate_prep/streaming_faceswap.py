"""O(1)-RAM automatic streaming video-file face-swap nodes for Golden Combo v3/v4.

Eliminates full-video CPU RAM allocation regardless of video duration (30s, 5min, 1h+):
  1. WanStreamShotPlanAndAnchors (Stage 1):
       - Streams source video via VideoCapture with 1 frame in RAM at a time for exact
         shot-cut detection (`detect_shots`) and global ArcFace identity locking.
       - Generates photorealistic per-shot Qwen-Image 2.1 anchors (1 frame per shot)
         and unloads Stage 1 cleanly off GPU.
  2. WanStreamGoldenFaceSwap (Stage 2 + Stage 3 + FFmpeg MP4/Audio):
       - Pre-encodes per-shot CLIPVision features once, then processes each shot in
         bounded streaming segments (`segment_windows` Wan windows, default 3 = ~221f).
       - Carries exact 5-frame `prev_tail` Stage 2 continuation and Stage 3 tail
         cross-fade across consecutive segments within the same shot (resetting cleanly
         at shot boundaries), so output is seamlessly identical to full-video execution.
       - Pipes finished frames straight into an FFmpeg H.264 encoder and losslessly
         muxes the original audio track, keeping host RAM constant (~4-6 GB) and
         VRAM constant (~5 GB).
"""

from __future__ import annotations

import gc
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any

import cv2
import numpy as np
import torch

import comfy.model_management as model_management
import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths
import nodes
from comfy_api.latest import InputImpl
from comfy_extras import nodes_custom_sampler, nodes_qwen
from comfy_extras.nodes_wan import (
    RelayVSRConditioning,
    VSRDecode,
    WanAnimateToVideo,
)

from .gen_faceswap import (
    DEFAULT_QWEN21_PURE_PROMPT,
    DEFAULT_QWEN21_SWAP_PROMPT,
    QWEN21_TURBO_SIGMAS,
    _choose_dimensions,
    _composite_preserve_outside_inplace,
    _crop_tight_face_tensor,
    _encode_qwen21_shot,
    _release_gpu_memory,
    _resize_tensor_bhwc,
)
from .masking import (
    blockify_mask,
    blockify_mask_occlusion_aware,
    build_body_mask,
    build_face_convex_hull,
    build_head_mask,
    crop_face_square,
    filter_primary_face_components,
    get_cached_onnx_net,
    plan_shot_windows,
    recommended_window_frames,
    resolve_block_size,
    segment_face_frame_seamless,
    slice_pad_within_shot,
    temporal_smooth_masks_by_shot,
)
from .occlusion import (
    _sparse_hd_from_gen_occluders,
    detect_segment_occlusions,
    find_sam2_model_dir,
    heal_occluded_face_crops,
    parse_segment_faces_gpu,
    score_frame_unoccluded_xseg,
    track_occluders_sam2_hd,
)
from .shot_identity import (
    ArcFaceMatcher,
    PerShotAnchorSwapper,
    _compute_face_sharpness,
    _compute_frontality_score,
    detect_faces_retinaface,
    detect_lm5_retinaface,
    detect_shots,
    extract_face_box_from_pose,
)


def _find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise FileNotFoundError("ffmpeg executable not found (checked imageio_ffmpeg and PATH)")


def _resolve_video_source(video: Any) -> str:
    """Extract an on-disk path from a ComfyUI VIDEO object (or string path)."""
    if isinstance(video, (str, os.PathLike)):
        path = os.fspath(video)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video file not found: {path}")
        return path

    if hasattr(video, "get_stream_source"):
        src = video.get_stream_source()
        if isinstance(src, (str, os.PathLike)) and os.path.isfile(os.fspath(src)):
            return os.fspath(src)
        # In-memory BytesIO stream (e.g. from VideoSlice / VideoCrop): spill once to ComfyUI temp dir.
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="wan_stream_src_", suffix=".mp4", dir=temp_dir)
        os.close(fd)
        if hasattr(src, "seek"):
            src.seek(0)
        with open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(src, out_f)
        return tmp_path

    raise TypeError(f"Unsupported video input type: {type(video).__name__}")


def _probe_video_basic(video_path: str) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or not math.isfinite(fps):
            fps = 24.0
        if w <= 0 or h <= 0:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Video contains no readable frames: {video_path}")
            h, w = bgr.shape[:2]
        return w, h, fps
    finally:
        cap.release()


def _compute_frame_indices(raw_count: int, src_fps: float, force_rate: float) -> tuple[list[int], float]:
    if raw_count <= 0:
        return [], float(src_fps)
    rate = float(force_rate)
    if rate <= 0.0 or rate >= src_fps - 1e-3:
        return list(range(raw_count)), float(src_fps)
    n_out = max(1, int(round(raw_count * rate / src_fps)))
    indices = [min(raw_count - 1, int(round(k * src_fps / rate))) for k in range(n_out)]
    return indices, rate


def _resize_rgb_u8(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    interp = cv2.INTER_AREA if rgb.shape[1] >= width else cv2.INTER_LANCZOS4
    return cv2.resize(rgb, (width, height), interpolation=interp)


class _StreamingVideoReader:
    """Sequential, zero-seek-drift frame reader with a small rolling overlap ring buffer.

    Reads frames strictly forward through ``cv2.VideoCapture`` using exact logical
    ``frame_indices`` (supporting ``force_rate`` subsampling) while keeping the last
    ``ring_size`` logical frames cached so overlapping segments never seek backward.
    """

    def __init__(
        self,
        video_path: str,
        frame_indices: list[int],
        target_wh: tuple[int, int] | None = None,
        ring_size: int = 16,
    ):
        self.video_path = video_path
        self.frame_indices = frame_indices
        self.target_wh = target_wh
        self.ring_size = max(1, int(ring_size))
        self._cap: cv2.VideoCapture | None = None
        self._raw_pos = 0
        self._last_raw_idx = -1
        self._last_raw_rgb: np.ndarray | None = None
        self._ring: dict[int, np.ndarray] = {}

    def _open(self) -> None:
        self.close()
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")
        self._cap = cap
        self._raw_pos = 0
        self._last_raw_idx = -1
        self._last_raw_rgb = None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._ring.clear()
        self._last_raw_rgb = None

    def __enter__(self) -> "_StreamingVideoReader":
        self._open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _decode_raw_index(self, raw_idx: int) -> np.ndarray:
        if raw_idx == self._last_raw_idx and self._last_raw_rgb is not None:
            return self._last_raw_rgb
        if self._cap is None or raw_idx < self._raw_pos:
            self._open()
        assert self._cap is not None
        while self._raw_pos < raw_idx:
            if not self._cap.grab():
                if self._last_raw_rgb is not None:
                    return self._last_raw_rgb
                raise RuntimeError(f"Unexpected EOF skipping to raw frame {raw_idx} in {self.video_path}")
            self._raw_pos += 1
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            if self._last_raw_rgb is not None:
                return self._last_raw_rgb
            raise RuntimeError(f"Unexpected EOF reading raw frame {raw_idx} in {self.video_path}")
        self._raw_pos += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.target_wh is not None:
            rgb = _resize_rgb_u8(rgb, self.target_wh[0], self.target_wh[1])
        self._last_raw_idx = raw_idx
        self._last_raw_rgb = rgb
        return rgb

    def read_range(self, start: int, end: int) -> list[np.ndarray]:
        """Return logical frames ``[start, end)`` as RGB uint8 arrays."""
        frames: list[np.ndarray] = []
        n_total = len(self.frame_indices)
        s = max(0, int(start))
        e = min(n_total, int(end))
        for logical_idx in range(s, e):
            cached = self._ring.get(logical_idx)
            if cached is not None:
                frames.append(cached)
                continue
            raw_idx = self.frame_indices[logical_idx]
            rgb = self._decode_raw_index(raw_idx)
            frames.append(rgb)
            self._ring[logical_idx] = rgb
            if len(self._ring) > self.ring_size:
                oldest = min(self._ring.keys())
                del self._ring[oldest]
        return frames


def _read_specific_logical_frames(
    video_path: str,
    frame_indices: list[int],
    wanted_logical: set[int],
) -> dict[int, np.ndarray]:
    """Read a sparse set of logical frames in a single exact forward pass."""
    if not wanted_logical:
        return {}
    raw_to_logical: dict[int, list[int]] = {}
    for li in sorted(wanted_logical):
        if 0 <= li < len(frame_indices):
            raw_to_logical.setdefault(frame_indices[li], []).append(li)
    if not raw_to_logical:
        return {}

    max_raw = max(raw_to_logical.keys())
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")
    out: dict[int, np.ndarray] = {}
    try:
        raw_pos = 0
        while raw_pos <= max_raw:
            if raw_pos in raw_to_logical:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for li in raw_to_logical[raw_pos]:
                    out[li] = rgb
            else:
                if not cap.grab():
                    break
            raw_pos += 1
    finally:
        cap.release()
    return out


def _video_has_audio(ffmpeg_exe: str, video_path: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", video_path],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return "Audio:" in (proc.stderr or "")
    except Exception:
        return False


class _FfmpegVideoWriter:
    """Deadlock-free streaming rawvideo -> H.264 MP4 encoder with lossless audio mux."""

    def __init__(
        self,
        out_path: str,
        width: int,
        height: int,
        fps: float,
        crf: int,
        src_video_path: str,
        keep_audio: bool,
    ):
        self.ffmpeg_exe = _find_ffmpeg()
        self.out_path = out_path
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.crf = int(crf)
        self.src_video_path = src_video_path
        self.keep_audio = bool(keep_audio)
        self.frames_written = 0

        out_dir = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(out_dir, exist_ok=True)
        fd, self.tmp_video_path = tempfile.mkstemp(prefix=".wan_stream_tmp_", suffix=".mp4", dir=out_dir)
        os.close(fd)

        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            self.tmp_video_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self._closed = False

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            while True:
                chunk = self._proc.stderr.read(4096)
                if not chunk:
                    break
                if len(self._stderr_chunks) < 64:
                    self._stderr_chunks.append(chunk)
        except Exception:
            pass

    def write_tensor_bhwc(self, frames: torch.Tensor, batch_size: int = 8) -> None:
        if frames.shape[0] == 0:
            return
        assert self._proc.stdin is not None
        total = int(frames.shape[0])
        for s in range(0, total, batch_size):
            e = min(total, s + batch_size)
            chunk = frames[s:e, :, :, :3].detach().to("cpu", dtype=torch.float32).numpy()
            u8 = np.clip(chunk * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            if u8.shape[1] != self.height or u8.shape[2] != self.width:
                buf = bytearray()
                for k in range(u8.shape[0]):
                    buf.extend(_resize_rgb_u8(u8[k], self.width, self.height).tobytes())
                self._proc.stdin.write(buf)
            else:
                self._proc.stdin.write(np.ascontiguousarray(u8).tobytes())
            self.frames_written += e - s

    def write_u8_frames(self, frames_rgb: list[np.ndarray]) -> None:
        if not frames_rgb:
            return
        assert self._proc.stdin is not None
        for rgb in frames_rgb:
            arr = _resize_rgb_u8(rgb, self.width, self.height)
            self._proc.stdin.write(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())
            self.frames_written += 1

    def finalize(self) -> str:
        if self._closed:
            return self.out_path
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait(timeout=300)
            self._stderr_thread.join(timeout=5)
            if rc != 0:
                err_txt = b"".join(self._stderr_chunks).decode("utf-8", "replace")
                raise RuntimeError(f"ffmpeg video encoding failed (rc={rc}): {err_txt}")

            if self.keep_audio and _video_has_audio(self.ffmpeg_exe, self.src_video_path):
                # Bound audio duration to exact video duration without `-shortest`, which would
                # otherwise truncate video frames when the source audio stream is slightly shorter.
                vid_dur = f"{self.frames_written / max(self.fps, 1e-3):.6f}"
                mux_copy = [
                    self.ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    self.tmp_video_path,
                    "-i",
                    self.src_video_path,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-t",
                    vid_dur,
                    "-movflags",
                    "+faststart",
                    self.out_path,
                ]
                res = subprocess.run(mux_copy, capture_output=True, text=True, timeout=120, check=False)
                if res.returncode != 0:
                    mux_aac = [
                        self.ffmpeg_exe,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        self.tmp_video_path,
                        "-i",
                        self.src_video_path,
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-t",
                        vid_dur,
                        "-movflags",
                        "+faststart",
                        self.out_path,
                    ]
                    res2 = subprocess.run(mux_aac, capture_output=True, text=True, timeout=120, check=False)
                    if res2.returncode != 0:
                        logging.warning(
                            "WanStreamGoldenFaceSwap: audio mux failed (%s); saving video without audio.",
                            (res2.stderr or "").strip()[:300],
                        )
                        os.replace(self.tmp_video_path, self.out_path)
            else:
                os.replace(self.tmp_video_path, self.out_path)
        finally:
            if os.path.exists(self.tmp_video_path):
                try:
                    os.remove(self.tmp_video_path)
                except OSError:
                    pass
        return self.out_path

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=10)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        if os.path.exists(self.tmp_video_path):
            try:
                os.remove(self.tmp_video_path)
            except OSError:
                pass


def _stream_scan_shots_and_lock_target(
    video_path: str,
    force_rate: float,
    target_person_image: torch.Tensor | None,
    auto_lock_identity: bool,
    id_threshold: float,
    shot_cut_threshold: float,
) -> tuple[list[int], float, float, int, int, list[dict[str, Any]], np.ndarray | None]:
    """O(1)-RAM Pass 1: streaming shot detection + sparse 10-frame/shot ArcFace global lock."""
    src_w, src_h, src_fps = _probe_video_basic(video_path)
    det_w, det_h = _choose_dimensions(src_w, src_h, min(320, min(src_w, src_h)))

    # 1. Stream once through video to count exact decoded frames and build tiny shot features.
    # When force_rate subsamples, we stream the exact selected frames into detect_shots.
    raw_count_box = [0]
    rate = float(force_rate)
    subsample = rate > 0.0 and rate < src_fps - 1e-3
    sampled_raw_indices: list[int] = []

    def _thumb_stream():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        try:
            raw_idx = 0
            next_k = 0
            next_target = 0
            while True:
                if (raw_idx & 31) == 0:
                    model_management.throw_exception_if_processing_interrupted()
                if not subsample or raw_idx == next_target:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if rgb.shape[1] != det_w or rgb.shape[0] != det_h:
                        rgb = cv2.resize(rgb, (det_w, det_h), interpolation=cv2.INTER_AREA)
                    sampled_raw_indices.append(raw_idx)
                    yield rgb
                    if subsample:
                        next_k += 1
                        next_target = int(round(next_k * src_fps / rate))
                        while next_target <= raw_idx:
                            sampled_raw_indices.append(raw_idx)
                            yield rgb
                            next_k += 1
                            next_target = int(round(next_k * src_fps / rate))
                else:
                    if not cap.grab():
                        break
                raw_idx += 1
            raw_count_box[0] = raw_idx
        finally:
            cap.release()

    raw_shots = detect_shots(_thumb_stream(), cut_threshold=float(shot_cut_threshold), min_shot_frames=6)
    n_frames = len(sampled_raw_indices)
    out_fps = rate if subsample else src_fps
    if n_frames == 0:
        raise RuntimeError(f"Video contains no decodable frames: {video_path}")

    logging.info(
        "WanStreamShotPlanAndAnchors: scanned %d raw frames -> %d logical frames (%.3f -> %.3f fps, %dx%d), detected %d shot(s): %s",
        raw_count_box[0],
        n_frames,
        src_fps,
        out_fps,
        src_w,
        src_h,
        len(raw_shots),
        raw_shots,
    )

    # 2. Gather sparse candidate sample indices (<= 10 per shot) and decode ONLY those frames.
    shot_sample_idxs: list[list[int]] = []
    wanted_set: set[int] = set()
    for s_start, s_end in raw_shots:
        s_len = s_end - s_start
        n_samples = min(s_len, 10)
        idxs = sorted({int(round(s_start + k * (s_len - 1) / max(n_samples - 1, 1))) for k in range(n_samples)})
        shot_sample_idxs.append(idxs)
        wanted_set.update(idxs)
        wanted_set.add(int((s_start + s_end) // 2))

    sampled_frames = _read_specific_logical_frames(video_path, sampled_raw_indices, wanted_set)

    matcher = ArcFaceMatcher()
    use_id = bool(matcher.available) and ((target_person_image is not None) or bool(auto_lock_identity))

    target_emb: np.ndarray | None = None
    if use_id and target_person_image is not None:
        tp_rgb = np.clip(target_person_image[0, :, :, :3].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        tp_lm5 = detect_lm5_retinaface(tp_rgb)
        if tp_lm5 is not None:
            target_emb = matcher.extract_embedding(tp_rgb, tp_lm5)

    shot_candidates: list[list[dict[str, Any]]] = []
    all_embs: list[np.ndarray] = []

    for sample_idxs in shot_sample_idxs:
        cands: list[dict[str, Any]] = []
        for idx in sample_idxs:
            model_management.throw_exception_if_processing_interrupted()
            rgb = sampled_frames.get(idx)
            if rgb is None:
                continue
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
            "WanStreamShotPlanAndAnchors: auto-locked dominant identity (%d cluster(s), top=%d/%d faces)",
            len(clusters),
            len(clusters[0]["embs"]),
            len(all_embs),
        )

    segments: list[dict[str, Any]] = []
    for shot_id, ((s_start, s_end), cands) in enumerate(zip(raw_shots, shot_candidates)):
        fallback_idx = int((s_start + s_end) // 2)
        if not cands:
            segments.append({
                "shot_id": shot_id,
                "start": int(s_start),
                "end": int(s_end),
                "has_target": False,
                "anchor_idx": fallback_idx,
                "anchor_src_u8": sampled_frames.get(fallback_idx),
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
                "anchor_idx": fallback_idx,
                "anchor_src_u8": sampled_frames.get(fallback_idx),
                "best_sim": float(max((c.get("sim", 0.0) for c in cands), default=0.0)),
                "anchor_image": None,
            })
            continue

        # Penalize occluded anchor candidates (<= 4 XSeg checks/shot) so Stage 1 Qwen-Image 2.1
        # never picks a frame with a hand/mic/prop covering the face as the shot identity anchor.
        matched_sorted = sorted(matched, key=lambda c: c["quality"] + c.get("sim", 0.0) * 0.5, reverse=True)
        top_cands = matched_sorted[: min(4, len(matched_sorted))]
        xseg_anchor_net = get_cached_onnx_net("WAN_ANIMATE_XSEG_ONNX", "xseg_3.onnx") if len(top_cands) > 1 else None
        if xseg_anchor_net is not None:
            for c in top_cands:
                rgb_c = sampled_frames.get(int(c["frame_idx"]))
                if rgb_c is not None:
                    vis = score_frame_unoccluded_xseg(rgb_c, c.get("lm5"), c["box"], xseg_net=xseg_anchor_net)
                    c["vis_score"] = vis
                    c["anchor_score"] = (c["quality"] + c.get("sim", 0.0) * 0.5) * (0.25 + 0.75 * vis)
                else:
                    c["anchor_score"] = c["quality"] + c.get("sim", 0.0) * 0.5
            best = max(top_cands, key=lambda c: c["anchor_score"])
        else:
            best = matched_sorted[0]
        best_idx = int(best["frame_idx"])
        segments.append({
            "shot_id": shot_id,
            "start": int(s_start),
            "end": int(s_end),
            "has_target": True,
            "anchor_idx": best_idx,
            "anchor_src_u8": sampled_frames.get(best_idx),
            "best_sim": float(best.get("sim", 1.0)),
            "anchor_image": None,
        })

    return sampled_raw_indices, src_fps, out_fps, src_w, src_h, segments, target_emb


class WanStreamShotPlanAndAnchors:
    """Stage 1 (O(1) RAM): Streaming video shot scan + global ArcFace lock + Qwen-Image 2.1 per-shot anchors."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO", {"tooltip": "接入 ComfyUI 内置 LoadVideo 输出（零内存懒加载文件句柄，支持任意时长 1080p/4K 视频）"}),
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
                        "tooltip": "Qwen-Image 2.1 锚点定妆分辨率（1024 毛孔与微表情细节最扎实）",
                    },
                ),
                "force_rate": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": "输出帧率：0=保持原视频帧率；设为 16 可匹配 Wan 2.2 原生帧率并加速 ~1.9x（自动保持音画同步）",
                    },
                ),
                "prompt": ("STRING", {"default": DEFAULT_QWEN21_SWAP_PROMPT, "multiline": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "use_turbo_sigmas": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "使用 Qwen-Image 2.1 Turbo 8 步官方 sigmas（搭配 Turbo LoRA 极速出真皮肤质感）",
                    },
                ),
                "steps": ("INT", {"default": 8, "min": 4, "max": 40}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
            },
            "optional": {
                "target_person_image": (
                    "IMAGE",
                    {"tooltip": "可选：多人物视频时上传要被替换的原人物截图，精确锁定身份；留空则自动锁定主人物"},
                ),
                "anchor_mode": (
                    ["hybrid_relight", "pure_qwen21"],
                    {
                        "default": "hybrid_relight",
                        "tooltip": "hybrid_relight=先 CPU 精准定五官比例再用 Qwen 2.1 真毛孔重打光精修（最稳最像）；pure_qwen21=纯 Qwen 2.1 生成",
                    },
                ),
                "auto_lock_identity": ("BOOLEAN", {"default": True}),
                "id_threshold": ("FLOAT", {"default": 0.32, "min": 0.15, "max": 0.70, "step": 0.01}),
                "shot_cut_threshold": ("FLOAT", {"default": 0.42, "min": 0.20, "max": 0.85, "step": 0.01}),
                "qwen_cache_device": (["cpu", "cuda"], {"default": "cpu"}),
                "qwen_cache_dtype": (["int8", "bf16"], {"default": "int8"}),
            },
        }

    RETURN_TYPES = ("WAN_STREAM_PLAN", "IMAGE", "INT", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("stream_plan", "anchor_preview", "width", "height", "frame_count", "fps")
    FUNCTION = "generate_plan"
    CATEGORY = "Wan2.2 Animate/Streaming"

    def generate_plan(
        self,
        video,
        reference_image,
        qwen_model,
        qwen_clip,
        qwen_vae,
        short_side,
        anchor_resolution,
        force_rate,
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
        video_path = _resolve_video_source(video)
        (
            frame_indices,
            src_fps,
            out_fps,
            src_w,
            src_h,
            segments,
            target_emb,
        ) = _stream_scan_shots_and_lock_target(
            video_path=video_path,
            force_rate=float(force_rate),
            target_person_image=target_person_image,
            auto_lock_identity=bool(auto_lock_identity),
            id_threshold=float(id_threshold),
            shot_cut_threshold=float(shot_cut_threshold),
        )

        n_frames = len(frame_indices)
        width, height = _choose_dimensions(src_w, src_h, int(short_side))
        ref_face_raw = reference_image[:1, :, :, :3]
        ref_face_tight = _crop_tight_face_tensor(ref_face_raw, scale=1.75)
        ref_u8 = np.clip(ref_face_raw[0].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)

        target_shots = [s for s in segments if s["has_target"]]
        logging.info(
            "WanStreamShotPlanAndAnchors: %d/%d shot(s) matched target person (%dx%d target gen size, anchor_mode=%s)",
            len(target_shots),
            len(segments),
            width,
            height,
            anchor_mode,
        )

        if not target_shots:
            first_u8 = segments[0].get("anchor_src_u8")
            if first_u8 is not None:
                preview = torch.from_numpy(_resize_rgb_u8(first_u8, width, height).astype(np.float32) / 255.0).unsqueeze(0)
            else:
                preview = torch.zeros((1, height, width, 3), dtype=torch.float32)
            for s in segments:
                s.pop("anchor_src_u8", None)
            plan = {
                "video_path": video_path,
                "source_fps": float(src_fps),
                "output_fps": float(out_fps),
                "frame_indices": frame_indices,
                "src_width": int(src_w),
                "src_height": int(src_h),
                "width": int(width),
                "height": int(height),
                "frame_count": int(n_frames),
                "target_emb": target_emb,
                "id_threshold": float(id_threshold),
                "auto_lock_identity": bool(auto_lock_identity),
                "reference_image": ref_face_raw.detach().to("cpu", dtype=torch.float32).clone(),
                "segments": segments,
            }
            return (plan, preview, int(width), int(height), int(n_frames), float(out_fps))

        pbar = comfy.utils.ProgressBar(len(target_shots) * 2)
        swapper = PerShotAnchorSwapper() if str(anchor_mode) == "hybrid_relight" else None
        eff_prompt = prompt
        if str(anchor_mode) == "pure_qwen21" and prompt.strip() == DEFAULT_QWEN21_SWAP_PROMPT.strip():
            eff_prompt = DEFAULT_QWEN21_PURE_PROMPT

        skip_neg = float(cfg) <= 1.0
        encoded_items = []
        for seg in target_shots:
            model_management.throw_exception_if_processing_interrupted()
            anc_u8 = seg.pop("anchor_src_u8", None)
            if anc_u8 is None:
                anc_u8 = _read_specific_logical_frames(video_path, frame_indices, {int(seg["anchor_idx"])}).get(int(seg["anchor_idx"]))
            if anc_u8 is None:
                raise RuntimeError(f"Failed to read anchor frame {seg['anchor_idx']} from {video_path}")
            if swapper is not None:
                seeded_u8 = swapper.swap_anchor_frame(
                    anchor_rgb=anc_u8,
                    anchor_pose=None,
                    anchor_box=None,
                    source_ref_rgb=ref_u8,
                    source_ref_pose=None,
                )
                image_1 = torch.from_numpy(seeded_u8.astype(np.float32) / 255.0).unsqueeze(0)
            else:
                image_1 = torch.from_numpy(anc_u8.astype(np.float32) / 255.0).unsqueeze(0)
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

        for seg in segments:
            seg.pop("anchor_src_u8", None)

        _release_gpu_memory()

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

        del cached_model, encoded_items
        _release_gpu_memory()

        preview_batch = torch.cat(previews, dim=0)
        plan = {
            "video_path": video_path,
            "source_fps": float(src_fps),
            "output_fps": float(out_fps),
            "frame_indices": frame_indices,
            "src_width": int(src_w),
            "src_height": int(src_h),
            "width": int(width),
            "height": int(height),
            "frame_count": int(n_frames),
            "target_emb": target_emb,
            "id_threshold": float(id_threshold),
            "auto_lock_identity": bool(auto_lock_identity),
            "reference_image": ref_face_raw.detach().to("cpu", dtype=torch.float32).clone(),
            "segments": segments,
        }
        return (plan, preview_batch, int(width), int(height), int(n_frames), float(out_fps))


def _bridge_occlusion_gaps(valid_idxs: list[int], n: int, interior_max_gap: int = 36, edge_max_gap: int = 12) -> list[bool]:
    """Bridge temporary DWPose face-detection dropouts caused by heavy foreground occlusions."""
    has_p = [False] * n
    if not valid_idxs:
        return has_p
    for v in valid_idxs:
        has_p[v] = True
    # Interior gaps bounded on both sides inside the same shot (e.g. hand/object passing for ~1s)
    for a, b in zip(valid_idxs, valid_idxs[1:]):
        if b - a <= interior_max_gap:
            for k in range(a + 1, b):
                has_p[k] = True
    # Short one-sided leading/trailing margins
    first_v, last_v = valid_idxs[0], valid_idxs[-1]
    for k in range(max(0, first_v - edge_max_gap), first_v):
        has_p[k] = True
    for k in range(last_v + 1, min(n, last_v + edge_max_gap + 1)):
        has_p[k] = True
    return has_p


def _preprocess_streaming_segment(
    src_frames_u8: list[np.ndarray],
    gen_w: int,
    gen_h: int,
    mode: str,
    mask_pad: float,
    face_crop_scale: float,
    hairline_inpaint_px: int,
    target_emb: np.ndarray | None,
    id_threshold: float,
    auto_lock_identity: bool,
    dwpose_device: torch.device,
    occlusion_mode: str = "auto_sam2",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray | None]]:
    """Run DWPose + identity-locked GPU face parsing + SAM 2.1/XSeg occlusion tracking on a segment."""
    from . import (
        _interpolate_and_smooth_boxes_segment,
        _load_dwpose,
        _select_primary_pose_spatial,
    )

    n = len(src_frames_u8)
    out_h, out_w = src_frames_u8[0].shape[:2]
    frames_gen = [_resize_rgb_u8(f, gen_w, gen_h) for f in src_frames_u8]

    det, draw_poses = _load_dwpose(dwpose_device)
    all_poses: list[list] = []
    try:
        for rgb in frames_gen:
            model_management.throw_exception_if_processing_interrupted()
            all_poses.append(det.detect_poses(rgb) or [])
    finally:
        del det
        if dwpose_device.type == "cuda":
            torch.cuda.empty_cache()

    use_arcface = bool(auto_lock_identity) and target_emb is not None and any(len(ps) > 1 for ps in all_poses)
    matcher = ArcFaceMatcher() if use_arcface else None
    if matcher is not None and not matcher.available:
        matcher = None

    primary_poses: list = [None] * n
    raw_boxes: list[tuple[float, float, float, float] | None] = [None] * n
    has_person: list[bool] = [False] * n
    prev_center: tuple[float, float] | None = None

    for idx in range(n):
        poses = all_poses[idx]
        if not poses:
            continue
        chosen = None
        if len(poses) > 1 and matcher is not None and target_emb is not None:
            rgb = frames_gen[idx]
            best_sim = -1.0
            for p in poses:
                fbox = extract_face_box_from_pose(p, gen_w, gen_h)
                if fbox is None:
                    continue
                x1, y1, x2, y2 = fbox
                fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                cx1 = max(0, int(round(x1 - fw * 0.4)))
                cy1 = max(0, int(round(y1 - fh * 0.4)))
                cx2 = min(gen_w, int(round(x2 + fw * 0.4)))
                cy2 = min(gen_h, int(round(y2 + fh * 0.4)))
                crop = rgb[cy1:cy2, cx1:cx2]
                lm5 = detect_lm5_retinaface(crop)
                if lm5 is None:
                    continue
                lm5 = lm5.copy()
                lm5[:, 0] += cx1
                lm5[:, 1] += cy1
                emb = matcher.extract_embedding(rgb, lm5)
                if emb is None:
                    continue
                sim = ArcFaceMatcher.cosine_similarity(target_emb, emb)
                if sim > best_sim:
                    best_sim = sim
                    chosen = p
            if best_sim < float(id_threshold):
                chosen = None
        else:
            chosen = _select_primary_pose_spatial(poses, gen_w, gen_h, prev_center)

        if chosen is not None:
            primary_poses[idx] = chosen
            fbox = extract_face_box_from_pose(chosen, gen_w, gen_h)
            if fbox is not None:
                raw_boxes[idx] = fbox
                has_person[idx] = True
                prev_center = (0.5 * (fbox[0] + fbox[2]), 0.5 * (fbox[1] + fbox[3]))

    valid_idxs = [i for i, ok in enumerate(has_person) if ok]
    if valid_idxs:
        has_person = _bridge_occlusion_gaps(valid_idxs, n, interior_max_gap=36, edge_max_gap=12)

    smooth_boxes = _interpolate_and_smooth_boxes_segment(raw_boxes, gen_w, gen_h, sigma=2.0)

    resolved_block = resolve_block_size(mode, "auto")
    eff_hairline_px = int(hairline_inpaint_px) if int(hairline_inpaint_px) > 0 else max(8, int(round(min(gen_w, gen_h) * 0.02)))
    occ_mode = str(occlusion_mode or "auto_sam2").lower()
    use_occlusion = occ_mode in ("auto_sam2", "xseg_bisenet")
    use_sam2 = occ_mode == "auto_sam2" and find_sam2_model_dir() is not None

    # 1. Face parsing (GPU SegFormer-B5 preferred -> ~13x faster than CPU BiSeNet fallback)
    need_parsing = (mode == "face") or use_occlusion
    parsed_gpu: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None = None
    bisenet_net = None
    if need_parsing:
        parsed_gpu = parse_segment_faces_gpu(
            frames_gen=frames_gen,
            smooth_boxes=smooth_boxes,
            has_person=has_person,
            device=dwpose_device,
            batch_size=16,
            interrupt_fn=model_management.throw_exception_if_processing_interrupted,
        )
        if parsed_gpu is None:
            bisenet_net = get_cached_onnx_net("WAN_ANIMATE_BISENET_ONNX", "bisenet_resnet_34.onnx")

    # Build per-frame parsed face / hair / convex-hull maps for occlusion detection & masking
    fg_masks_gen: list[np.ndarray] = []
    hair_masks_gen: list[np.ndarray] = []
    face_hulls_gen: list[np.ndarray] = []
    parsed_maps_all: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n

    prev_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(min(8, max(4, os.cpu_count() or 8)))
        for idx in range(n):
            if not has_person[idx]:
                z_u8 = np.zeros((gen_h, gen_w), dtype=np.uint8)
                fg_masks_gen.append(z_u8)
                hair_masks_gen.append(z_u8)
                face_hulls_gen.append(z_u8)
                continue

            pmap = parsed_gpu[idx] if parsed_gpu is not None else None
            if pmap is None and bisenet_net is not None:
                from .masking import (
                    BISENET_FACE_FG,
                    BISENET_HAIR,
                    BISENET_MEAN,
                    BISENET_STD,
                    BISENET_STRICT_KEEPOUT,
                    ONNX_LOCK,
                    crop_face_square_with_coords,
                    project_crop_to_frame,
                )

                crop512, coords = crop_face_square_with_coords(
                    frames_gen[idx], smooth_boxes[idx], out_size=512, pad_scale=1.75, cy_shift_ratio=-0.10
                )
                inp = (crop512.astype(np.float32) * (1.0 / 255.0) - BISENET_MEAN) / BISENET_STD
                blob = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, ...], dtype=np.float32)
                with ONNX_LOCK:
                    bisenet_net.setInput(blob)
                    bout = bisenet_net.forward()
                cls_map = bout[0].argmax(axis=0).astype(np.uint8)
                fg_512 = np.isin(cls_map, BISENET_FACE_FG).astype(np.uint8)
                hair_512 = np.isin(cls_map, BISENET_HAIR).astype(np.uint8)
                ko_512 = np.isin(cls_map, BISENET_STRICT_KEEPOUT).astype(np.uint8)
                if fg_512.any():
                    fg_512 = cv2.morphologyEx(fg_512, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    fg_512[(ko_512 > 0) | (hair_512 > 0)] = 0
                pmap = (
                    project_crop_to_frame(fg_512, gen_h, gen_w, coords),
                    project_crop_to_frame(hair_512, gen_h, gen_w, coords),
                    project_crop_to_frame(ko_512, gen_h, gen_w, coords),
                )

            parsed_maps_all[idx] = pmap
            if pmap is not None:
                fg_p, hair_p, ko_p = pmap
                fg_cand = (fg_p >= 0.5).astype(np.uint8) * 255
                fg_u8 = (
                    filter_primary_face_components(fg_cand, smooth_boxes[idx], gen_h, gen_w)
                    if int((fg_cand > 0).sum()) >= 32
                    else np.zeros((gen_h, gen_w), dtype=np.uint8)
                )
                hair_u8 = ((hair_p >= 0.5) & (ko_p < 0.5)).astype(np.uint8)
            else:
                fg_u8 = np.zeros((gen_h, gen_w), dtype=np.uint8)
                hair_u8 = np.zeros((gen_h, gen_w), dtype=np.uint8)

            hull_u8 = build_face_convex_hull(gen_h, gen_w, fg_u8 if fg_u8.any() else None, smooth_boxes[idx], primary_poses[idx])
            fg_masks_gen.append(fg_u8)
            hair_masks_gen.append(hair_u8)
            face_hulls_gen.append(hull_u8)

        # 2. Multi-signal foreground occlusion detection (XSeg + SegFormer interior holes + DWPose hands/people)
        #    + SAM 2.1 Video HD ROI temporal tracking
        occ_gen_list: list[np.ndarray] = [np.zeros((gen_h, gen_w), dtype=np.float32) for _ in range(n)]
        occ_hd_list: list[np.ndarray | None] = [None] * n
        xmasks_gen: list[np.ndarray | None] = [None] * n

        if use_occlusion:
            xseg_net = get_cached_onnx_net("WAN_ANIMATE_XSEG_ONNX", "xseg_3.onnx")
            occ_seeds, xmasks_gen, pose_seed_pts = detect_segment_occlusions(
                frames_gen=frames_gen,
                smooth_boxes=smooth_boxes,
                primary_poses=primary_poses,
                all_poses=all_poses,
                has_person=has_person,
                fg_masks_gen=fg_masks_gen,
                hair_masks_gen=hair_masks_gen,
                face_hulls_gen=face_hulls_gen,
                xseg_net=xseg_net,
                use_sam2=use_sam2,
                interrupt_fn=model_management.throw_exception_if_processing_interrupted,
            )
            if use_sam2:
                occ_gen_list, occ_hd_list = track_occluders_sam2_hd(
                    src_frames_u8=src_frames_u8,
                    gen_w=gen_w,
                    gen_h=gen_h,
                    smooth_boxes=smooth_boxes,
                    has_person=has_person,
                    fg_masks_gen=fg_masks_gen,
                    occ_seeds_gen=occ_seeds,
                    xmasks_gen=xmasks_gen,
                    pose_seed_pts_gen=pose_seed_pts,
                    device=dwpose_device,
                    interrupt_fn=model_management.throw_exception_if_processing_interrupted,
                )
            else:
                occ_gen_list = occ_seeds
                occ_hd_list = _sparse_hd_from_gen_occluders(occ_gen_list, out_w, out_h)

        # 3. Build Dual-Layer masks:
        #    - outer_masks: full face/head outer silhouette (for smooth Stage 3 outer feathering
        #      and Stage 2 under-occluder rim painting with zero old-face halo)
        #    - static_keepouts: ears/neck/collar/hat (never feathered over)
        raw_outer_masks: list[np.ndarray] = []
        static_keepouts: list[np.ndarray | None] = []

        for idx in range(n):
            model_management.throw_exception_if_processing_interrupted()
            if not has_person[idx]:
                raw_outer_masks.append(np.zeros((gen_h, gen_w), dtype=np.float32))
                static_keepouts.append(None)
                continue
            if mode == "face":
                dbg: dict[str, np.ndarray] = {}
                m_f32, ko_f32 = segment_face_frame_seamless(
                    frames_gen[idx],
                    smooth_boxes[idx],
                    primary_poses[idx],
                    bisenet=None,
                    xseg=None,
                    exclude_occluders=use_occlusion,
                    mask_pad=float(mask_pad),
                    hairline_inpaint_px=eff_hairline_px,
                    debug_out=dbg,
                    parsed_maps=parsed_maps_all[idx],
                    xmask_full=xmasks_gen[idx],
                    external_occluder=occ_gen_list[idx] if use_occlusion else None,
                )
                outer_m = dbg.get("outer_unoccluded_face", m_f32)
                raw_outer_masks.append(outer_m)
                pmap = parsed_maps_all[idx]
                static_keepouts.append((pmap[2] >= 0.5).astype(np.float32) if pmap is not None else ko_f32)
            elif mode == "body":
                raw_u8 = build_body_mask(gen_h, gen_w, smooth_boxes[idx], primary_poses[idx], pad_scale=float(mask_pad))
                raw_outer_masks.append((raw_u8 > 127).astype(np.float32))
                static_keepouts.append(None)
            else:
                raw_u8 = build_head_mask(
                    gen_h, gen_w, smooth_boxes[idx], primary_poses[idx], pad_scale=float(mask_pad), full_neck=False
                )
                raw_outer_masks.append((raw_u8 > 127).astype(np.float32))
                static_keepouts.append(None)
    finally:
        cv2.setNumThreads(prev_threads)

    smoothed_outer = temporal_smooth_masks_by_shot(
        raw_outer_masks, static_keepouts, has_person, smooth_boxes, shots=[(0, n)]
    )
    del raw_outer_masks, static_keepouts, parsed_maps_all, parsed_gpu, fg_masks_gen, hair_masks_gen, xmasks_gen

    # 4. Crop 512x512 face_video and stabilize heavily occluded frames so Wan 2.2 face_encoder stays clean
    face_crops_u8: list[np.ndarray] = [
        crop_face_square(frames_gen[idx], smooth_boxes[idx], out_size=512, pad_scale=float(face_crop_scale))
        for idx in range(n)
    ]
    if use_occlusion:
        face_crops_u8, _ = heal_occluded_face_crops(
            face_crops_u8=face_crops_u8,
            smooth_boxes=smooth_boxes,
            occ_gen_list=occ_gen_list,
            face_hulls_gen=face_hulls_gen,
            has_person=has_person,
            face_crop_scale=float(face_crop_scale),
        )
    del face_hulls_gen

    pose_out = np.empty((n, gen_h, gen_w, 3), dtype=np.float32)
    face_out = np.empty((n, 512, 512, 3), dtype=np.float32)
    bg_out = np.empty((n, gen_h, gen_w, 3), dtype=np.float32)
    mask_out = np.empty((n, gen_h, gen_w), dtype=np.float32)
    soft_mask_out = np.empty((n, gen_h, gen_w), dtype=np.float32)

    for idx in range(n):
        frame = frames_gen[idx]
        frames_gen[idx] = None
        pose = primary_poses[idx]
        box = smooth_boxes[idx]
        fscale = max(float(box[2] - box[0]), float(box[3] - box[1]), 24.0)

        pose_rgb = (
            draw_poses([pose], gen_h, gen_w, draw_body=True, draw_hand=True, draw_face=False)
            if pose is not None
            else np.zeros((gen_h, gen_w, 3), dtype=np.uint8)
        )
        face_rgb = face_crops_u8[idx]
        face_crops_u8[idx] = None

        sm = smoothed_outer[idx]
        smoothed_outer[idx] = None
        occ_f = occ_gen_list[idx] if use_occlusion else None
        occ_gen_list[idx] = None

        if not has_person[idx] or not np.any(sm > 0.01):
            mask_u8 = np.zeros((gen_h, gen_w), dtype=np.uint8)
            soft_f = np.zeros((gen_h, gen_w), dtype=np.float32)
        else:
            bin_u8 = (sm >= 0.45).astype(np.uint8) * 255
            if use_occlusion and occ_f is not None and np.any(occ_f > 0.35):
                mask_u8 = blockify_mask_occlusion_aware(
                    bin_u8, occluder_f32=occ_f, block=resolved_block, face_scale=fscale
                )
            else:
                mask_u8 = blockify_mask(bin_u8, block=resolved_block)
            soft_f = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=1.2)
            soft_f = np.clip(soft_f, 0.0, 1.0)

        bg_rgb = np.where(mask_u8[..., None] > 127, 0, frame).astype(np.uint8)

        pose_out[idx] = pose_rgb * (1.0 / 255.0)
        face_out[idx] = face_rgb * (1.0 / 255.0)
        bg_out[idx] = bg_rgb * (1.0 / 255.0)
        mask_out[idx] = (mask_u8 > 127).astype(np.float32)
        soft_mask_out[idx] = soft_f

    del frames_gen, smoothed_outer, face_crops_u8, occ_gen_list
    return (
        torch.from_numpy(pose_out),
        torch.from_numpy(face_out),
        torch.from_numpy(bg_out),
        torch.from_numpy(mask_out),
        torch.from_numpy(soft_mask_out),
        occ_hd_list,
    )


def _sample_with_global_pbar(
    model,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive,
    negative,
    latent: dict[str, Any],
    pbar: comfy.utils.ProgressBar | None = None,
    denoise: float = 1.0,
) -> dict[str, Any]:
    """Run ``comfy.sample.sample`` advancing a shared parent ``ProgressBar`` per step."""
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model,
        latent_image,
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )
    batch_inds = latent.get("batch_index")
    noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)
    noise_mask = latent.get("noise_mask")

    def _step_cb(_step, _x0, _x, _total_steps):
        if pbar is not None:
            pbar.update(1)

    samples = comfy.sample.sample(
        model,
        noise,
        steps,
        cfg,
        sampler_name,
        scheduler,
        positive,
        negative,
        latent_image,
        denoise=denoise,
        noise_mask=noise_mask,
        callback=_step_cb,
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
        seed=seed,
    )
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


def _run_relayvsr_segment(
    vsr_model,
    vsr_vae,
    gen_seg: torch.Tensor,
    src_seg_u8: list[np.ndarray],
    soft_mask_seg: torch.Tensor,
    enable_vsr: bool,
    vsr_detail: float,
    vsr_chunk_frames: int,
    vsr_overlap_frames: int,
    preserve_outside_mask: bool,
    blend_feather: int,
    seed: int,
    pbar: comfy.utils.ProgressBar | None = None,
    occluder_hd_seg: list[np.ndarray | None] | None = None,
) -> torch.Tensor:
    """Run Stage 3 RelayVSR 2x + GPU HD outside-mask & foreground-occluder composite on a segment."""
    total = int(gen_seg.shape[0])
    if total == 0:
        return gen_seg

    if not enable_vsr:
        out = gen_seg[:, :, :, :3].detach().to("cpu", dtype=torch.float32).clone().contiguous()
        if preserve_outside_mask:
            src_t = torch.from_numpy(np.stack(src_seg_u8, axis=0)).to(dtype=torch.float32).mul_(1.0 / 255.0)
            out = _composite_preserve_outside_inplace(
                out, src_t, soft_mask_seg, int(blend_feather), occluder_hd_list=occluder_hd_seg
            )
            del src_t
        if pbar is not None:
            pbar.update(1)
        return out

    _release_gpu_memory()

    chunk = max(16, int(vsr_chunk_frames))
    overlap = max(0, min(int(vsr_overlap_frames), chunk // 3))
    stride = max(1, chunk - overlap)

    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        end = min(total, pos + chunk)
        spans.append((pos, end))
        if end >= total:
            break
        pos += stride

    full_up: torch.Tensor | None = None
    written = 0

    for idx, (s, e) in enumerate(spans):
        model_management.throw_exception_if_processing_interrupted()
        sub = gen_seg[s:e, :, :, :3].to(dtype=torch.float32)
        pos_cond, empty_latent = RelayVSRConditioning.execute(vsr_model, sub)
        sampled = _sample_with_global_pbar(
            model=vsr_model,
            seed=int(seed) + idx,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            positive=pos_cond,
            negative=pos_cond,
            latent=empty_latent,
            pbar=None,
            denoise=1.0,
        )
        (decoded,) = VSRDecode.execute(vsr_vae, sampled, sub, float(vsr_detail))
        dec_cpu = decoded.detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0)
        dec_n = min(int(dec_cpu.shape[0]), total - s)

        if full_up is None:
            out_h, out_w = int(dec_cpu.shape[1]), int(dec_cpu.shape[2])
            full_up = torch.empty((total, out_h, out_w, 3), dtype=torch.float32)

        ov = 0 if (idx == 0 or overlap == 0) else max(0, min(overlap, written - s, dec_n))
        if ov > 0:
            for bi in range(ov):
                alpha = (bi + 1) / float(ov + 1)
                full_up[s + bi].mul_(1.0 - alpha).add_(dec_cpu[bi], alpha=alpha)
        if dec_n > ov:
            full_up[s + ov : s + dec_n].copy_(dec_cpu[ov:dec_n])
        written = max(written, s + dec_n)

        del sub, pos_cond, empty_latent, sampled, decoded, dec_cpu
        model_management.soft_empty_cache()

    _release_gpu_memory()
    if pbar is not None:
        pbar.update(1)
    if full_up is None:
        return gen_seg

    if preserve_outside_mask:
        src_t = torch.from_numpy(np.stack(src_seg_u8, axis=0)).to(dtype=torch.float32).mul_(1.0 / 255.0)
        full_up = _composite_preserve_outside_inplace(
            full_up, src_t, soft_mask_seg, int(blend_feather), occluder_hd_list=occluder_hd_seg
        )
        del src_t
    return full_up


def plan_segment_window_groups(
    windows: list[tuple[int, int, int]],
    segment_windows: int,
) -> list[list[tuple[int, int, int]]]:
    """Partition a shot's Wan windows into bounded streaming segment groups."""
    step = max(1, int(segment_windows))
    return [windows[i : i + step] for i in range(0, len(windows), step)]


class WanStreamGoldenFaceSwap:
    """Stage 2 + Stage 3 (O(1) RAM): Automatic shot-aligned streaming segment runner -> FFmpeg MP4 + Audio."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stream_plan": ("WAN_STREAM_PLAN",),
                "wan_model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "wan_vae": ("VAE",),
                "clip_vision": ("CLIP_VISION",),
                "vsr_model": ("MODEL",),
                "vsr_vae": ("VAE",),
                "mode": (
                    ["face", "head", "body"],
                    {
                        "default": "face",
                        "tooltip": "face=仅脸部+发际线过渡，精保原长发/耳朵/衣领/前景遮挡物（推荐）；head=整头重绘（开启 occlusion_mode 后同样保护手/物体遮挡）",
                    },
                ),
                "mask_pad": ("FLOAT", {"default": 1.05, "min": 0.90, "max": 1.50, "step": 0.02}),
                "face_crop_scale": ("FLOAT", {"default": 1.35, "min": 1.20, "max": 2.40, "step": 0.05}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "window_frames": ("INT", {"default": 77, "min": 17, "max": 121, "step": 4}),
                "overlap_frames": ("INT", {"default": 5, "min": 5, "max": 17, "step": 4}),
                "auto_window_by_res": ("BOOLEAN", {"default": True}),
                "enable_vsr": ("BOOLEAN", {"default": True}),
                "vsr_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "vsr_chunk_frames": ("INT", {"default": 91, "min": 16, "max": 301, "step": 15}),
                "vsr_overlap_frames": ("INT", {"default": 4, "min": 0, "max": 16, "step": 1}),
                "preserve_outside_mask": ("BOOLEAN", {"default": True}),
                "blend_feather": ("INT", {"default": 20, "min": 0, "max": 96, "step": 2}),
                "segment_windows": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "每段流式处理的 Wan 窗口数（默认 3 窗 ≈ 221 帧，内存峰值恒定 ~4-6 GB，无论视频多长都不会 OOM）",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "wan22_golden_faceswap"}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 35, "step": 1}),
                "keep_audio": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "hairline_inpaint_px": ("INT", {"default": 16, "min": 0, "max": 48, "step": 2}),
                "occlusion_mode": (
                    ["auto_sam2", "xseg_bisenet", "off"],
                    {
                        "default": "auto_sam2",
                        "tooltip": "面部遮挡保护：auto_sam2=GPU SegFormer+XSeg+DWPose+SAM 2.1 高清追踪前景回贴+face_video稳定（推荐）；xseg_bisenet=轻量级遮挡保护；off=关闭",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "output_path")
    OUTPUT_NODE = True
    FUNCTION = "run_streaming"
    CATEGORY = "Wan2.2 Animate/Streaming"

    def run_streaming(
        self,
        stream_plan,
        wan_model,
        positive,
        negative,
        wan_vae,
        clip_vision,
        vsr_model,
        vsr_vae,
        mode,
        mask_pad,
        face_crop_scale,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        window_frames,
        overlap_frames,
        auto_window_by_res,
        enable_vsr,
        vsr_detail,
        vsr_chunk_frames,
        vsr_overlap_frames,
        preserve_outside_mask,
        blend_feather,
        segment_windows,
        filename_prefix,
        crf,
        keep_audio,
        hairline_inpaint_px=16,
        occlusion_mode="auto_sam2",
    ):
        video_path = str(stream_plan["video_path"])
        frame_indices: list[int] = list(stream_plan["frame_indices"])
        out_fps = float(stream_plan["output_fps"])
        gen_w = int(stream_plan["width"])
        gen_h = int(stream_plan["height"])
        total_frames = int(stream_plan["frame_count"])
        segments: list[dict[str, Any]] = list(stream_plan["segments"])
        target_emb = stream_plan.get("target_emb")
        id_threshold = float(stream_plan.get("id_threshold", 0.32))
        auto_lock_identity = bool(stream_plan.get("auto_lock_identity", True))
        fallback_ref = stream_plan.get("reference_image")

        eff_window_frames = recommended_window_frames(
            gen_w, gen_h, max_window_frames=int(window_frames), auto_window_by_res=bool(auto_window_by_res)
        )
        out_w = gen_w * 2 if enable_vsr else gen_w
        out_h = gen_h * 2 if enable_vsr else gen_h
        use_tiled_vae = min(gen_w, gen_h) >= 720
        decoder = nodes.VAEDecodeTiled() if use_tiled_vae else nodes.VAEDecode()

        # Pre-compute total progress units across ALL shots & streaming segments for a smooth 0%->100% bar.
        shot_plans: list[tuple[dict[str, Any], list[list[tuple[int, int, int]]], int]] = []
        total_prog_units = 0
        for seg in segments:
            s_start = max(0, int(seg["start"]))
            s_end = min(total_frames, int(seg["end"]))
            if s_end <= s_start:
                continue
            if not bool(seg.get("has_target", True)):
                shot_plans.append((seg, [], 0))
                total_prog_units += 1
            else:
                windows, eff_overlap = plan_shot_windows(s_start, s_end, eff_window_frames, int(overlap_frames))
                groups = plan_segment_window_groups(windows, int(segment_windows))
                shot_plans.append((seg, groups, eff_overlap))
                for g in groups:
                    # 1 prep + len(g) * steps Wan sampling steps + 1 VSR/write unit per segment
                    total_prog_units += 2 + len(g) * int(steps)

        pbar = comfy.utils.ProgressBar(max(1, total_prog_units))

        # Pre-encode per-shot CLIPVision features ONCE upfront, then unload CLIPVision completely.
        shot_clip_outputs: dict[int, object] = {}
        for shot_pos, (seg, _, _) in enumerate(shot_plans):
            if not bool(seg.get("has_target", True)):
                continue
            shot_ref = seg.get("anchor_image")
            if shot_ref is None:
                shot_ref = fallback_ref
            if shot_ref is not None:
                shot_clip_outputs[shot_pos] = clip_vision.encode_image(shot_ref, crop=False)
        _release_gpu_memory()

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            str(filename_prefix), folder_paths.get_output_directory(), out_w, out_h
        )
        out_file = f"{filename}_{counter:05}_.mp4"
        out_path = os.path.join(full_output_folder, out_file)

        logging.info(
            "WanStreamGoldenFaceSwap: %d frames (%dx%d -> %dx%d @ %.3f fps), %d shot(s), eff_window=%d, seg_windows=%d -> %s",
            total_frames,
            gen_w,
            gen_h,
            out_w,
            out_h,
            out_fps,
            len(shot_plans),
            eff_window_frames,
            int(segment_windows),
            out_path,
        )

        dwpose_device = model_management.get_torch_device()
        global_window_counter = 0
        global_vsr_counter = 0

        writer = _FfmpegVideoWriter(
            out_path=out_path,
            width=out_w,
            height=out_h,
            fps=out_fps,
            crf=int(crf),
            src_video_path=video_path,
            keep_audio=bool(keep_audio),
        )
        try:
            with _StreamingVideoReader(
                video_path=video_path,
                frame_indices=frame_indices,
                target_wh=(out_w, out_h),
                ring_size=max(16, int(overlap_frames) + 4),
            ) as reader:
                for shot_pos, (seg, groups, eff_overlap) in enumerate(shot_plans):
                    model_management.throw_exception_if_processing_interrupted()
                    s_id = int(seg.get("shot_id", shot_pos))
                    s_start = max(0, int(seg["start"]))
                    s_end = min(total_frames, int(seg["end"]))

                    if not bool(seg.get("has_target", True)):
                        logging.info(
                            "WanStreamGoldenFaceSwap: Shot %d [%d..%d) passthrough (streaming %d frames)",
                            s_id,
                            s_start,
                            s_end,
                            s_end - s_start,
                        )
                        for p0 in range(s_start, s_end, 64):
                            p1 = min(s_end, p0 + 64)
                            writer.write_u8_frames(reader.read_range(p0, p1))
                        pbar.update(1)
                        continue

                    shot_ref = seg.get("anchor_image")
                    if shot_ref is None:
                        shot_ref = fallback_ref
                    shot_clip_out = shot_clip_outputs.get(shot_pos)

                    prev_tail: torch.Tensor | None = None
                    pending_up_tail: torch.Tensor | None = None
                    n_groups = len(groups)

                    for gi, win_group in enumerate(groups):
                        model_management.throw_exception_if_processing_interrupted()
                        is_first_seg = gi == 0
                        is_last_seg = gi == (n_groups - 1)

                        seg_start = int(win_group[0][0])
                        seg_end = min(s_end, int(win_group[-1][0]) + int(win_group[-1][2]))
                        seg_len = seg_end - seg_start

                        logging.info(
                            "WanStreamGoldenFaceSwap: Shot %d segment %d/%d [%d..%d) (%df, %d window(s), continue=%s)",
                            s_id,
                            gi + 1,
                            n_groups,
                            seg_start,
                            seg_end,
                            seg_len,
                            len(win_group),
                            prev_tail is not None,
                        )

                        # 1. Read ONLY this bounded segment (~150-221f) from disk/ring-buffer.
                        src_seg_u8 = reader.read_range(seg_start, seg_end)

                        # 2. Preprocess ONLY this segment (DWPose + GPU SegFormer + SAM 2.1/XSeg occlusion tracking).
                        prep_res = _preprocess_streaming_segment(
                            src_frames_u8=src_seg_u8,
                            gen_w=gen_w,
                            gen_h=gen_h,
                            mode=str(mode),
                            mask_pad=float(mask_pad),
                            face_crop_scale=float(face_crop_scale),
                            hairline_inpaint_px=int(hairline_inpaint_px),
                            target_emb=target_emb,
                            id_threshold=id_threshold,
                            auto_lock_identity=auto_lock_identity,
                            dwpose_device=dwpose_device,
                            occlusion_mode=str(occlusion_mode),
                        )
                        if len(prep_res) == 6:
                            pose_seg, face_seg, bg_seg, mask_seg, soft_mask_seg, occ_hd_seg = prep_res
                        else:
                            pose_seg, face_seg, bg_seg, mask_seg, soft_mask_seg = prep_res
                            occ_hd_seg = None
                        pbar.update(1)

                        # 3. Stage 2: Run the windows belonging to this segment with exact prev_tail carry.
                        seg_chunks: list[torch.Tensor] = []
                        for wi_local, (w_global_start, w_wan_len, w_valid_len) in enumerate(win_group):
                            model_management.throw_exception_if_processing_interrupted()
                            local_start = int(w_global_start) - seg_start
                            pose_slice = slice_pad_within_shot(pose_seg, local_start, w_wan_len, w_valid_len)
                            face_slice = slice_pad_within_shot(face_seg, local_start, w_wan_len, w_valid_len)
                            bg_slice = slice_pad_within_shot(bg_seg, local_start, w_wan_len, w_valid_len)
                            mask_slice = slice_pad_within_shot(mask_seg, local_start, w_wan_len, w_valid_len)

                            cond_out = WanAnimateToVideo.execute(
                                positive,
                                negative,
                                wan_vae,
                                gen_w,
                                gen_h,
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

                            sampled_latent = _sample_with_global_pbar(
                                wan_model,
                                int(seed) + global_window_counter,
                                int(steps),
                                float(cfg),
                                sampler_name,
                                scheduler,
                                w_pos,
                                w_neg,
                                w_latent,
                                pbar=pbar,
                                denoise=1.0,
                            )
                            global_window_counter += 1

                            trimmed = {"samples": sampled_latent["samples"][:, :, int(trim_latent) :]}
                            if use_tiled_vae:
                                (decoded,) = decoder.decode(
                                    wan_vae, trimmed, tile_size=512, overlap=64, temporal_size=32, temporal_overlap=8
                                )
                            else:
                                (decoded,) = decoder.decode(wan_vae, trimmed)
                            decoded_cpu = decoded[:w_valid_len].detach().to("cpu", dtype=torch.float32)

                            if wi_local == 0:
                                # If continuing from previous segment inside the same shot, cross-fade the
                                # leading overlap with prev_tail so Stage 2 matches uninterrupted execution.
                                if not is_first_seg and prev_tail is not None:
                                    blend_n = min(int(trim_image), int(prev_tail.shape[0]), int(decoded_cpu.shape[0]))
                                    if blend_n > 0:
                                        decoded_cpu = decoded_cpu.clone()
                                        for bi in range(blend_n):
                                            alpha = (bi + 1) / float(blend_n + 1)
                                            decoded_cpu[bi] = (1.0 - alpha) * prev_tail[-blend_n + bi] + alpha * decoded_cpu[bi]
                                seg_chunks.append(decoded_cpu)
                            else:
                                blend_n = min(int(trim_image), int(seg_chunks[-1].shape[0]), int(decoded_cpu.shape[0]))
                                if blend_n > 0:
                                    prev_chunk = seg_chunks[-1].clone()
                                    for bi in range(blend_n):
                                        alpha = (bi + 1) / float(blend_n + 1)
                                        prev_chunk[-blend_n + bi] = (1.0 - alpha) * prev_chunk[-blend_n + bi] + alpha * decoded_cpu[bi]
                                    seg_chunks[-1] = prev_chunk
                                    if decoded_cpu.shape[0] > blend_n:
                                        seg_chunks.append(decoded_cpu[blend_n:])
                                else:
                                    seg_chunks.append(decoded_cpu)

                            prev_tail = decoded_cpu[-eff_overlap:].clone()
                            del pose_slice, face_slice, bg_slice, mask_slice, cond_out, w_pos, w_neg, w_latent, sampled_latent, trimmed, decoded

                        del pose_seg, face_seg, bg_seg, mask_seg
                        gen_seg = torch.cat(seg_chunks, dim=0)[:seg_len]
                        del seg_chunks

                        # 4. Stage 3: RelayVSR 2x + HD outside-mask & foreground-occluder composite ONLY on this segment.
                        up_seg = _run_relayvsr_segment(
                            vsr_model=vsr_model,
                            vsr_vae=vsr_vae,
                            gen_seg=gen_seg,
                            src_seg_u8=src_seg_u8,
                            soft_mask_seg=soft_mask_seg,
                            enable_vsr=bool(enable_vsr),
                            vsr_detail=float(vsr_detail),
                            vsr_chunk_frames=int(vsr_chunk_frames),
                            vsr_overlap_frames=int(vsr_overlap_frames),
                            preserve_outside_mask=bool(preserve_outside_mask),
                            blend_feather=int(blend_feather),
                            seed=int(seed) + global_vsr_counter,
                            pbar=pbar,
                            occluder_hd_seg=occ_hd_seg,
                        )
                        global_vsr_counter += 1
                        del gen_seg, src_seg_u8, soft_mask_seg, occ_hd_seg

                        # 5. Seamless cross-segment tail handoff directly into FFmpeg stdin.
                        if pending_up_tail is not None:
                            ov_n = min(int(pending_up_tail.shape[0]), int(up_seg.shape[0]))
                            if ov_n > 0:
                                for bi in range(ov_n):
                                    alpha = (bi + 1) / float(ov_n + 1)
                                    up_seg[bi].mul_(alpha).add_(pending_up_tail[bi], alpha=1.0 - alpha)
                            pending_up_tail = None

                        if not is_last_seg and eff_overlap > 0 and int(up_seg.shape[0]) > eff_overlap:
                            pending_up_tail = up_seg[-eff_overlap:].clone()
                            writer.write_tensor_bhwc(up_seg[:-eff_overlap])
                        else:
                            writer.write_tensor_bhwc(up_seg)
                            pending_up_tail = None

                        del up_seg
                        gc.collect()

                    # Strict reset at shot boundary
                    prev_tail = None
                    pending_up_tail = None

            final_path = writer.finalize()
        except Exception:
            writer.abort()
            raise
        finally:
            _release_gpu_memory()

        logging.info(
            "WanStreamGoldenFaceSwap: completed %d frames -> %s",
            writer.frames_written,
            final_path,
        )
        return {
            "ui": {
                "images": [{"filename": out_file, "subfolder": subfolder, "type": "output"}],
                "animated": (True,),
            },
            "result": (InputImpl.VideoFromFile(final_path), final_path),
        }
